#!/usr/bin/env python3
"""Export local checkpoints and explicitly verify real ONNX/PyTorch parity.

Usage (no network or training):
  python scripts/export_onnx.py --tokenizer /local/tokenizer --model /local/model \
      --output /local/onnx-bundle --verify
  python scripts/export_onnx.py --tokenizer /local/tokenizer --model /local/model \
      --output /local/onnx-bundle --verify-only

Requires onnx==1.19.1, onnxruntime==1.23.2 and existing torch==2.7.1.
The helper compares actual graphs, suffix queries, exact sampled token traces and
canonical ForecastResult paths. It does not claim arbitrary-seed bitwise parity
from a finite matrix or convert stochastic generation to greedy generation.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import sys
import tempfile

# Support direct execution from any working directory, without installation.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from model.kronos import KronosPredictor
from model.onnx_backend import export_onnx_bundle, load_local_checkpoint, load_onnx_bundle


def _close(actual, expected, *, atol, rtol):
    if isinstance(actual, torch.Tensor):
        actual = actual.detach().cpu().numpy()
    if isinstance(expected, torch.Tensor):
        expected = expected.detach().cpu().numpy()
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise AssertionError("Parity inputs and outputs must be finite")
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
    error = float(np.max(np.abs(actual - expected)))
    if not np.isfinite(error):
        raise AssertionError("Parity error must be finite")
    return error


def component_parity(tokenizer, model, onnx_tokenizer, onnx_model, *,
                     batches=(1, 2), lengths=(1, 3, 8, 2), atol=2e-5, rtol=2e-5):
    """Exercise all four real graphs, including lengths unlike export samples."""
    cases = []
    with torch.no_grad():
        for batch in batches:
            for length in lengths:
                values = torch.sin(torch.arange(batch * length * tokenizer.d_in, dtype=torch.float32) * 0.17)
                values = values.reshape(batch, length, tokenizer.d_in)
                expected_tokens = tokenizer.encode(values, half=True)
                actual_tokens = onnx_tokenizer.encode(values, half=True)
                for actual, expected in zip(actual_tokens, expected_tokens):
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                # Independent token inputs exercise the entire small vocabulary,
                # not only codes reached by this particular encoder fixture.
                pre = torch.arange(batch * length, dtype=torch.int64).reshape(batch, length) % (2 ** model.s1_bits)
                post = (torch.arange(batch * length, dtype=torch.int64).reshape(batch, length) * 3 + 1) % (2 ** model.s2_bits)
                stamp = torch.zeros(batch, length, 5, dtype=torch.float32)
                stamp[..., 0] = torch.arange(length) % 60
                stamp[..., 1] = torch.arange(length) % 24
                stamp[..., 2] = torch.arange(length) % 7
                stamp[..., 3] = torch.arange(length) % 28 + 1
                stamp[..., 4] = torch.arange(length) % 12 + 1
                logits, context = model.decode_s1(pre, post, stamp)
                actual_logits, actual_context = onnx_model.decode_s1(pre, post, stamp)
                result = {"batch": batch, "length": length, "encode_tokens_exact": True,
                          "s1_max_abs": _close(actual_logits, logits, atol=atol, rtol=rtol),
                          "context_max_abs": _close(actual_context, context, atol=atol, rtol=rtol),
                          "decode_max_abs": _close(onnx_tokenizer.decode((pre, post), half=True),
                                                   tokenizer.decode((pre, post), half=True), atol=atol, rtol=rtol),
                          "suffixes": []}
                full_s2 = model.decode_s2(context, pre)
                for query_length in sorted({1, max(1, length - 1), length}):
                    suffix = pre[:, -query_length:]
                    expected = model.decode_s2(context, suffix)
                    # Full training-shaped attention is a second suffix oracle.
                    _close(expected, full_s2[:, -query_length:], atol=atol, rtol=rtol)
                    same_context = onnx_model.decode_s2(context, suffix)
                    chained_context = onnx_model.decode_s2(actual_context, suffix)
                    result["suffixes"].append({
                        "query_length": query_length,
                        "s2_max_abs": _close(same_context, expected, atol=atol, rtol=rtol),
                        "chained_s2_max_abs": _close(chained_context, expected, atol=atol, rtol=rtol),
                    })
                cases.append(result)
    return cases


@contextmanager
def _token_trace(tokenizer, model):
    """Observe real calls without changing logits, tokens or sampling policy."""
    trace = []
    originals = []

    def install(module, name, wrapper):
        originals.append((module, name, name in module.__dict__, module.__dict__.get(name)))
        setattr(module, name, wrapper)

    encode = tokenizer.encode
    decode = tokenizer.decode
    s2 = model.decode_s2

    def traced_encode(*args, **kwargs):
        result = encode(*args, **kwargs)
        trace.append(("encode", tuple(value.detach().cpu().clone() for value in result)))
        return result

    def traced_decode(tokens, *args, **kwargs):
        trace.append(("decode", tuple(value.detach().cpu().clone() for value in tokens)))
        return decode(tokens, *args, **kwargs)

    def traced_s2(context, pre, *args, **kwargs):
        trace.append(("s2", (pre.detach().cpu().clone(),)))
        return s2(context, pre, *args, **kwargs)

    install(tokenizer, "encode", traced_encode)
    install(tokenizer, "decode", traced_decode)
    install(model, "decode_s2", traced_s2)
    try:
        yield trace
    finally:
        for module, name, existed, original in reversed(originals):
            if existed:
                setattr(module, name, original)
            else:
                delattr(module, name)


def forecast_parity(tokenizer, model, onnx_tokenizer, onnx_model, *,
                    batches=(1, 2), sample_counts=(1, 3), horizons=(2, 9),
                    history_lengths=(3, 6), max_context=4, seed=20261024,
                    atol=3e-4, rtol=3e-5):
    """Compare canonical stochastic forecasts, including H>C and B/N axes.

    Exact s1 samples and every decoded s1/s2 window are asserted before float
    paths are compared. A sampling divergence is a real failure, not tolerated
    by loosening numerical thresholds. Native cache is deliberately disabled;
    ONNX is called with use_cache=True to exercise its unsupported-cache guard.
    """
    native = KronosPredictor(model, tokenizer, device="cpu", max_context=max_context)
    exported = KronosPredictor(onnx_model, onnx_tokenizer, device="cpu", max_context=max_context)
    cases = []
    for batch in batches:
        for samples in sample_counts:
            for history in history_lengths:
                for horizon in horizons:
                    frames, x_times, y_times = [], [], []
                    for index in range(batch):
                        step = np.arange(history, dtype=np.float32)
                        opening = 100 + index * 7 + step * 0.3
                        closing = opening + np.sin(step) * 0.2
                        volume = 1000 + step * 11 + index
                        frame = pd.DataFrame({"open": opening, "high": np.maximum(opening, closing) + 0.5,
                                              "low": np.minimum(opening, closing) - 0.5, "close": closing,
                                              "volume": volume, "amount": volume * closing})
                        times = pd.date_range("2025-01-02", periods=history + horizon, freq="h")
                        frames.append(frame)
                        x_times.append(pd.Series(times[:history]))
                        y_times.append(pd.Series(times[history:]))
                    common = dict(pred_len=horizon, T=0.8, top_k=0, top_p=0.9,
                                  sample_count=samples, verbose=False, seed=seed)
                    before_rng = torch.random.get_rng_state().clone()

                    def run(predictor, use_cache):
                        # Both public entrypoints are covered, never a bespoke
                        # backend forecast implementation.
                        if batch == 1:
                            return predictor.forecast(frames[0], x_times[0], y_times[0], use_cache=use_cache, **common)
                        return predictor.forecast_batch(frames, x_times, y_times, use_cache=use_cache, **common)

                    with _token_trace(tokenizer, model) as expected_trace:
                        expected = run(native, False)
                    with _token_trace(onnx_tokenizer, onnx_model) as actual_trace:
                        actual = run(exported, True)
                    torch.testing.assert_close(torch.random.get_rng_state(), before_rng, atol=0, rtol=0)
                    if len(actual_trace) != len(expected_trace):
                        raise AssertionError("ONNX/native token trace lengths differ")
                    for (actual_kind, actual_tokens), (expected_kind, expected_tokens) in zip(actual_trace, expected_trace):
                        if actual_kind != expected_kind or len(actual_tokens) != len(expected_tokens):
                            raise AssertionError("ONNX/native token trace structure differs")
                        for actual_ids, expected_ids in zip(actual_tokens, expected_tokens):
                            torch.testing.assert_close(actual_ids, expected_ids, atol=0, rtol=0)
                    if actual.raw_paths.shape != (batch, samples, horizon, 6):
                        raise AssertionError("Canonical raw forecast shape differs")
                    for actual_time, expected_time in zip(actual.timestamps, expected.timestamps):
                        pd.testing.assert_index_equal(actual_time, expected_time)
                    cases.append({"batch": batch, "samples": samples, "history": history,
                                  "horizon": horizon, "max_context": max_context, "seed": seed,
                                  "sampled_token_trace_exact": True,
                                  "raw_max_abs": _close(actual.raw_paths, expected.raw_paths, atol=atol, rtol=rtol),
                                  "repaired_max_abs": _close(actual.repaired_paths, expected.repaired_paths, atol=atol, rtol=rtol)})
    return cases


def integrity_negative_controls(bundle, *, provider="CPUExecutionProvider"):
    """Prove missing/tampered graph rejection on disposable copies, not source."""
    cases = []
    with tempfile.TemporaryDirectory(prefix="kronos-onnx-integrity-") as temporary:
        copy = Path(temporary) / "bundle"
        shutil.copytree(bundle, copy)
        for name in ("encode", "s1", "s2", "decode"):
            path = copy / f"{name}.onnx"
            original = path.read_bytes()
            for condition in ("tampered", "missing"):
                if condition == "tampered":
                    path.write_bytes(original + b"integrity-negative-control")
                else:
                    path.unlink()
                try:
                    load_onnx_bundle(copy, provider=provider)
                except ValueError as exc:
                    expected_message = "Graph hash mismatch" if condition == "tampered" else "Missing or non-regular bundle file"
                    if expected_message not in str(exc):
                        raise AssertionError(f"Wrong integrity rejection for {name}/{condition}: {exc}") from exc
                    cases.append({"graph": name, "condition": condition, "rejected": True})
                else:
                    raise AssertionError(f"Accepted {condition} graph: {name}")
                finally:
                    path.write_bytes(original)
    return cases


def _traces_equal(left, right):
    return len(left) == len(right) and all(
        left_kind == right_kind and len(left_tokens) == len(right_tokens)
        and all(torch.equal(a, b) for a, b in zip(left_tokens, right_tokens))
        for (left_kind, left_tokens), (right_kind, right_tokens) in zip(left, right)
    )


def _assert_stochastic_traces(first, repeat, alternatives):
    if not _traces_equal(first, repeat):
        raise AssertionError("Same-seed sampled token traces must repeat exactly")
    if not alternatives or all(_traces_equal(first, other) for other in alternatives):
        raise AssertionError("Different seeds must vary the sampled token trace")


def stochastic_discrimination(tokenizer, model, onnx_tokenizer, onnx_model, *, seed=20261024):
    """Require true seed sensitivity, then reject a real greedy negative control.

    Both controls run the canonical API with real modules. top_k=1 restricts the
    negative-control distribution to the greedy token; it never replaces model
    outputs or alters the stochastic parity calls.
    """
    history, horizon, samples, context = 3, 9, 3, 4
    step = np.arange(history, dtype=np.float32)
    opening = 100 + step * 0.3
    closing = opening + np.sin(step) * 0.2
    volume = 1000 + step * 11
    frame = pd.DataFrame({"open": opening, "high": np.maximum(opening, closing) + 0.5,
                          "low": np.minimum(opening, closing) - 0.5, "close": closing,
                          "volume": volume, "amount": volume * closing})
    times = pd.date_range("2025-01-02", periods=history + horizon, freq="h")
    seeds = (seed, seed, seed + 1, seed + 17)
    predictors = (
        KronosPredictor(model, tokenizer, device="cpu", max_context=context),
        KronosPredictor(onnx_model, onnx_tokenizer, device="cpu", max_context=context),
    )
    observed = []
    before_rng = torch.random.get_rng_state().clone()
    for predictor in predictors:
        traces, forecasts = [], []
        for selected_seed in seeds:
            with _token_trace(predictor.tokenizer, predictor.model) as trace:
                result = predictor.forecast(
                    frame, pd.Series(times[:history]), pd.Series(times[history:]),
                    pred_len=horizon, T=0.8, top_k=0, top_p=0.9,
                    sample_count=samples, seed=selected_seed, verbose=False, use_cache=False)
            traces.append(trace)
            forecasts.append(result)
        _assert_stochastic_traces(traces[0], traces[1], traces[2:])
        _close(forecasts[0].raw_paths, forecasts[1].raw_paths, atol=0, rtol=0)
        greedy_traces = []
        for selected_seed in seeds:
            with _token_trace(predictor.tokenizer, predictor.model) as trace:
                predictor.forecast(
                    frame, pd.Series(times[:history]), pd.Series(times[history:]),
                    pred_len=horizon, T=0.8, top_k=1, top_p=1.0,
                    sample_count=samples, seed=selected_seed, verbose=False, use_cache=False)
            greedy_traces.append(trace)
        try:
            _assert_stochastic_traces(greedy_traces[0], greedy_traces[1], greedy_traces[2:])
        except AssertionError as exc:
            if str(exc) != "Different seeds must vary the sampled token trace":
                raise
        else:
            raise AssertionError("Greedy negative control incorrectly passed stochastic discrimination")
        observed.append((traces, forecasts))
    for index in range(len(seeds)):
        if not _traces_equal(observed[0][0][index], observed[1][0][index]):
            raise AssertionError("Native/ONNX multi-seed token traces differ")
        _close(observed[0][1][index].raw_paths, observed[1][1][index].raw_paths, atol=3e-4, rtol=3e-5)
        _close(observed[0][1][index].repaired_paths, observed[1][1][index].repaired_paths, atol=3e-4, rtol=3e-5)
    torch.testing.assert_close(torch.random.get_rng_state(), before_rng, atol=0, rtol=0)
    return {"seeds": list(seeds), "same_seed_repeatable": True, "different_seed_trace_variation": True,
            "greedy_negative_control_rejected": True, "batch": 1, "samples": samples,
            "history": history, "horizon": horizon, "max_context": context}


def verify_onnx_parity(tokenizer_checkpoint, model_checkpoint, bundle, *, provider="CPUExecutionProvider"):
    """Run the finite CPU oracle matrix; return evidence only after all passes."""
    tokenizer, _ = load_local_checkpoint(tokenizer_checkpoint, kind="tokenizer")
    model, _ = load_local_checkpoint(model_checkpoint, kind="model")
    onnx_tokenizer, onnx_model = load_onnx_bundle(bundle, provider=provider)
    for native, exported in ((tokenizer, onnx_tokenizer), (model, onnx_model)):
        if any(native.checkpoint_identity[key] != exported.checkpoint_identity[key]
               for key in ("sha256", "config_sha256")):
            raise ValueError("Parity oracle checkpoint/config differs from exported bundle lineage")
    return {
        "bundle_sha256": onnx_model.checkpoint_identity["onnx_bundle_sha256"],
        "provider": provider,
        "components": component_parity(tokenizer, model, onnx_tokenizer, onnx_model),
        "forecasts": forecast_parity(tokenizer, model, onnx_tokenizer, onnx_model),
        "stochastic_discrimination": stochastic_discrimination(tokenizer, model, onnx_tokenizer, onnx_model),
        "integrity_negative_controls": integrity_negative_controls(bundle, provider=provider),
        "scope": "Finite local-checkpoint matrix only; no speedup or universal stochastic parity claim",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, type=Path, help="Local complete tokenizer checkpoint directory")
    parser.add_argument("--model", required=True, type=Path, help="Local complete predictor checkpoint directory")
    parser.add_argument("--output", required=True, type=Path, help="Bundle directory (must be absent for export)")
    parser.add_argument("--provider", default="CPUExecutionProvider")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify", action="store_true", help="Run numerical/stochastic/integrity parity after export")
    action.add_argument("--verify-only", action="store_true", help="Verify an existing bundle without exporting")
    args = parser.parse_args(argv)
    result = {}
    if not args.verify_only:
        manifest = export_onnx_bundle(args.tokenizer, args.model, args.output)
        result["export"] = {"bundle_sha256": manifest["bundle_sha256"], "path": str(args.output),
                            "runtime_parity_exercised": False}
    if args.verify or args.verify_only:
        result["parity"] = verify_onnx_parity(args.tokenizer, args.model, args.output, provider=args.provider)
        if "export" in result:
            result["export"]["runtime_parity_exercised"] = True
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
