"""Write golden tensors of this repository's Python engine for the Rust parity tests.

Usage, from the repository root with the project environment::

    HF_HUB_OFFLINE=1 .venv/bin/python rust/parity/make_goldens.py --out rust/target/parity-goldens

The output folder is not tracked by git. For each device (``cpu``, and ``cuda`` when available) it
holds:

* ``components.safetensors``: the normalised context and its stamps exactly as ``KronosPredictor``
  hands them to ``auto_regressive_inference``; tokenizer ids and decode; predictor ``decode_s1``
  logits and context; ``decode_s2`` logits for one query and for a full-length query; and the KV
  cache path ``decode_s1_cached``: a prefill, single-row appends and one multi-row append.
* ``sampler.safetensors``: fixed logits and uniforms; per setting, the filtered probabilities of
  ``sample_from_logits`` and the ids an inverse-CDF draw takes with those uniforms.
* ``forecast_<case>.safetensors``: ``KronosPredictor.forecast`` outputs (raw and repaired paths, mean
  frame, sampled ids). Greedy cases use the repository sampler unchanged (``top_k=1`` leaves one
  token, so the torch generator does not matter). Uniform cases replace ``torch.multinomial`` by the
  inverse-CDF draw over the repository's own filtered probabilities, fed with recorded uniforms, so
  the Rust engine can replay the same draws; everything else is the repository code path. Every case
  runs once with ``use_cache=False`` and once, as ``<case>_cache``, with ``use_cache=True``.

``meta.json`` records versions, the checkpoint folders and hashes, and the parameters of every case.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from parity_common import MODEL_REPO, TOKENIZER_REPO, load_models, resolve_checkpoint, synthetic_bars
from conditioned_fixture import write_conditioned_fixture

import model.kronos as kronos_module
from model import KronosPredictor

BAR_COUNT = 600
MAX_CONTEXT = 512
# Rows of the KV cache component golden: prefill, then single-row appends, then one last chunk.
CACHE_PREFILL = 392
CACHE_CHUNK = 4
SAMPLER_SETTINGS = [
    {"name": "plain", "T": 1.0, "top_k": 0, "top_p": 1.0},
    {"name": "top_p", "T": 1.0, "top_k": 0, "top_p": 0.9},
    {"name": "top_k", "T": 0.7, "top_k": 50, "top_p": 1.0},
    {"name": "both", "T": 1.3, "top_k": 20, "top_p": 0.8},
    {"name": "greedy", "T": 1.0, "top_k": 1, "top_p": 1.0},
]


def forecast_cases(device: str) -> list[dict]:
    """Requests per device; the CPU cases are shorter to keep the run time low.

    ``uniform_cross`` starts below ``max_context`` and crosses it: with the cache, the first steps
    append to it, then the window slides and the remaining steps recompute it.
    """
    gpu = device == "cuda"
    cases = [
        {"name": "greedy_400", "history": [0, 400], "pred_len": 60 if gpu else 16, "sample_count": 1,
         "T": 1.0, "top_k": 1, "top_p": 1.0, "sampler": "repository"},
        {"name": "uniform_400", "history": [0, 400], "pred_len": 60 if gpu else 8,
         "sample_count": 10 if gpu else 4, "T": 1.0, "top_k": 0, "top_p": 0.9, "sampler": "inverse_cdf"},
        {"name": "greedy_slide", "history": [0, 520], "pred_len": 8 if gpu else 4, "sample_count": 1,
         "T": 1.0, "top_k": 1, "top_p": 1.0, "sampler": "repository"},
        {"name": "uniform_cross", "history": [0, 500 if gpu else 508], "pred_len": 20 if gpu else 8,
         "sample_count": 4 if gpu else 2, "T": 1.0, "top_k": 0, "top_p": 0.9, "sampler": "inverse_cdf"},
    ]
    plain = [dict(case, use_cache=False) for case in cases]
    cached = [dict(case, name=f"{case['name']}_cache", use_cache=True) for case in cases]
    return plain + cached


def wall_seconds(timestamps: pd.Series) -> np.ndarray:
    """Local wall-clock time counted as UTC seconds, the input of the Rust calendar."""
    naive = pd.DatetimeIndex(timestamps).tz_localize(None)
    return (naive.asi8 // 10**9).astype(np.int64)


def inverse_cdf(probs: torch.Tensor, uniforms: torch.Tensor) -> torch.Tensor:
    """First index whose cumulative probability reaches ``u`` times the row total (Rust ``draw``)."""
    cdf = probs.cumsum(-1)
    return (cdf < uniforms[:, None] * cdf[:, -1:]).sum(-1).clamp(max=probs.shape[-1] - 1)


def filtered_probs(logits, temperature, top_k, top_p):
    """The probabilities ``sample_from_logits`` draws from, using the repository filter."""
    logits = logits / temperature
    if top_k > 0 or top_p < 1.0:
        logits = kronos_module.top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
    return F.softmax(logits, dim=-1)


class Recorder:
    """Replaces ``sample_from_logits`` for one forecast and records every draw."""

    def __init__(self, uniforms: np.ndarray | None):
        self.uniforms = uniforms
        self.position = 0
        self.draws: list[torch.Tensor] = []
        self.original = kronos_module.sample_from_logits

    def __call__(self, logits, temperature=1.0, top_k=None, top_p=None, sample_logits=True, generator=None):
        if self.uniforms is None:
            ids = self.original(logits, temperature, top_k, top_p, sample_logits, generator)
        else:
            rows = logits.shape[0]
            u = torch.from_numpy(self.uniforms[self.position:self.position + rows]).to(logits.device)
            self.position += rows
            probs = filtered_probs(logits, temperature, top_k or 0, 1.0 if top_p is None else top_p)
            ids = inverse_cdf(probs, u)[:, None]
        self.draws.append(ids[:, 0].cpu())
        return ids

    def __enter__(self):
        kronos_module.sample_from_logits = self
        return self

    def __exit__(self, *exc):
        kronos_module.sample_from_logits = self.original


class CaptureInputs:
    """Records the tensors ``KronosPredictor.generate`` passes to ``auto_regressive_inference``."""

    def __init__(self):
        self.original = kronos_module.auto_regressive_inference
        self.args = None

    def __call__(self, tokenizer, model, x, x_stamp, y_stamp, *args, **kwargs):
        self.args = (x.clone(), x_stamp.clone(), y_stamp.clone())
        return self.original(tokenizer, model, x, x_stamp, y_stamp, *args, **kwargs)

    def __enter__(self):
        kronos_module.auto_regressive_inference = self
        return self

    def __exit__(self, *exc):
        kronos_module.auto_regressive_inference = self.original


def run_forecast(predictor, bars, case, uniforms):
    start, end = case["history"]
    horizon = case["pred_len"]
    history = bars.iloc[start:end]
    future = bars["timestamps"].iloc[end:end + horizon]
    with CaptureInputs() as capture, Recorder(uniforms) as recorder:
        result = predictor.forecast(
            history[["open", "high", "low", "close", "volume", "amount"]],
            history["timestamps"], future, horizon, T=case["T"], top_k=case["top_k"],
            top_p=case["top_p"], sample_count=case["sample_count"], verbose=False, seed=0,
            use_cache=case["use_cache"])
    cache = result.metadata["cache"]
    if cache["used"] != case["use_cache"]:
        raise SystemExit(f"{case['name']}: cache requested {case['use_cache']}, used {cache['used']}")
    case["python_cache"] = cache
    draws = torch.stack(recorder.draws).view(horizon, 2, case["sample_count"])
    normalization = result.metadata["series"][0]["normalization"]
    tensors = {
        "raw": torch.from_numpy(np.ascontiguousarray(result.raw_paths[0], dtype=np.float32)),
        "repaired": torch.from_numpy(np.ascontiguousarray(result.repaired_paths[0], dtype=np.float32)),
        "mean": torch.from_numpy(np.ascontiguousarray(result.mean_frame().to_numpy(), dtype=np.float32)),
        "s1_tokens": draws[:, 0].contiguous(),
        "s2_tokens": draws[:, 1].contiguous(),
        "norm_mean": torch.tensor(normalization["mean"], dtype=torch.float32),
        "norm_std": torch.tensor(normalization["std"], dtype=torch.float32),
        "x_norm": capture.args[0].cpu().contiguous(),
    }
    levels = np.array([0.0, 0.1, 0.5, 0.9, 1.0], dtype=np.float64)
    tensors["quantile_levels"] = torch.from_numpy(levels)
    from model.forecast import ForecastResult
    risk = ForecastResult(tensors["raw"].numpy()[None], tensors["repaired"].numpy()[None],
                          result.timestamps, result.metadata)
    entry = float(history["close"].iloc[-1])
    lower, upper = entry * .999, entry * 1.001
    tensors["risk_levels"] = torch.tensor([lower, upper, entry], dtype=torch.float64)
    from kronos_ops.evaluation import compute_ensemble_metrics
    observed = bars["close"].iloc[end:end + horizon].to_numpy(dtype=np.float64)
    tensors["score_truth"] = torch.from_numpy(observed.copy())
    for kind in ("raw", "repaired"):
        tensors[f"quantiles_{kind}"] = torch.from_numpy(np.quantile(
            tensors[kind].numpy(), levels, axis=0, method="linear"))
        rows = []
        for step, value in enumerate(observed):
            actual = pd.DataFrame({"origin_timestamp": [history["timestamps"].iloc[-1]],
                                   "timestamps": [future.iloc[step]], "close": [value]})
            metric = compute_ensemble_metrics(tensors[kind].numpy()[:, step, 3][None, :], actual, actual)
            rows.append([metric[k] for k in ("crps", "interval_score", "coverage", "sharpness")])
        tensors[f"scores_{kind}"] = torch.tensor(rows, dtype=torch.float64)
        hit = risk.first_touch(lower, upper, kind=kind)
        exc = risk.excursions(entry, kind=kind)
        for key, values in (("volatility", risk.volatility(kind=kind)),
                            ("favorable", exc["favorable"]), ("adverse", exc["adverse"]),
                            ("step", hit["step"])):
            tensors[f"{key}_{kind}"] = torch.from_numpy(values[0])
        names = ["neither", "lower", "upper", "both"]
        tensors[f"touch_{kind}"] = torch.tensor([names.index(v) for v in hit["outcome"][0]])
    if uniforms is not None:
        if recorder.position != len(uniforms):
            raise SystemExit(f"{case['name']}: used {recorder.position} of {len(uniforms)} uniforms")
        tensors["uniforms"] = torch.from_numpy(uniforms)
    return tensors, capture.args


@torch.no_grad()
def components(model, tokenizer, x_norm, x_stamp):
    s1, s2 = tokenizer.encode(x_norm, half=True)
    decoded = tokenizer.decode([s1, s2], half=True)
    stamp = x_stamp.long()
    s1_logits, context = model.decode_s1(s1, s2, stamp)
    query = s1_logits[:, -1].argmax(-1, keepdim=True)
    # KV cache: prefill of the first CACHE_PREFILL rows, single-row appends up to CACHE_CHUNK rows
    # before the end, then one multi-row append (the masked branch of forward_cached).
    length = s1.shape[1]
    logits, cached_context, cache = model.decode_s1_cached(
        s1[:, :CACHE_PREFILL], s2[:, :CACHE_PREFILL], stamp[:, :CACHE_PREFILL], None, MAX_CONTEXT)
    appended = [logits]
    for row in range(CACHE_PREFILL, length - CACHE_CHUNK):
        logits, cached_context, cache = model.decode_s1_cached(
            s1[:, row:row + 1], s2[:, row:row + 1], stamp[:, row:row + 1], cache, MAX_CONTEXT)
        appended.append(logits)
    tail = slice(length - CACHE_CHUNK, length)
    logits, cached_context, cache = model.decode_s1_cached(
        s1[:, tail], s2[:, tail], stamp[:, tail], cache, MAX_CONTEXT)
    appended.append(logits)
    return {
        "x_norm": x_norm, "x_stamp": stamp, "s1_ids": s1, "s2_ids": s2, "decoded": decoded,
        "s1_logits": s1_logits, "context": context, "s2_query": query,
        "s2_logits_query": model.decode_s2(context, query),
        "s2_logits_full": model.decode_s2(context, s1),
        "cached_s1_logits": torch.cat(appended, 1), "cached_context": cached_context.clone(),
    }


@torch.no_grad()
def sampler_goldens(device):
    generator = torch.Generator().manual_seed(0)
    logits = (torch.randn(64, 1024, generator=generator) * 3).to(device)
    uniforms = (1.0 - np.random.default_rng(1).random(64, dtype=np.float32)).astype(np.float32)
    u = torch.from_numpy(uniforms).to(device)
    out = {"logits": logits, "uniforms": torch.from_numpy(uniforms)}
    for setting in SAMPLER_SETTINGS:
        probs = filtered_probs(logits, setting["T"], setting["top_k"], setting["top_p"])
        out[f"probs_{setting['name']}"] = probs
        out[f"ids_{setting['name']}"] = inverse_cdf(probs, u)
    return out


def save(path: Path, tensors: dict) -> None:
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, help="output folder (keep it outside git)")
    parser.add_argument("--devices", default="cpu,cuda", help="comma-separated: cpu, cuda")
    parser.add_argument("--require-cuda", action="store_true",
                        help="fail unless CUDA is requested and available; use for CUDA evidence")
    parser.add_argument("--model-dir", help="Kronos-small folder instead of the Hugging Face cache")
    parser.add_argument("--tokenizer-dir", help="Kronos-Tokenizer-base folder instead of the cache")
    args = parser.parse_args()
    requested = args.devices.split(",")
    if not requested or any(d not in ("cpu", "cuda") for d in requested) or len(set(requested)) != len(requested):
        parser.error("--devices must contain cpu and/or cuda, without duplicates")
    if args.require_cuda and ("cuda" not in requested or not torch.cuda.is_available()):
        parser.error("--require-cuda needs --devices containing cuda and an available CUDA device")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoints = {"model": resolve_checkpoint(MODEL_REPO, args.model_dir),
                   "tokenizer": resolve_checkpoint(TOKENIZER_REPO, args.tokenizer_dir)}
    bars = synthetic_bars(BAR_COUNT)
    values = bars[["open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
    save(out / "bars.safetensors", {"values": torch.from_numpy(values),
                                     "wall_seconds": torch.from_numpy(wall_seconds(bars["timestamps"]))})
    bars.to_csv(out / "bars.csv", index=False)

    devices = [d for d in args.devices.split(",") if d == "cpu" or torch.cuda.is_available()]
    meta = {
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "checkpoints": checkpoints, "bars": BAR_COUNT, "max_context": MAX_CONTEXT, "clip": 5.0,
        "cache_prefill": CACHE_PREFILL, "cache_chunk": CACHE_CHUNK,
        "sampler_settings": SAMPLER_SETTINGS, "devices": {},
    }
    for device in devices:
        model, tokenizer = load_models(checkpoints["model"]["dir"], checkpoints["tokenizer"]["dir"])
        predictor = KronosPredictor(model, tokenizer, device=f"{device}:0" if device == "cuda" else device,
                                    max_context=MAX_CONTEXT)
        folder = out / device
        folder.mkdir(exist_ok=True)
        cases = forecast_cases(device)
        captured = None
        for case in cases:
            uniforms = None
            if case["sampler"] == "inverse_cdf":
                count = case["pred_len"] * 2 * case["sample_count"]
                uniforms = (1.0 - np.random.default_rng(2).random(count, dtype=np.float32)).astype(np.float32)
            tensors, args_used = run_forecast(predictor, bars, case, uniforms)
            save(folder / f"forecast_{case['name']}.safetensors", tensors)
            if case["name"] == "greedy_400":
                captured = args_used
        save(folder / "components.safetensors", components(predictor.model, predictor.tokenizer,
                                                            captured[0], captured[1]))
        save(folder / "sampler.safetensors", sampler_goldens(predictor.model.head.proj_s1.weight.device))
        meta["devices"][device] = {
            "name": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor() or "cpu",
            "cases": cases,
        }
        print(f"{device}: wrote {len(cases)} forecast cases, components and sampler goldens")
    meta["synthetic_conditioned"] = write_conditioned_fixture(out, devices, Recorder)
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
