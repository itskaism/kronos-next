"""Prepared inputs reuse computation without sharing mutable generation state."""
import copy

import numpy as np
import pandas as pd
import pytest
import torch

from model import KronosPredictor
from tests.data.synthetic_financial import FEATURE_NAMES, synthetic_bars
from tests.test_core_numerics import tiny_pair


def request(batch=1, history=3, horizon=6):
    bars = synthetic_bars(history + horizon + batch)
    frames, xt, yt = [], [], []
    for index in range(batch):
        frames.append(bars[FEATURE_NAMES].iloc[index:index + history].copy())
        xt.append(pd.Series(bars["timestamps"].iloc[index:index + history].to_numpy(copy=True)))
        yt.append(pd.Series(bars["timestamps"].iloc[index + history:index + history + horizon].to_numpy(copy=True)))
    return frames, xt, yt, horizon


@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize("batch,samples", [(1, 1), (1, 3), (2, 3)])
@pytest.mark.parametrize("history", [2, 4, 8])
def test_prepared_forecasts_match_ordinary_paths_and_receipts(use_cache, batch, samples, history):
    torch.manual_seed(147)
    model, tokenizer = tiny_pair(dropout=.2)
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    args = request(batch, history)
    with predictor.prepare_batch(*args, use_cache=use_cache) as prepared:
        for seed in (31, 12, 31):
            options = dict(sample_count=samples, seed=seed, T=.8, top_k=3, top_p=.9, verbose=False)
            actual = prepared.forecast(**options)
            expected = predictor.forecast_batch(*args, use_cache=use_cache, **options)
            np.testing.assert_array_equal(actual.raw_paths, expected.raw_paths)
            np.testing.assert_array_equal(actual.repaired_paths, expected.repaired_paths)
            assert actual.metadata == expected.metadata


@pytest.mark.parametrize("use_cache", [False, True])
def test_prepare_encodes_and_prefills_once(monkeypatch, use_cache):
    model, tokenizer = tiny_pair()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=8)
    frames, xt, yt, horizon = request(history=3, horizon=2)
    calls = {"encode": 0, "prefill": 0}
    private = predictor
    encode, decode = private.tokenizer.encode, private.model.decode_s1_cached

    def record_encode(*args, **kwargs):
        calls["encode"] += 1
        return encode(*args, **kwargs)

    def record_decode(pre, post, stamp, cache, capacity):
        if cache is None:
            calls["prefill"] += 1
        return decode(pre, post, stamp, cache, capacity)

    monkeypatch.setattr(private.tokenizer, "encode", record_encode)
    monkeypatch.setattr(private.model, "decode_s1_cached", record_decode)
    prepared = predictor.prepare(frames[0], xt[0], yt[0], horizon, use_cache=use_cache)
    for samples in (1, 3, 2):
        prepared.forecast(sample_count=samples, seed=17)
    assert calls == {"encode": 1, "prefill": int(use_cache)}


def test_prepared_snapshot_is_independent_of_input_and_return_value_mutations():
    model, tokenizer = tiny_pair()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    frames, xt, yt, horizon = request()
    prepared = predictor.prepare(frames[0], xt[0], yt[0], horizon, use_cache=True)
    expected = prepared.forecast(sample_count=2, seed=9)
    frames[0].iloc[:, :] = 9999
    xt[0].iloc[:] += pd.Timedelta(days=8)
    yt[0].iloc[:] += pd.Timedelta(days=8)
    actual = prepared.forecast(sample_count=2, seed=9)
    np.testing.assert_array_equal(actual.raw_paths, expected.raw_paths)
    assert actual.metadata == expected.metadata
    assert all(actual_index.equals(expected_index)
               for actual_index, expected_index in zip(actual.timestamps, expected.timestamps))
    actual.raw_paths[:] = 0
    actual.timestamps[0].values[0] += np.timedelta64(1, "h")
    again = prepared.forecast(sample_count=2, seed=9)
    np.testing.assert_array_equal(again.raw_paths, expected.raw_paths)
    assert again.timestamps[0].equals(expected.timestamps[0])


def test_prepared_timeframe_conditioned_batch_preserves_identities():
    model, tokenizer = tiny_pair()
    model.configure_timeframes(["M1", "H1"])
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    args = request(batch=2)
    prepared = predictor.prepare_batch(*args, timeframes=["M1", "H1"], use_cache=True)
    actual = prepared.forecast(sample_count=2, seed=3)
    expected = predictor.forecast_batch(*args, timeframes=["M1", "H1"], use_cache=True,
                                        sample_count=2, seed=3, verbose=False)
    np.testing.assert_array_equal(actual.raw_paths, expected.raw_paths)
    assert actual.metadata == expected.metadata


@pytest.mark.parametrize("change", ["weight", "tokenizer", "dtype", "clip", "context", "heads"])
def test_prepared_context_refuses_changed_source_weights_or_settings(change):
    model, tokenizer = tiny_pair()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=8)
    prepared = predictor.prepare_batch(*request(), use_cache=True)
    if change in ("weight", "tokenizer"):
        with torch.no_grad():
            next((model if change == "weight" else tokenizer).parameters()).add_(1)
    elif change == "dtype":
        model.double()
    elif change == "clip":
        predictor.clip = 3
    elif change == "context":
        predictor.max_context = 4
    else:
        model.n_heads += 1
    with pytest.raises(RuntimeError, match="Predictor state changed"):
        prepared.forecast()


def test_preparation_and_draw_restore_mixed_modes_and_close_releases():
    model, tokenizer = tiny_pair(dropout=.3)
    tokenizer.encoder[0].eval()
    modes = [(module, module.training) for root in (model, tokenizer) for module in root.modules()]
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=8)
    with predictor.prepare_batch(*request(), use_cache=True) as prepared:
        assert all(module.training == mode for module, mode in modes)
        prepared.forecast(seed=7)
        assert all(module.training == mode for module, mode in modes)
    prepared.close()
    with pytest.raises(RuntimeError, match="Prepared forecast is closed"):
        prepared.forecast()


def test_preparation_restores_modes_on_encoding_failure(monkeypatch):
    model, tokenizer = tiny_pair()
    tokenizer.encoder[0].eval()
    modes = [(module, module.training) for root in (model, tokenizer) for module in root.modules()]
    predictor = KronosPredictor(model, tokenizer, device="cpu")
    def fail(*args, **kwargs):
        assert not model.training and not tokenizer.training
        raise RuntimeError("encoding failed")
    monkeypatch.setattr(tokenizer, "encode", fail)
    with pytest.raises(RuntimeError, match="encoding failed"):
        predictor.prepare_batch(*request())
    assert all(module.training == mode for module, mode in modes)


def test_prepared_forecasts_refuse_onnx_explicitly():
    from model.onnx_backend import OnnxKronos
    predictor = object.__new__(KronosPredictor)
    predictor.model = object.__new__(OnnxKronos)
    _, predictor.tokenizer = tiny_pair()
    with pytest.raises(ValueError, match="native PyTorch.*ONNX"):
        predictor.prepare_batch(*request())


def test_prepared_draw_counts_retained_cache_before_forking(monkeypatch):
    import model.kronos as core
    model, tokenizer = tiny_pair()
    model.transformer.extend([copy.deepcopy(model.transformer[0]) for _ in range(7)])
    model.n_layers = 8
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=128)
    ordinary = core.forecast_workspace_bytes(model, tokenizer, batch=1, sample_count=1,
                                             max_context=128, history=3)
    monkeypatch.setattr(core, "FORECAST_WORKSPACE_BOUND", ordinary)
    prepared = predictor.prepare_batch(*request(history=3, horizon=2), use_cache=True)
    retained = core._prepared_storage_bytes(prepared._generation)
    assert retained > 128 * model.d_model * 4
    fork = core._fork_prefill
    monkeypatch.setattr(core, "_fork_prefill", lambda *args: pytest.fail("must refuse before cache allocation"))
    with pytest.raises(ValueError, match="including retained prepared tensors.*workspace bound"):
        prepared.forecast(seed=7)
    monkeypatch.setattr(core, "FORECAST_WORKSPACE_BOUND", ordinary + retained)
    monkeypatch.setattr(core, "_fork_prefill", fork)
    assert prepared.forecast(seed=7).raw_paths.shape == (1, 1, 2, 6)


def test_retained_storage_count_deduplicates_views_and_counts_capacity():
    from model.kronos import _prepared_storage_bytes
    storage = torch.empty(128, 16)
    assert _prepared_storage_bytes({"cache": storage, "initialized_view": [storage[:3], storage[:1]]}) == 128 * 16 * 4


@pytest.mark.parametrize("context", [1, 2])
def test_prepared_benchmark_accepts_small_context_bounds(tmp_path, context):
    from pathlib import Path
    from scripts.bench_prepared_forecast import main
    model, tokenizer = tiny_pair()
    model.save_pretrained(tmp_path / "model")
    tokenizer.save_pretrained(tmp_path / "tokenizer")
    report = main(["--source-root", str(Path(__file__).resolve().parents[1]),
                   "--model", str(tmp_path / "model"), "--tokenizer", str(tmp_path / "tokenizer"),
                   "--mode", "prepared", "--cache", "on", "--context", str(context),
                   "--max-context", str(context), "--horizon", "1", "--samples", "1",
                   "--warmup", "0", "--repeats", "1", "--output", str(tmp_path / "report.json")])
    assert len(report["parity"]) == 6
    assert all(case["context"] >= 1 for case in report["parity"])
