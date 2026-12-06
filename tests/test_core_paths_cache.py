"""Path contract, identities, request-local randomness and append-only KV oracles."""
import copy
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import torch

from model import ForecastResult, KronosPredictor
import model.kronos as core
from model.forecast import COLUMNS
from tests.test_core_numerics import tiny_pair


def timestamp_features(batch, length):
    rows = []
    for index in range(batch):
        start = pd.Timestamp("2025-01-29 01:07") + pd.Timedelta(days=8 * index, minutes=11 * index)
        times = pd.Series(pd.date_range(start, periods=length, freq="97min"))
        rows.append(torch.from_numpy(core.calc_time_stamps(times).to_numpy(dtype=np.float32)))
    return torch.stack(rows)


def inputs(batch=2, history=3, horizon=7):
    generator = torch.Generator().manual_seed(45)
    stamps = timestamp_features(batch, history + horizon)
    return torch.randn(batch, history, 6, generator=generator), stamps[:, :history], stamps[:, history:]


@pytest.mark.parametrize("batch,samples", [(1, 1), (1, 3), (2, 1), (2, 3)])
@pytest.mark.parametrize("history,horizon", [(1, 1), (2, 2), (3, 4), (4, 9), (6, 7)])
def test_cache_oracle_exact_tokens_and_decoded_paths(monkeypatch, batch, samples, history, horizon):
    torch.manual_seed(121)
    model, tokenizer = tiny_pair()
    model.eval()
    tokenizer.eval()
    x, xs, ys = inputs(batch, history, horizon)
    records = []
    original = core.sample_from_logits

    def record(logits, *args, **kwargs):
        result = original(logits, *args, **kwargs)
        records.append((logits.detach().clone(), result.detach().clone()))
        return result

    monkeypatch.setattr(core, "sample_from_logits", record)
    oracle = core.auto_regressive_inference(tokenizer, model, x, xs, ys, 4, horizon,
                                            sample_count=samples, seed=456, use_cache=False)
    expected_records = records[:]
    records.clear()
    cached = core.auto_regressive_inference(tokenizer, model, x, xs, ys, 4, horizon,
                                            sample_count=samples, seed=456, use_cache=True)
    assert cached.shape == (batch, samples, horizon, 6)
    assert len(records) == len(expected_records) == 2 * horizon
    for (logits, tokens), (expected_logits, expected_tokens) in zip(records, expected_records):
        torch.testing.assert_close(logits, expected_logits, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(tokens, expected_tokens, rtol=0, atol=0)
    np.testing.assert_allclose(cached, oracle, rtol=2e-5, atol=2e-6)


@torch.no_grad()
def test_append_cache_context_and_suffix_s2_match_full_prefix():
    torch.manual_seed(55)
    model, _ = tiny_pair()
    model.eval()
    pre, post = torch.randint(0, 4, (2, 2, 7))
    stamps = timestamp_features(2, 7)
    cache = None
    for end in range(2, 8):
        start = 0 if cache is None else end - 1
        actual, hidden, cache = model.decode_s1_cached(pre[:, start:end], post[:, start:end], stamps[:, start:end], cache, 7)
        expected, context = model.decode_s1(pre[:, :end], post[:, :end], stamps[:, :end])
        torch.testing.assert_close(actual, expected[:, -1:], rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(hidden, context, rtol=2e-5, atol=2e-6)
        siblings = expected.argmax(-1)
        torch.testing.assert_close(model.decode_s2(hidden, siblings[:, -1:]),
                                   model.decode_s2(context, siblings)[:, -1:], rtol=2e-5, atol=2e-6)
    with pytest.raises(ValueError, match="cannot slide"):
        model.decode_s1_cached(pre[:, :1], post[:, :1], None, cache, 7)


def test_shared_prefill_append_boundary_and_backend_fallback(monkeypatch):
    model, tokenizer = tiny_pair()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    x, xs, ys = [v.numpy() for v in inputs(2, 2, 6)]
    calls = []
    encode_batches = []
    cached, oracle, encode = model.decode_s1_cached, model.decode_s1_last, tokenizer.encode

    def record_cached(pre, post, stamp, cache, capacity):
        calls.append(("cached", pre.shape))
        return cached(pre, post, stamp, cache, capacity)

    def record_oracle(pre, post, stamp):
        calls.append(("oracle", pre.shape))
        return oracle(pre, post, stamp)

    def record_encode(values, **kwargs):
        encode_batches.append(values.shape[0])
        return encode(values, **kwargs)

    monkeypatch.setattr(model, "decode_s1_cached", record_cached)
    monkeypatch.setattr(model, "decode_s1_last", record_oracle)
    monkeypatch.setattr(tokenizer, "encode", record_encode)
    predictor.generate(x, xs, ys, 6, 1., 0, 1., 3, False, seed=17, use_cache=True)
    assert encode_batches == [2]
    assert calls == [("cached", (2, 2)), ("cached", (6, 1)), ("cached", (6, 1)),
                     ("oracle", (6, 4)), ("oracle", (6, 4)), ("oracle", (6, 4))]
    calls.clear()
    monkeypatch.setattr(model, "supports_kv_cache", False)
    predictor.generate(x, xs, ys, 6, 1., 0, 1., 3, False, seed=17, use_cache=True)
    assert all(kind == "oracle" for kind, _ in calls)


@pytest.mark.parametrize("use_cache", [False, True])
def test_seed_isolation_and_no_cache_state_leak(use_cache):
    torch.manual_seed(70)
    model, tokenizer = tiny_pair()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    x, xs, ys = [v.numpy() for v in inputs(2, 2, 7)]
    state = torch.random.get_rng_state().clone()
    np_state = np.random.get_state()
    first = predictor.generate(x, xs, ys, 7, 1., 0, 1., 3, False, seed=12, use_cache=use_cache)
    other = predictor.generate(x + .25, xs, ys, 7, 1., 0, 1., 3, False, seed=99, use_cache=use_cache)
    repeated = predictor.generate(x, xs, ys, 7, 1., 0, 1., 3, False, seed=12, use_cache=use_cache)
    different_seed = predictor.generate(x, xs, ys, 7, 1., 0, 1., 3, False, seed=13, use_cache=use_cache)
    np.testing.assert_array_equal(first, repeated)
    assert not np.array_equal(first, other)
    assert not np.array_equal(first, different_seed)
    assert not np.array_equal(first[:, 0], first[:, 1])
    torch.testing.assert_close(torch.random.get_rng_state(), state, rtol=0, atol=0)
    after = np.random.get_state()
    assert np_state[0] == after[0] and np_state[2:] == after[2:]
    np.testing.assert_array_equal(np_state[1], after[1])


def frame_inputs():
    frame = pd.DataFrame(np.arange(18).reshape(3, 6) + 10., columns=COLUMNS)
    xt = pd.date_range("2025-01-01", periods=3, freq="h", tz="Asia/Jakarta")
    yt = pd.date_range(xt[-1] + pd.Timedelta(hours=1), periods=2, freq="h")
    return frame, xt, yt


def test_predict_repairs_each_path_before_mean_and_keeps_raw(monkeypatch):
    model, tokenizer = tiny_pair()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    frame, xt, yt = frame_inputs()
    paths = np.zeros((1, 2, 2, 6), dtype=np.float32)
    paths[0, 0, :, 0] = 3
    paths[0, 1, :, 3] = 3
    paths[0, 0, :, 4:] = -5
    paths[0, 1, :, 4:] = 5
    monkeypatch.setattr(predictor, "generate", lambda *args, **kwargs: paths.copy())
    result = predictor.forecast(frame, xt, yt, 2, sample_count=2, verbose=False, seed=42)
    x = frame.to_numpy(dtype=np.float32)
    expected_raw = paths * (x.std(0) + 1e-5) + x.mean(0)
    np.testing.assert_array_equal(result.raw_paths, expected_raw)
    np.testing.assert_array_equal(result.repaired_paths, core.enforce_ohlc_invariants(expected_raw))
    projected_after_mean = core.enforce_ohlc_invariants(expected_raw.mean(axis=1))[0]
    assert not np.allclose(result.mean_frame().values, projected_after_mean)
    np.testing.assert_allclose(result.quantile_frame(.9).values, np.quantile(expected_raw[0], .9, axis=0))


def test_exact_data_timestamp_normalization_and_checkpoint_identities(monkeypatch):
    model, tokenizer = tiny_pair()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    frame, xt, yt = frame_inputs()
    monkeypatch.setattr(predictor, "generate", lambda *args, **kwargs: np.zeros((1, 1, 2, 6), dtype=np.float32))
    options = dict(seed=6, verbose=False, provenance={"data_sha256": "not-authority", "instrument": "TEST"})
    result = predictor.forecast(frame, xt, yt, 2, **options)
    series = result.metadata["series"][0]
    assert series["context_timestamps"] == [t.isoformat() for t in xt]
    assert series["forecast_timestamps"] == [t.isoformat() for t in yt]
    assert result.metadata["declared_provenance"]["data_sha256"] == "not-authority"
    assert series["data_sha256"] != "not-authority"
    assert result.metadata["calendar"] == "unknown"
    x = frame.to_numpy(dtype=np.float32)
    assert series["consumed_float32_sha256"] == hashlib.sha256(x.astype("<f4").tobytes()).hexdigest()
    np.testing.assert_array_equal(series["normalization"]["mean"], x.mean(0))
    changed_frame = frame.copy()
    changed_frame.iloc[0, 0] += 1e-10  # Distinguish source identity even when float32 rounds identically.
    changed = predictor.forecast(changed_frame, xt, yt, 2, **options).metadata["series"][0]
    assert changed["data_sha256"] != series["data_sha256"]
    assert changed["consumed_float32_sha256"] == series["consumed_float32_sha256"]
    shifted = predictor.forecast(frame, xt + pd.Timedelta(days=7), yt + pd.Timedelta(days=7), 2, **options)
    assert shifted.metadata["series"][0]["timestamp_sha256"] != series["timestamp_sha256"]
    with torch.no_grad():
        next(model.parameters()).add_(.01)
    mutated = predictor.forecast(frame, xt, yt, 2, **options)
    assert mutated.metadata["checkpoints"]["model"] != result.metadata["checkpoints"]["model"]


def test_path_analytics_and_strict_payload_roundtrip():
    raw = np.array([[[[10, 13, 7, 10, -2, -3], [10, 14, 9, 12, 1, 1], [12, 13, 8, 9, 1, 1]],
                     [[10, 11, 9, 10, 2, 3], [10, 12, 9, 11, 1, 1], [11, 13, 10, 12, 1, 1]]]], dtype=float)
    result = ForecastResult(raw, core.enforce_ohlc_invariants(raw),
                            (pd.date_range("2025-01-01", periods=3),), {"raw_quantiles": "uncalibrated"})
    np.testing.assert_allclose(result.volatility(), np.std(raw[..., 1:, 3] / raw[..., :-1, 3] - 1, axis=-1))
    mean_close = raw.mean(axis=1)[..., 3]
    assert not np.allclose(result.volatility().mean(axis=1),
                           np.std(mean_close[..., 1:] / mean_close[..., :-1] - 1, axis=-1))
    touch = result.first_touch(8, 12)
    assert touch["outcome"].tolist() == [["both", "upper"]]
    assert touch["step"].tolist() == [[0, 1]]
    no_touch = result.first_touch(1, 100)
    assert no_touch["outcome"].tolist() == [["neither", "neither"]]
    assert no_touch["step"].tolist() == [[-1, -1]]
    excursions = result.excursions(10)
    np.testing.assert_allclose(excursions["favorable"], [[.4, .3]])
    np.testing.assert_allclose(excursions["adverse"], [[-.3, -.1]])
    assert not np.allclose(excursions["favorable"].mean(axis=1), (raw.mean(axis=1)[..., 1].max(axis=-1) / 10 - 1))
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert ForecastResult.from_dict(payload).to_dict() == payload
    for change in ({"schema_version": True}, {"columns": list(reversed(COLUMNS))}, {"extra": 1}):
        with pytest.raises(ValueError):
            ForecastResult.from_dict({**payload, **change})
    malformed = copy.deepcopy(payload)
    malformed["raw_paths"][0][0][0][0] = float("nan")
    with pytest.raises(ValueError):
        ForecastResult.from_dict(malformed)


@pytest.mark.parametrize("options", [{"sample_count": 0}, {"sample_count": 1000000}, {"seed": -1},
                                      {"T": 0}, {"top_p": 0}, {"pred_len": 0}])
def test_invalid_requests_fail_before_encode(monkeypatch, options):
    model, tokenizer = tiny_pair()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    monkeypatch.setattr(tokenizer, "encode", lambda *args, **kwargs: pytest.fail("allocated before validation"))
    frame, xt, yt = frame_inputs()
    args = dict(pred_len=2, sample_count=1, verbose=False)
    args.update(options)
    with pytest.raises(ValueError):
        predictor.predict(frame, xt, yt, **args)


@torch.no_grad()
def test_last_row_projection_retains_full_hidden_context():
    model, _ = tiny_pair()
    model.eval()
    pre, post = torch.randint(0, 4, (2, 2, 5))
    expected, expected_context = model.decode_s1(pre, post)
    projected_shapes = []
    handle = model.head.proj_s1.register_forward_pre_hook(
        lambda module, args: projected_shapes.append(tuple(args[0].shape)))
    try:
        actual, context = model.decode_s1_last(pre, post)
        cached, cached_context, _ = model.decode_s1_cached(pre, post, None, None, 8)
    finally:
        handle.remove()
    assert projected_shapes == [(2, 1, model.d_model), (2, 1, model.d_model)]
    torch.testing.assert_close(actual, expected[:, -1:])
    torch.testing.assert_close(cached, expected[:, -1:])
    torch.testing.assert_close(context, expected_context)
    torch.testing.assert_close(cached_context, expected_context)


def test_dst_timestamps_preserve_exact_named_timezone_roundtrip():
    times = pd.date_range("2025-11-02 00:00", periods=5, freq="h", tz="America/New_York")
    raw = np.ones((1, 2, 5, 6))
    result = ForecastResult(raw, raw.copy(), (times,), {})
    restored = ForecastResult.from_dict(result.to_dict())
    assert restored.timestamps[0].equals(times)
    assert restored.to_dict() == result.to_dict()


def test_one_row_volatility_and_invalid_analytics_are_explicit():
    raw = np.ones((1, 1, 1, 6))
    result = ForecastResult(raw, raw.copy(), (pd.date_range("2025-01-01", periods=1),), {})
    assert np.isnan(result.volatility()).all()
    with pytest.raises(ValueError, match="strictly below"):
        result.first_touch(1, 1)
    with pytest.raises(ValueError, match="positive"):
        result.excursions(0)
    with pytest.raises(ValueError, match="kind"):
        result.mean_frame(kind="unknown")
    with pytest.raises(ValueError, match="batch_index"):
        result.mean_frame(-1)
    with pytest.raises(ValueError, match="q must"):
        result.quantile_frame(float("nan"))


@pytest.mark.parametrize("count", [2**61, np.int64(2**61)])
@pytest.mark.parametrize("entrypoint", ["generate", "auto_regressive_inference"])
def test_huge_integer_sample_counts_reject_before_encode(monkeypatch, count, entrypoint):
    model, tokenizer = tiny_pair()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    monkeypatch.setattr(tokenizer, "encode", lambda *a, **kw: pytest.fail("encoder reached for oversized request"))
    x, xs, ys = inputs(1, 3, 1)
    with pytest.raises(ValueError, match="allocation bound"):
        if entrypoint == "generate":
            predictor.generate(x.numpy(), xs.numpy(), ys.numpy(), 1, 1., 0, 1., count, False)
        else:
            core.auto_regressive_inference(tokenizer, model, x, xs, ys, 4, 1, sample_count=count)


@pytest.mark.parametrize("invalid", ["history", "horizon"])
def test_timestamp_shapes_reject_before_conversion_and_transfer(monkeypatch, invalid):
    model, tokenizer = tiny_pair()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    x = np.zeros((1, 3, 6), dtype=np.float64)
    xs = np.zeros((1, 2 if invalid == "history" else 3, 5), dtype=np.float64)
    ys = np.zeros((1, 2 if invalid == "horizon" else 1, 5), dtype=np.float64)
    monkeypatch.setattr(core.np, "asarray", lambda *a, **kw: pytest.fail("dtype conversion reached"))
    monkeypatch.setattr(core.torch, "from_numpy", lambda *a, **kw: pytest.fail("tensor conversion reached"))
    with pytest.raises(ValueError, match="Timestamp feature shapes"):
        predictor.generate(x, xs, ys, 1, 1., 0, 1., 1, False)


@pytest.mark.parametrize("fields", [("raw_paths",), ("repaired_paths",), ("raw_paths", "repaired_paths")])
def test_payload_boolean_numeric_leaves_are_not_coerced(fields):
    raw = np.ones((1, 1, 1, 6))
    payload = ForecastResult(raw, raw.copy(), (pd.date_range("2025-01-01", periods=1),), {}).to_dict()
    for field in fields:
        payload[field][0][0][0][0] = True
    with pytest.raises(ValueError, match="not booleans"):
        ForecastResult.from_dict(payload)


@torch.no_grad()
def test_shifted_or_wrong_batch_timestamp_changes_logits():
    torch.manual_seed(55)
    model, _ = tiny_pair()
    model.eval()
    pre, post = torch.randint(0, 4, (2, 2, 7))
    stamps = timestamp_features(2, 7)
    _, _, correct_cache = model.decode_s1_cached(pre[:, :2], post[:, :2], stamps[:, :2], None, 4)
    _, _, wrong_cache = model.decode_s1_cached(pre[:, :2], post[:, :2], stamps[:, :2], None, 4)
    correct, _, _ = model.decode_s1_cached(pre[:, 2:3], post[:, 2:3], stamps[:, 2:3], correct_cache, 4)
    wrong, _, _ = model.decode_s1_cached(pre[:, 2:3], post[:, 2:3], stamps[:, 1:2], wrong_cache, 4)
    assert not torch.allclose(correct, wrong, rtol=2e-5, atol=2e-6)
    correct_window, _ = model.decode_s1_last(pre[:, 1:5], post[:, 1:5], stamps[:, 1:5])
    wrong_window, _ = model.decode_s1_last(pre[:, 1:5], post[:, 1:5], stamps[:, :4])
    assert not torch.allclose(correct_window, wrong_window, rtol=2e-5, atol=2e-6)
    wrong_batch, _ = model.decode_s1_last(pre[:, 1:5], post[:, 1:5], stamps.roll(1, dims=0)[:, 1:5])
    assert not torch.allclose(correct_window, wrong_batch, rtol=2e-5, atol=2e-6)


def test_public_defaults_use_oracle_and_report_no_cache(monkeypatch):
    model, tokenizer = tiny_pair()
    model.eval()
    tokenizer.eval()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    monkeypatch.setattr(model, "decode_s1_cached", lambda *a, **kw: pytest.fail("cache must be opt-in"))
    x, xs, ys = inputs(1, 3, 2)
    core.auto_regressive_inference(tokenizer, model, x, xs, ys, 4, 2, sample_count=1, seed=42)
    predictor.generate(x.numpy(), xs.numpy(), ys.numpy(), 2, 1., 1, 1., 1, False, seed=42)
    frame, xt, yt = frame_inputs()
    single = predictor.forecast(frame, xt, yt, 2, verbose=False, seed=42)
    batch = predictor.forecast_batch([frame], [xt], [yt], 2, verbose=False, seed=42)
    for result in (single, batch):
        assert result.metadata["cache"]["requested"] is False
        assert result.metadata["cache"]["used"] is False
        assert result.metadata["cache"]["shared_prefill"] is False
        assert result.metadata["cache"]["append_steps"] == 0
        assert result.metadata["cache"]["oracle_steps"] == 2


@torch.no_grad()
@pytest.mark.parametrize("append_length", [1, 2])
def test_cached_one_and_multiple_token_append_parity(append_length):
    model, _ = tiny_pair()
    model.eval()
    end = 2 + append_length
    pre, post = torch.randint(0, 4, (2, 2, end))
    stamps = timestamp_features(2, end)
    _, _, cache = model.decode_s1_cached(pre[:, :2], post[:, :2], stamps[:, :2], None, 8)
    actual, hidden, _ = model.decode_s1_cached(pre[:, 2:], post[:, 2:], stamps[:, 2:], cache, 8)
    expected, context = model.decode_s1(pre, post, stamps)
    torch.testing.assert_close(actual, expected[:, -1:], rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(hidden, context, rtol=2e-5, atol=2e-6)
