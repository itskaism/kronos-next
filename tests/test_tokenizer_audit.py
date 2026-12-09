"""Tokenizer diagnostics share predictor normalization and restore module modes."""
import numpy as np
import pandas as pd
import pytest
import torch

from kronos_ops.tokenizer_audit import audit_tokenizer
from model import KronosPredictor
from tests.test_core_numerics import tiny_pair


def inputs():
    close = np.linspace(99., 103., 12)
    window = np.column_stack([close, close + 1, close - 1, close + .2, np.zeros(12), np.zeros(12)])
    windows = np.stack([window, window + np.array([2, 2, 2, 2, 0, 0])])
    stamps = [pd.date_range("2024-01-01", periods=12, freq="h", tz="UTC") + pd.Timedelta(days=i) for i in range(2)]
    return windows, stamps


def test_audit_records_clipping_repair_sentinels_and_reproduces():
    model, tokenizer = tiny_pair(dropout=.4)
    tokenizer.encoder[0].eval()
    modes = [(module, module.training) for root in (model, tokenizer) for module in root.modules()]
    windows, stamps = inputs()
    original = windows.copy()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=8, clip=.5)
    result = audit_tokenizer(predictor, windows, stamps, provenance={"synthetic": True, "seed": 0},
                             absent_channels=("volume", "amount"), batch_size=1)
    repeated = audit_tokenizer(predictor, windows, stamps, provenance={"synthetic": True, "seed": 0},
                               absent_channels=("volume", "amount"), batch_size=1)
    assert result == repeated
    assert result["consumed_history"] == 8 and result["supplied_history"] == 12
    assert result["channels"]["close"]["clipped_fraction"] > 0
    assert result["channels"]["volume"]["observed"] is False
    assert result["ohlcv_invalid_fraction_after_repair"] == 0
    assert result["token_usage"]["s1"]["observed_tokens"] == 16
    assert sum(result["token_usage"]["s1"]["counts"].values()) == 16
    assert all(module.training == training for module, training in modes)
    np.testing.assert_array_equal(original, windows)


def test_audit_and_forecast_use_the_same_normalizer(monkeypatch):
    model, tokenizer = tiny_pair()
    windows, stamps = inputs()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=8)
    calls = []
    normalize = predictor._normalize_history
    def record(values):
        result = normalize(values)
        calls.append(result)
        return result
    monkeypatch.setattr(predictor, "_normalize_history", record)
    result = audit_tokenizer(predictor, windows[:1], stamps[:1], provenance={"synthetic": True})
    assert len(calls) == 1
    clipped = calls[0][-1]
    future = pd.date_range(stamps[0][-1] + pd.Timedelta(hours=1), periods=1, freq="h")
    predictor.forecast(pd.DataFrame(windows[0], columns=["open", "high", "low", "close", "volume", "amount"]),
                       stamps[0], future, 1, seed=9, verbose=False)
    assert len(calls) == 2
    assert all(np.array_equal(a, b) for a, b in zip(calls[0], calls[1]))
    frame = pd.DataFrame(windows[0], columns=["open", "high", "low", "close", "volume", "amount"])
    with predictor.prepare(frame, stamps[0], future, 1, use_cache=True) as prepared:
        assert len(calls) == 3
        assert all(np.array_equal(a, b) for a, b in zip(calls[0], calls[2]))
        prepared.forecast(seed=9)
        assert len(calls) == 3  # Prepared draws reuse the audited normalization snapshot.
    tokenizer.eval()
    with torch.no_grad():
        reconstructed = tokenizer.decode(tokenizer.encode(torch.from_numpy(clipped[None]), half=True), half=True).numpy()
    expected = np.abs(reconstructed[0, :, 3].astype(float) - clipped[:, 3]).mean()
    assert result["channels"]["close"]["normalized_mae"] == pytest.approx(expected)


def test_audit_restores_modes_on_tokenizer_failure(monkeypatch):
    model, tokenizer = tiny_pair()
    tokenizer.encoder[0].eval()
    predictor = KronosPredictor(model, tokenizer, device="cpu")
    modes = [(module, module.training) for root in (model, tokenizer) for module in root.modules()]
    def fail(*args, **kwargs):
        assert not model.training and not tokenizer.training
        raise RuntimeError("diagnostic failure")
    monkeypatch.setattr(tokenizer, "encode", fail)
    with pytest.raises(RuntimeError, match="diagnostic failure"):
        audit_tokenizer(predictor, *inputs(), provenance={"synthetic": True})
    assert all(module.training == training for module, training in modes)


def test_audit_checks_pair_and_provenance():
    model, tokenizer = tiny_pair()
    windows, stamps = inputs()
    predictor = KronosPredictor(model, tokenizer, device="cpu")
    tokenizer.s2_bits = 3
    with pytest.raises(ValueError, match="different token widths"):
        audit_tokenizer(predictor, windows, stamps, provenance={"synthetic": True})
    tokenizer.s2_bits = 2
    with pytest.raises(ValueError, match="synthetic"):
        audit_tokenizer(predictor, windows, stamps, provenance={})
    windows[0, 0, 4] = 1
    with pytest.raises(ValueError, match="zero sentinels"):
        audit_tokenizer(predictor, windows, stamps, provenance={"synthetic": True}, absent_channels=("volume",))
    with pytest.raises(ValueError, match="match its window"):
        audit_tokenizer(predictor, windows, [stamps[0][1:], stamps[1]], provenance={"synthetic": True})
