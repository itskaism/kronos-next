import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_csv_normalization_uses_only_lookback_rows():
    from finetune_csv.preprocessing import normalize_window_with_past_stats

    lookback = 3
    base = np.array(
        [
            [10.0, 11.0],
            [12.0, 13.0],
            [14.0, 15.0],
            [100.0, 200.0],
            [300.0, 400.0],
        ],
        dtype=np.float32,
    )
    changed_future = base.copy()
    changed_future[lookback:] = np.array([[10000.0, 20000.0], [30000.0, 40000.0]], dtype=np.float32)

    normalized_base = normalize_window_with_past_stats(base, lookback_window=lookback, clip=999.0)
    normalized_changed = normalize_window_with_past_stats(changed_future, lookback_window=lookback, clip=999.0)

    np.testing.assert_allclose(normalized_base[:lookback], normalized_changed[:lookback])


def test_safe_file_resolver_rejects_traversal_and_allows_data_dir(tmp_path):
    from webui.safe_files import resolve_data_file_id

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    allowed = data_dir / "prices.csv"
    allowed.write_text("timestamps,open,high,low,close\n2024-01-01,1,2,0.5,1.5\n")

    assert resolve_data_file_id("prices.csv", data_dir=data_dir) == allowed.resolve()

    with pytest.raises(ValueError):
        resolve_data_file_id("../secrets.csv", data_dir=data_dir)

    outside = tmp_path / "outside.csv"
    outside.write_text("timestamps,open,high,low,close\n2024-01-01,1,2,0.5,1.5\n")
    with pytest.raises(ValueError):
        resolve_data_file_id(str(outside), data_dir=data_dir)


def test_latest_prediction_window_uses_tail_and_future_timestamps():
    from webui.windowing import select_prediction_window

    df = pd.DataFrame(
        {
            "timestamps": pd.date_range("2024-01-01", periods=10, freq="h"),
            "open": range(10),
            "high": range(1, 11),
            "low": range(10),
            "close": range(10),
        }
    )

    window = select_prediction_window(df, lookback=4, pred_len=3, start_date=None)

    assert window.historical_start_idx == 6
    assert list(window.x_df.index) == [6, 7, 8, 9]
    assert len(window.actual_data) == 0
    assert list(window.y_timestamp) == list(pd.date_range("2024-01-01 10:00:00", periods=3, freq="h"))


def _canonical_prediction_receipt(marker=0, *, provenance=None):
    from kronos_ops.forecast_receipt import build_forecast_receipt
    from model.forecast import ForecastResult

    paths = np.ones((1, 1, 1, 6))
    result = ForecastResult(
        paths, paths.copy(), (pd.date_range("2025-01-01", periods=1),),
        {"fixture": "synthetic"},
    )
    return build_forecast_receipt(
        result, provenance={"marker": marker} if provenance is None else provenance,
        created_at="2025-01-01T00:00:00+00:00",
    )


def test_prediction_receipt_rejects_empty_forecasts_before_saving(tmp_path):
    from kronos_ops.forecast_receipt import build_forecast_receipt
    from model.forecast import ForecastResult
    from webui.persistence import save_prediction_results

    directory = tmp_path / "receipts"
    with pytest.raises(ValueError):
        result = ForecastResult(
            np.empty((1, 1, 0, 6)), np.empty((1, 1, 0, 6)),
            (pd.DatetimeIndex([]),), {},
        )
        save_prediction_results(
            build_forecast_receipt(result, provenance={}), results_dir=directory,
        )
    assert not directory.exists()


def test_kronos_predictor_rejects_dataframe_that_is_longer_than_context_timestamps():
    from model import KronosPredictor
    from tests.test_core_numerics import tiny_pair

    model, tokenizer = tiny_pair()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    df_with_extra_rows = pd.DataFrame(
        {
            "open": [1.0, 2.0, 3.0, 999.0],
            "high": [1.5, 2.5, 3.5, 1000.0],
            "low": [0.5, 1.5, 2.5, 998.0],
            "close": [1.2, 2.2, 3.2, 999.5],
        }
    )
    x_timestamp = pd.Series(pd.date_range("2024-01-01", periods=3, freq="D"))
    y_timestamp = pd.Series(pd.date_range("2024-01-04", periods=1, freq="D"))

    with pytest.raises(ValueError, match="same number of rows as x_timestamp"):
        predictor.predict(
            df=df_with_extra_rows,
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=1,
            verbose=False,
        )


def test_kronos_predictor_rejects_future_timestamps_that_do_not_match_pred_len():
    from model import KronosPredictor
    from tests.test_core_numerics import tiny_pair

    model, tokenizer = tiny_pair()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    context_df = pd.DataFrame(
        {
            "open": [1.0, 2.0, 3.0],
            "high": [1.5, 2.5, 3.5],
            "low": [0.5, 1.5, 2.5],
            "close": [1.2, 2.2, 3.2],
        }
    )
    x_timestamp = pd.Series(pd.date_range("2024-01-01", periods=3, freq="D"))
    y_timestamp = pd.Series(pd.date_range("2024-01-04", periods=2, freq="D"))

    with pytest.raises(ValueError, match="y_timestamp length should equal pred_len=1"):
        predictor.predict(
            df=context_df,
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=1,
            verbose=False,
        )


def test_qlib_signals_are_raw_returns_not_normalized_differences():
    from finetune.qlib_signal import compute_raw_return_signals

    preds = np.zeros((2, 1, 3, 6), dtype=np.float32)
    x = np.zeros((2, 4, 6), dtype=np.float32)

    # Close values are normalized. Raw values use per-sample mean/std below.
    x[:, -1, 3] = [1.0, -1.0]
    preds[0, 0, :, 3] = [1.5, 2.0, 3.0]
    preds[1, 0, :, 3] = [-0.5, 0.0, 0.5]

    x_mean = np.zeros((2, 6), dtype=np.float32)
    x_std = np.ones((2, 6), dtype=np.float32)
    x_mean[:, 3] = [100.0, 20.0]
    x_std[:, 3] = [10.0, 5.0]

    signals = compute_raw_return_signals(preds, x, x_mean, x_std, close_index=3)

    expected_last_0 = (3.0 * 10.0 + 100.0) / (1.0 * 10.0 + 100.0) - 1.0
    expected_mean_1 = (np.mean([-0.5, 0.0, 0.5]) * 5.0 + 20.0) / (-1.0 * 5.0 + 20.0) - 1.0
    np.testing.assert_allclose(signals["last"][0], expected_last_0, rtol=1e-5)
    np.testing.assert_allclose(signals["mean"][1], expected_mean_1, rtol=1e-5)
    assert not np.isclose(signals["last"][0], preds[0, 0, -1, 3] - x[0, -1, 3])


def test_qlib_raw_return_signal_uses_unclipped_last_close_when_provided():
    from finetune.qlib_signal import compute_raw_return_signals

    preds = np.zeros((1, 1, 1, 6), dtype=np.float32)
    x = np.zeros((1, 4, 6), dtype=np.float32)
    x[:, -1, 3] = 5.0  # clipped normalized value, not the true normalized close
    x_mean = np.zeros((1, 6), dtype=np.float32)
    x_std = np.ones((1, 6), dtype=np.float32)
    raw_last_close = np.array([10.0], dtype=np.float32)

    signals = compute_raw_return_signals(
        preds=preds,
        x=x,
        x_mean=x_mean,
        x_std=x_std,
        close_index=3,
        last_close=raw_last_close,
    )

    np.testing.assert_allclose(signals["last"], np.array([-1.0], dtype=np.float32))


def test_qlib_return_extrema_are_computed_before_path_aggregation():
    from finetune.qlib_signal import compute_raw_return_signals

    preds = np.zeros((1, 2, 2, 6), dtype=np.float32)
    preds[0, :, :, 3] = [[-10.0, 10.0], [10.0, -10.0]]
    means = np.zeros((1, 6), dtype=np.float32)
    means[0, 3] = 100.0
    signals = compute_raw_return_signals(
        preds, np.zeros((1, 3, 6), dtype=np.float32),
        means, np.ones((1, 6), dtype=np.float32),
        last_close=np.array([100.0], dtype=np.float32),
    )
    np.testing.assert_allclose(signals["max"], [0.1], atol=2e-6)
    np.testing.assert_allclose(signals["min"], [-0.1], atol=2e-6)
    np.testing.assert_allclose(signals["mean"], [0.0], atol=2e-6)
    np.testing.assert_allclose(signals["last"], [0.0], atol=2e-6)


def test_tokenizer_half_decode_respects_unequal_s1_s2_bit_widths():
    import torch
    from model.kronos import KronosTokenizer

    tokenizer = KronosTokenizer(
        d_in=2,
        d_model=4,
        n_heads=1,
        ff_dim=4,
        n_enc_layers=1,
        n_dec_layers=1,
        ffn_dropout_p=0.0,
        attn_dropout_p=0.0,
        resid_dropout_p=0.0,
        s1_bits=2,
        s2_bits=3,
        beta=0.25,
        gamma0=1.0,
        gamma=1.0,
        zeta=1.0,
        group_size=5,
    )

    bits = tokenizer.indices_to_bits([
        torch.tensor([[3]]),
        torch.tensor([[7]]),
    ], half=True)

    assert bits.shape[-1] == 5
    np.testing.assert_allclose(bits.detach().numpy(), np.full((1, 1, 5), 1 / np.sqrt(5), dtype=np.float32))


def test_ohlc_postprocessing_enforces_candle_invariants():
    from model.kronos import enforce_ohlc_invariants

    preds = np.array(
        [
            [10.0, 9.0, 11.0, 12.0, -5.0, -1.0],
            [20.0, 19.0, 21.0, 18.0, 3.0, 4.0],
        ],
        dtype=np.float32,
    )

    fixed = enforce_ohlc_invariants(preds.copy())

    assert fixed[0, 1] >= max(fixed[0, 0], fixed[0, 3])
    assert fixed[0, 2] <= min(fixed[0, 0], fixed[0, 3])
    assert fixed[1, 1] >= max(fixed[1, 0], fixed[1, 3])
    assert fixed[1, 2] <= min(fixed[1, 0], fixed[1, 3])
    assert fixed[:, 4].min() >= 0.0
    assert fixed[:, 5].min() >= 0.0


def test_padding_mask_uses_true_as_padding_not_attention_allowed(monkeypatch):
    import torch
    from model import module as module_impl

    captured = {}

    def fake_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False):
        captured["attn_mask"] = attn_mask.detach().cpu().clone()
        captured["is_causal"] = is_causal
        return torch.zeros_like(q)

    monkeypatch.setattr(module_impl.F, "scaled_dot_product_attention", fake_attention)
    attn = module_impl.MultiHeadAttentionWithRoPE(d_model=4, n_heads=1)
    x = torch.randn(1, 3, 4)
    key_padding_mask = torch.tensor([[False, True, False]])

    attn(x, key_padding_mask=key_padding_mask)

    expected = torch.tensor([[[[True, False, False], [True, False, False], [True, False, True]]]])
    assert captured["is_causal"] is False
    assert torch.equal(captured["attn_mask"], expected)


def test_cross_attention_uses_aligned_causal_mask_in_train_and_eval(monkeypatch):
    import torch
    from model import module as module_impl

    calls = []

    def fake_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False):
        # No mask means every query sees every key.
        queries, keys = q.shape[-2], k.shape[-2]
        visible = (torch.ones(queries, keys, dtype=torch.bool) if attn_mask is None
                   else attn_mask.detach().cpu().reshape(-1, queries, keys)[0].clone())
        calls.append({"visible": visible, "is_causal": is_causal})
        return torch.zeros_like(q)

    monkeypatch.setattr(module_impl.F, "scaled_dot_product_attention", fake_attention)
    attn = module_impl.MultiHeadCrossAttentionWithRoPE(d_model=4, n_heads=1)
    key = torch.randn(1, 3, 4)

    for set_mode in (attn.train, attn.eval):
        set_mode()
        attn(torch.randn(1, 1, 4), key, key)  # one query: the last position
        attn(torch.randn(1, 2, 4), key, key)  # two queries: the last two positions

    one_query = torch.tensor([[True, True, True]])
    two_queries = torch.tensor([[True, True, False], [True, True, True]])
    assert all(call["is_causal"] is False for call in calls)
    for call, expected in zip(calls, (one_query, two_queries, one_query, two_queries), strict=True):
        assert torch.equal(call["visible"], expected)


def test_cors_is_optional_until_origins_are_configured(monkeypatch):
    from webui.cors_config import configure_cors

    assert configure_cors(app=object(), origins=[]) is False

    real_import = __import__

    def fake_import(name, *args, **kwargs):
        if name == "flask_cors":
            raise ImportError("missing flask_cors")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fake_import)
    with pytest.raises(RuntimeError, match="KRONOS_CORS_ORIGINS requires flask-cors"):
        configure_cors(app=object(), origins=["http://localhost:3000"])


def test_prediction_receipt_capacity_preserves_immutable_results(tmp_path):
    from webui.persistence import save_prediction_results

    first, second, third = [_canonical_prediction_receipt(i) for i in range(3)]
    ids = [
        save_prediction_results(receipt, results_dir=tmp_path, max_files=2)
        for receipt in (first, second)
    ]
    original = {name: (tmp_path / f"{name}.json").read_bytes() for name in ids}
    assert save_prediction_results(first, results_dir=tmp_path, max_files=2) == ids[0]
    with pytest.raises(OSError):
        save_prediction_results(third, results_dir=tmp_path, max_files=2)
    assert {path.stem: path.read_bytes() for path in tmp_path.glob("*.json")} == original
    assert json.loads(original[ids[0]]) == first
    assert json.loads(original[ids[1]]) == second



@pytest.mark.parametrize(
    "value",
    [(1, 2), float("nan"), {1: "value"}],
)
def test_prediction_receipt_rejects_non_round_tripping_json_before_directory_creation(
    tmp_path: Path, value: object
) -> None:
    from webui.persistence import save_prediction_results

    results_dir = tmp_path / "absent-results"

    with pytest.raises(ValueError):
        save_prediction_results(
            _canonical_prediction_receipt(provenance={"hostile_probe": value}),
            results_dir=results_dir,
        )
    assert not results_dir.exists()
