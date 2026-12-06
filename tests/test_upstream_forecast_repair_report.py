"""The share of sampled bars and paths that were not valid candles is reported (kronos_ops/forecast_checks.py).

Made-up paths.  The report must agree with what the forecast contract's repair actually changes.
"""
import numpy as np
import pytest

from kronos_ops.forecast_checks import REPAIR_REASONS, forecast_checks, repair_report
from model.forecast import ForecastResult
from model.kronos import enforce_ohlc_invariants

VALID = [10.0, 12.0, 9.0, 11.0, 5.0, 50.0]  # open, high, low, close, volume, amount


def paths(series=1, samples=4, horizon=3):
    return np.tile(np.array(VALID), (series, samples, horizon, 1))


def test_valid_candles_report_nothing_to_repair():
    report = repair_report(paths())
    assert report == {
        "paths": 4, "bars": 12, "invalid_bars": 0, "invalid_bar_share": 0.0, "paths_with_an_invalid_bar": 0,
        "path_share_with_an_invalid_bar": 0.0, "invalid_bars_by_reason": dict.fromkeys(REPAIR_REASONS, 0),
        "bars_with_a_price_at_or_below_zero": 0, "paths_with_a_price_at_or_below_zero": 0,
    }


@pytest.mark.parametrize("column,value,reason", [
    (1, 10.5, "high_below_open_or_close"),  # high under the close of 11
    (2, 10.5, "low_above_open_or_close"),   # low over the open of 10
    (4, -1.0, "negative_volume"),
    (5, -1.0, "negative_amount"),
])
def test_each_reason_is_counted_alone(column, value, reason):
    raw = paths()
    raw[0, 2, 1, column] = value
    report = repair_report(raw)
    assert report["invalid_bars"] == 1 and report["invalid_bar_share"] == 1 / 12
    assert report["paths_with_an_invalid_bar"] == 1 and report["path_share_with_an_invalid_bar"] == 0.25
    assert report["invalid_bars_by_reason"] == {**dict.fromkeys(REPAIR_REASONS, 0), reason: 1}


def test_a_bar_with_two_faults_is_one_invalid_bar_and_two_reasons():
    raw = paths()
    raw[0, 0, 0, 1], raw[0, 0, 0, 4] = 10.5, -3.0
    raw[0, 0, 2, 2] = 10.5
    report = repair_report(raw)
    assert report["invalid_bars"] == 2 and report["paths_with_an_invalid_bar"] == 1
    assert report["invalid_bars_by_reason"] == {
        "high_below_open_or_close": 1, "low_above_open_or_close": 1, "negative_volume": 1, "negative_amount": 0}


def test_the_report_counts_exactly_the_bars_the_repair_changes():
    rng = np.random.default_rng(3)
    raw = rng.normal(loc=[10, 10.4, 9.6, 10, 1, 1], scale=0.5, size=(2, 6, 9, 6))
    changed = (enforce_ohlc_invariants(raw) != raw).any(axis=-1)
    report = repair_report(raw)
    assert 0 < changed.sum() < changed.size  # the made-up paths hold both kinds
    assert report["invalid_bars"] == int(changed.sum())
    assert report["paths_with_an_invalid_bar"] == int(changed.any(axis=-1).sum())
    assert report["paths"] == 12 and report["bars"] == 108


def test_the_report_of_a_forecast_result_is_json_ready():
    raw = paths(samples=2)
    raw[0, 1, 0, 2] = 10.5
    result = ForecastResult(raw, enforce_ohlc_invariants(raw), [np.array(["2024-01-01", "2024-01-02", "2024-01-03"],
                                                                         dtype="datetime64[ns]")], {})
    checks = forecast_checks(result)
    assert checks["repair"]["invalid_bars"] == 1 and checks["repair"]["path_share_with_an_invalid_bar"] == 0.5
    assert all(type(value) in (int, float, dict) for value in checks["repair"].values())


@pytest.mark.parametrize("bad", [np.zeros((4, 3, 6)), np.zeros((1, 4, 3, 5)), np.full((1, 1, 1, 6), np.nan)])
def test_paths_of_another_shape_or_not_finite_are_refused(bad):
    with pytest.raises(ValueError):
        repair_report(bad)
