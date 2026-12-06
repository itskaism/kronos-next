"""A sampled price at or below zero is counted in the forecast's checks.

The candle repair keeps a bar whose four prices are ordered, whatever their sign, so a path that falls to
zero or below after a positive history passed without a word in the web UI's forecast record.  Seen in the
fork pull request fthbzkrt129/Kronos #8, where Kronos-small and Kronos-mini emitted closes at or below zero
for positive series.  Made-up paths.
"""
import numpy as np
import pytest

from kronos_ops.forecast_checks import forecast_checks, repair_report
from model.forecast import ForecastResult

BAR = np.array([10.0, 12.0, 9.0, 11.0, 5.0, 50.0])  # open, high, low, close, volume, amount


def forecast_with(close_at_one_bar: float) -> ForecastResult:
    raw = np.tile(BAR, (1, 2, 3, 1))
    raw[0, 1, 1, 3] = close_at_one_bar
    raw[0, 1, 1, 2] = min(raw[0, 1, 1, 2], close_at_one_bar)  # keep low <= close: only the sign is at issue
    stamps = [np.array(["2024-01-01", "2024-01-02", "2024-01-03"], dtype="datetime64[ns]")]
    return ForecastResult(raw, raw.copy(), stamps, {})


def test_positive_prices_report_none():
    checks = forecast_checks(forecast_with(10.5), context_closes=[[10.0, 10.5, 11.0]])
    assert checks["repair"]["invalid_bars"] == 0
    assert checks["repair"]["bars_with_a_price_at_or_below_zero"] == 0
    assert checks["repair"]["paths_with_a_price_at_or_below_zero"] == 0


@pytest.mark.parametrize("close", [0.0, -3.33])
def test_a_price_at_or_below_zero_after_a_positive_history_is_reported(close):
    checks = forecast_checks(forecast_with(close), context_closes=[[10.0, 10.5, 11.0]])
    assert checks["repair"]["bars_with_a_price_at_or_below_zero"] == 1
    assert checks["repair"]["paths_with_a_price_at_or_below_zero"] == 1
    assert checks["repair"]["invalid_bars"] == 0  # an ordered candle: the repair has nothing to change


def test_bars_and_paths_are_counted_separately_and_volume_is_not_a_price():
    raw = np.tile(BAR, (2, 3, 4, 1))
    raw[0, 0, 0, :4] = [-1.0, -0.5, -2.0, -1.5]   # two bars of one path
    raw[0, 0, 2, 2] = 0.0
    raw[1, 2, 3, 0] = 0.0                          # one bar of another path, in another series
    raw[1, 1, 1, 4] = 0.0                          # a volume of zero is not a price
    report = repair_report(raw)
    assert report["bars_with_a_price_at_or_below_zero"] == 3
    assert report["paths_with_a_price_at_or_below_zero"] == 2
    assert report["paths"] == 6 and report["bars"] == 24
