"""Future timestamps of the web UI's latest-data forecast follow the series' own trading week.

The stamps are model input.  At a fixed cadence a series that never trades at weekends was given
Saturday bars (upstream issue #80; upstream pull request #342 infers sessions from the bars).  All
series are made up.
"""
import pandas as pd
import pytest

from webui.windowing import closed_week_places, future_timestamps, select_prediction_window


def plain(last, periods, freq):
    return list(pd.date_range(start=pd.Timestamp(last) + pd.Timedelta(freq), periods=periods, freq=freq))


def hourly_weekdays(start="2021-03-01 00:00", end="2021-03-12 21:00", tz=None):
    """Hourly bars from Monday 00:00 to Friday 21:00, no weekend bars."""
    index = pd.date_range(start, end, freq="h", tz=tz)
    keep = (index.weekday < 4) | ((index.weekday == 4) & (index.hour <= 21))
    return pd.Series(index[keep])


# ---- controls: nothing changes where the series shows no closure

def test_a_series_trading_around_the_clock_gets_the_plain_cadence():
    series = pd.Series(pd.date_range("2021-03-01", periods=24 * 21, freq="h"))
    assert list(future_timestamps(series, 50, "H1")) == plain(series.iloc[-1], 50, "1h")
    assert not closed_week_places(series, 60).any()


def test_rows_that_do_not_span_a_closure_get_the_plain_cadence():
    friday_afternoon = pd.Series(pd.date_range("2021-03-12 12:00", periods=10, freq="h"))  # ends Friday 21:00
    assert list(future_timestamps(friday_afternoon, 6, "H1")) == plain("2021-03-12 21:00", 6, "1h")


@pytest.mark.parametrize("timeframe,freq", [("W1", "7D"), (None, "3D")])
def test_cadences_above_a_day_are_not_filtered(timeframe, freq):
    series = pd.Series(pd.date_range("2021-01-04", periods=12, freq=freq))
    assert list(future_timestamps(series, 4, timeframe)) == plain(series.iloc[-1], 4, freq)


def test_monthly_cadence_is_unchanged():
    series = pd.Series(pd.date_range("2020-01-01", periods=14, freq="MS"))
    assert list(future_timestamps(series, 3, "MN1")) == list(pd.date_range("2021-03-01", periods=3, freq="MS"))


# ---- the fix

def test_a_series_without_weekend_bars_continues_on_monday():
    series = hourly_weekdays()
    assert series.iloc[-1] == pd.Timestamp("2021-03-12 21:00")  # a Friday
    future = future_timestamps(series, 6, "H1")
    assert list(future) == list(pd.date_range("2021-03-15 00:00", periods=6, freq="h"))


def test_a_daily_break_is_skipped():
    index = pd.date_range("2021-03-01 00:00", "2021-03-11 20:00", freq="h")
    series = pd.Series(index[(index.weekday < 5) & (index.hour != 21)])  # no bar at 21:00, none at weekends
    assert series.iloc[-1] == pd.Timestamp("2021-03-11 20:00")  # a Thursday
    future = future_timestamps(series, 4, "H1")
    assert list(future) == [pd.Timestamp(t) for t in ("2021-03-11 22:00", "2021-03-11 23:00", "2021-03-12 00:00", "2021-03-12 01:00")]


def test_business_day_bars_continue_on_business_days():
    series = pd.Series(pd.bdate_range("2021-01-04", periods=60))
    future = future_timestamps(series, 7, "D1")
    assert list(future) == list(pd.bdate_range(series.iloc[-1] + pd.Timedelta(days=1), periods=7))


def test_a_holiday_does_not_close_its_weekday():
    days = pd.bdate_range("2021-01-04", periods=20)
    series = pd.Series(days[days != pd.Timestamp("2021-01-18")])  # one Monday missing
    future = future_timestamps(series, 3, "D1")
    assert list(future) == [pd.Timestamp("2021-02-01"), pd.Timestamp("2021-02-02"), pd.Timestamp("2021-02-03")]


def test_a_weekend_seen_once_is_enough_and_unseen_days_stay_open():
    index = pd.date_range("2021-03-11 00:00", "2021-03-15 05:00", freq="h")  # Thursday to Monday morning
    series = pd.Series(index[(index.weekday < 4) | ((index.weekday == 4) & (index.hour <= 21))])
    closed = closed_week_places(series, 60)
    assert closed[5 * 24:7 * 24].all() and closed[4 * 24 + 22:5 * 24].all()   # Friday 22:00 to Sunday
    assert not closed[1 * 24:3 * 24].any()                                    # Tuesday, Wednesday: never passed
    assert list(future_timestamps(series, 3, "H1")) == plain("2021-03-15 05:00", 3, "1h")


def test_time_zone_aware_series_use_their_own_clock():
    series = hourly_weekdays(tz="America/New_York")
    future = future_timestamps(series, 3, "H1")
    assert list(future) == list(pd.date_range("2021-03-15 00:00", periods=3, freq="h", tz="America/New_York"))


def test_long_horizons_never_name_a_closed_place():
    series = hourly_weekdays(end="2021-03-26 21:00")
    future = future_timestamps(series, 500, "H1")
    assert len(future) == 500 and future.is_monotonic_increasing and future.is_unique
    assert future.iloc[0] > series.iloc[-1]
    assert (future.dt.weekday < 5).all() and not ((future.dt.weekday == 4) & (future.dt.hour > 21)).any()


def test_latest_data_window_uses_the_observed_week():
    stamps = hourly_weekdays()
    frame = pd.DataFrame({"timestamps": stamps, "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5})
    frame.attrs["timeframe"] = "H1"
    window = select_prediction_window(frame, lookback=48, pred_len=5)
    assert list(window.y_timestamp) == list(pd.date_range("2021-03-15 00:00", periods=5, freq="h"))
    assert window.actual_df is None
