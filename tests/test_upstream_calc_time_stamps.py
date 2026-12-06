"""calc_time_stamps accepts a DatetimeIndex as well as a Series (upstream pull requests #412 and #431)."""
import pandas as pd
import pytest

from model.kronos import calc_time_stamps

COLUMNS = ["minute", "hour", "weekday", "day", "month"]


@pytest.mark.parametrize("tz", [None, "UTC", "America/New_York"])
def test_an_index_and_a_series_give_the_same_calendar_fields(tz):
    index = pd.date_range("2026-10-31 23:58", periods=5, freq="min", tz=tz)
    from_index, from_series = calc_time_stamps(index), calc_time_stamps(pd.Series(index))
    assert list(from_index.columns) == COLUMNS
    pd.testing.assert_frame_equal(from_index, from_series)
    assert from_index["minute"].tolist() == [58, 59, 0, 1, 2] and from_index["month"].tolist() == [10, 10, 11, 11, 11]


def test_series_labels_are_kept():
    series = pd.Series(pd.date_range("2026-01-05 09:30", periods=3, freq="h"), index=[7, 3, 5])
    assert list(calc_time_stamps(series).index) == [7, 3, 5]


def test_an_empty_index_gives_an_empty_frame():
    frame = calc_time_stamps(pd.DatetimeIndex([]))
    assert list(frame.columns) == COLUMNS and len(frame) == 0
