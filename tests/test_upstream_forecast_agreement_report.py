"""The agreement report and its flag (kronos_ops/forecast_checks.py), on made-up paths.

Each trigger is built alone and none together, with the exact fields asserted, so that dropping or
loosening one trigger fails a case.
"""
import numpy as np
import pytest

from kronos_ops.forecast_checks import (
    AGREEMENT_RULE_VERSION, MEDIAN_MOVE_LIMIT_SD, MIN_PATHS_FOR_AGREEMENT, agreement_report, forecast_checks,
)
from model.forecast import ForecastResult

CONTEXT = np.array([98.0, 99.0, 101.0, 102.0, 100.0])  # last close 100, standard deviation sqrt(2)
LAST, SPREAD = 100.0, float(np.sqrt(2.0))
HORIZON = 3


def paths(first_opens, first_closes, finals):
    """[N,H,6] paths: bar 0 from the given open and close, the last bar closing at ``finals``."""
    count = len(finals)
    raw = np.zeros((count, HORIZON, 6))
    raw[:, :, 0] = raw[:, :, 3] = LAST
    raw[:, 0, 0], raw[:, 0, 3] = first_opens, first_closes
    raw[:, -1, 3] = finals
    raw[:, :, 1] = raw[:, :, (0, 3)].max(axis=-1) + 1
    raw[:, :, 2] = raw[:, :, (0, 3)].min(axis=-1) - 1
    return raw


STRADDLING_FIRST = ([99.5] * 6, [100.5] * 6)  # every first bar spans the last close
QUIET = [99.0, 101.0, 99.5, 100.5, 99.8, 100.2]  # three up, three down, median 100


def test_quiet_disagreeing_paths_raise_no_flag():
    report = agreement_report(paths(*STRADDLING_FIRST, QUIET), CONTEXT)
    assert report == {
        "rule_version": AGREEMENT_RULE_VERSION, "paths": 6, "min_paths_for_agreement": MIN_PATHS_FOR_AGREEMENT,
        "share_of_paths_above_last_close_at_horizon": 0.5, "share_of_paths_below_last_close_at_horizon": 0.5,
        "paths_same_side_at_horizon": False, "first_bar_band_excludes_last_close": False,
        "median_move_in_window_sd": 0.0, "median_move_limit_sd": MEDIAN_MOVE_LIMIT_SD,
        "degenerate": False, "triggers": [],
    }


@pytest.mark.parametrize("finals,side", [([100.5, 101.0, 100.2, 100.8, 100.1, 100.4], "above"),
                                         ([99.5, 99.0, 99.8, 99.2, 99.9, 99.6], "below")])
def test_unanimous_paths_alone_raise_the_flag(finals, side):
    report = agreement_report(paths(*STRADDLING_FIRST, finals), CONTEXT)
    assert report["triggers"] == ["paths_same_side_at_horizon"] and report["degenerate"] is True
    assert report[f"share_of_paths_{side}_last_close_at_horizon"] == 1.0
    assert report["first_bar_band_excludes_last_close"] is False
    assert abs(report["median_move_in_window_sd"]) < MEDIAN_MOVE_LIMIT_SD


def test_one_dissenting_path_is_not_unanimous():
    finals = [100.5, 101.0, 100.2, 100.8, 100.1, 99.9]
    report = agreement_report(paths(*STRADDLING_FIRST, finals), CONTEXT)
    assert report["paths_same_side_at_horizon"] is False and report["triggers"] == []


@pytest.mark.parametrize("opens,closes", [([100.5] * 6, [101.5] * 6), ([99.5] * 6, [98.5] * 6)])
def test_first_bars_that_all_miss_the_last_close_alone_raise_the_flag(opens, closes):
    report = agreement_report(paths(opens, closes, QUIET), CONTEXT)
    assert report["triggers"] == ["first_bar_band_excludes_last_close"] and report["degenerate"] is True
    assert report["paths_same_side_at_horizon"] is False


def test_one_first_bar_reaching_the_last_close_is_enough():
    opens, closes = [100.5] * 5 + [99.5], [101.5] * 6  # the sixth bar spans 99.5 to 101.5
    report = agreement_report(paths(opens, closes, QUIET), CONTEXT)
    assert report["first_bar_band_excludes_last_close"] is False and report["triggers"] == []


def test_a_median_far_from_the_last_close_alone_raises_the_flag():
    far = LAST + (MEDIAN_MOVE_LIMIT_SD + 1) * SPREAD
    finals = [far, far, far, far, 99.0, 99.5]  # two dissent, the median is far
    report = agreement_report(paths(*STRADDLING_FIRST, finals), CONTEXT)
    assert report["triggers"] == ["median_move_beyond_limit"] and report["degenerate"] is True
    assert report["median_move_in_window_sd"] == pytest.approx(MEDIAN_MOVE_LIMIT_SD + 1)
    assert report["paths_same_side_at_horizon"] is False


@pytest.mark.parametrize("multiple,fires", [(MEDIAN_MOVE_LIMIT_SD - 0.01, False), (MEDIAN_MOVE_LIMIT_SD + 0.01, True)])
def test_the_median_limit_is_where_the_module_says(multiple, fires):
    edge = LAST - multiple * SPREAD
    finals = [edge, edge, edge, edge, 100.5, 100.7]  # two dissent, so only the median can fire
    report = agreement_report(paths(*STRADDLING_FIRST, finals), CONTEXT)
    assert report["median_move_in_window_sd"] == pytest.approx(-multiple)
    assert report["triggers"] == (["median_move_beyond_limit"] if fires else [])


def test_all_three_triggers_are_listed_in_order():
    far = LAST + 10 * SPREAD
    report = agreement_report(paths([101.0] * 6, [102.0] * 6, [far] * 6), CONTEXT)
    assert report["triggers"] == ["paths_same_side_at_horizon", "first_bar_band_excludes_last_close",
                                  "median_move_beyond_limit"]


@pytest.mark.parametrize("count", [1, 2, MIN_PATHS_FOR_AGREEMENT - 1])
def test_with_fewer_than_five_paths_agreement_is_not_judged(count):
    report = agreement_report(paths([101.0] * count, [102.0] * count, [100.5] * count), CONTEXT)
    assert report["paths"] == count
    assert report["paths_same_side_at_horizon"] is None and report["first_bar_band_excludes_last_close"] is None
    assert report["share_of_paths_above_last_close_at_horizon"] == 1.0  # the fact is still reported
    assert report["degenerate"] is False and report["triggers"] == []


def test_exactly_five_unanimous_paths_are_judged():
    report = agreement_report(paths([99.5] * 5, [100.5] * 5, [100.5] * 5), CONTEXT)
    assert report["paths_same_side_at_horizon"] is True and report["triggers"] == ["paths_same_side_at_horizon"]


def test_a_flat_context_has_no_standard_deviation_to_measure_with():
    report = agreement_report(paths(*STRADDLING_FIRST, QUIET), np.full(5, LAST))
    assert report["median_move_in_window_sd"] is None and report["triggers"] == []


@pytest.mark.parametrize("bad", [[], [[1.0, 2.0]], [1.0, float("nan")]])
def test_a_context_that_is_not_a_finite_series_is_refused(bad):
    with pytest.raises(ValueError, match="context_close"):
        agreement_report(paths(*STRADDLING_FIRST, QUIET), bad)


def test_forecast_checks_reports_every_series_and_needs_one_context_each():
    raw = np.stack([paths(*STRADDLING_FIRST, QUIET), paths([101.0] * 6, [102.0] * 6, [103.0] * 6)])
    stamps = [np.array(["2024-01-01", "2024-01-02", "2024-01-03"], dtype="datetime64[ns]")] * 2
    result = ForecastResult(raw, raw.copy(), stamps, {})
    checks = forecast_checks(result, context_closes=[CONTEXT, CONTEXT])
    assert [entry["degenerate"] for entry in checks["agreement"]] == [False, True]
    assert checks["repair"]["invalid_bars"] == 0
    assert "agreement" not in forecast_checks(result)
    with pytest.raises(ValueError, match="one series of closes per forecast series"):
        forecast_checks(result, context_closes=[CONTEXT])
