import numpy as np
import pandas as pd
import pytest

from kronos_ops.incremental_ic import incremental_information_coefficient


def series(values):
    return pd.Series(values, index=pd.date_range("2025-01-01", periods=len(values), freq="h", tz="UTC"))


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_pure_reversal_has_no_incremental_information(method):
    reversal = series([-3., -1., 2., 4., 6.])
    result = incremental_information_coefficient(2 * reversal + 5, reversal, reversal, method=method)
    assert result["raw_ic"] == pytest.approx(1)
    assert result["surrogate_ic"] == pytest.approx(1)
    assert result["incremental_ic"] is None
    assert result["residual_variance_fraction"] == 0


def test_orthogonal_signal_survives_reversal_projection_with_known_answer():
    reversal = series([-1., -1., 1., 1.])
    signal = series([-1., 1., -1., 1.])
    result = incremental_information_coefficient(3 * reversal + signal, signal, reversal, method="pearson")
    assert result["raw_ic"] == pytest.approx(1 / np.sqrt(10))
    assert result["surrogate_ic"] == pytest.approx(0)
    assert result["incremental_ic"] == pytest.approx(1)
    assert result["residual_variance_fraction"] == pytest.approx(.1)


def test_rank_ic_handles_ties_and_monotonic_transformations():
    forecast = series([1., 1., 2., 3., 5., 8.])
    actual = series([2., 1., 3., 6., 4., 5.])
    surrogate = series([3., 2., 3., 2., 1., 1.])
    result = incremental_information_coefficient(forecast, actual, surrogate)
    assert result["raw_ic"] == pytest.approx(forecast.rank().corr(actual.rank()))
    assert result == incremental_information_coefficient(np.exp(forecast), np.exp(actual), np.exp(surrogate))


def test_constant_surrogate_does_not_remove_signal_and_constant_outcomes_are_undefined():
    forecast = series([1., 3., 2., 5.])
    constant = series([4.] * 4)
    result = incremental_information_coefficient(forecast, forecast, constant)
    assert result["surrogate_ic"] is None
    assert result["raw_ic"] == result["incremental_ic"] == pytest.approx(1)
    result = incremental_information_coefficient(forecast, constant, forecast)
    assert all(result[key] is None for key in ("raw_ic", "surrogate_ic", "incremental_ic"))


@pytest.mark.parametrize("bad", ["reordered", "missing", "duplicate", "nan", "infinite"])
def test_alignment_and_missing_observations_fail_closed(bad):
    forecast = series([1., 2., 3., 4.])
    actual = forecast.copy()
    if bad == "reordered":
        actual = actual.iloc[::-1]
    elif bad == "missing":
        actual = actual.iloc[:-1]
    elif bad == "duplicate":
        forecast.index = [0, 0, 1, 2]
        actual.index = forecast.index
    else:
        actual.iloc[0] = np.nan if bad == "nan" else np.inf
    with pytest.raises(ValueError):
        incremental_information_coefficient(forecast, actual, forecast)


def test_finite_extreme_inputs_do_not_overflow():
    values = series([-1e308, -5e307, 5e307, 1e308])
    result = incremental_information_coefficient(values, values, values, method="pearson")
    assert result["raw_ic"] == pytest.approx(1)
    assert result["incremental_ic"] is None
