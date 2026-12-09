import numpy as np
import pytest

from kronos_ops.event_uncertainty import event_probability_diagnostics


def test_balanced_sample_has_known_standard_error_and_wilson_bounds():
    result = event_probability_diagnostics([False, True] * 50)
    assert result["paths"] == 100
    assert result["probability"] == .5
    assert result["mcse"] == .05
    assert result["wilson_interval"] == pytest.approx([.4038315303659956, .5961684696340044])


def test_matrix_reports_one_interval_per_event_without_counting_events_as_paths():
    events = np.column_stack([np.zeros(100, bool), np.ones(100, bool), [False, True] * 50])
    matrix = event_probability_diagnostics(events, confidence=.9)
    assert matrix["paths"] == 100
    for index in range(3):
        scalar = event_probability_diagnostics(events[:, index], confidence=.9)
        for field in ("probability", "mcse", "wilson_interval"):
            assert matrix[field][index] == scalar[field]


@pytest.mark.parametrize("value", [False, True])
def test_one_path_and_extreme_probabilities_keep_nonzero_intervals(value):
    result = event_probability_diagnostics([value])
    assert result["probability"] == float(value) and result["mcse"] == 0
    lower, upper = result["wilson_interval"]
    assert 0 <= lower < upper <= 1
    assert upper - lower > .75
    assert (upper == 1) if value else (lower == 0)


@pytest.mark.parametrize("events", [[], [0, 1], [.1, .2], True, np.zeros((0, 2), bool),
                                  np.zeros((2, 0), bool), np.zeros((2, 2, 2), bool)])
def test_nonboolean_or_wrong_shapes_reject(events):
    with pytest.raises(ValueError, match="boolean array"):
        event_probability_diagnostics(events)


@pytest.mark.parametrize("confidence", [0, 1, -1, float("nan"), float("inf"), True, "0.95"])
def test_invalid_confidence_rejects(confidence):
    with pytest.raises(ValueError, match="confidence"):
        event_probability_diagnostics([True, False], confidence=confidence)
