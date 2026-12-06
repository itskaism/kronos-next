"""Scoped intervals are fit on mature labels and scored as empirical distributions."""
import copy

import numpy as np
import pandas as pd
import pytest

from kronos_ops.config_hash import hash_mapping
from kronos_ops.evaluation import compute_ensemble_metrics
from kronos_ops.scoped_calibration import (
    apply_scoped_calibration, fit_scoped_calibration, score_scoped_calibration,
)


IDENTITY = {name: letter * 64 for name, letter in zip(
    ("model_hash", "tokenizer_hash", "preprocessing_hash", "data_contract_hash"), "abcd")}


def frames(start="2024-01-01", scales=False):
    origins = pd.date_range(start, periods=4, freq="D", tz="UTC")
    records = []
    for horizon in (1, 3):
        for index, origin in enumerate(origins):
            records.append({"instrument_id": "XAUUSD", "timeframe": "H1", "horizon": horizon,
                            "origin_timestamp": origin, "timestamps": origin + pd.Timedelta(hours=horizon),
                            "close": 100.0, "scale": 2.0 + index,
                            "scale_available_at": origin})
    predicted = pd.DataFrame(records)
    actual = predicted.copy()
    residuals = np.array([-2., -1., 1., 2., -8., -4., 4., 8.])
    actual["close"] += residuals * (predicted["scale"] if scales else 1.)
    actual["available_at"] = actual["timestamps"] + pd.Timedelta(minutes=1)
    return predicted, actual


def fit(predicted=None, actual=None, scaled=False, **kwargs):
    default_predicted, default_actual = frames(scales=scaled)
    predicted = default_predicted if predicted is None else predicted
    actual = default_actual if actual is None else actual
    identity = {**IDENTITY, **({"scale_hash": "e" * 64} if scaled else {})}
    return fit_scoped_calibration(
        predicted, actual, calibration_origins=sorted(set(predicted["origin_timestamp"])),
        calibration_end="2024-02-01T00:00:00+00:00", provenance=identity,
        scale_col="scale" if scaled else None, min_samples=2, **kwargs)


@pytest.mark.parametrize("scaled", [False, True])
def test_horizons_remain_separate_and_crps_matches_explicit_samples(scaled):
    calibration = fit(scaled=scaled)
    predicted, actual = frames("2024-03-01", scales=scaled)
    identity = {**IDENTITY, **({"scale_hash": "e" * 64} if scaled else {})}
    intervals = apply_scoped_calibration(predicted, calibration, provenance=identity, interval_level=.8)
    assert np.all((intervals.upper - intervals.lower).iloc[4:].to_numpy()
                  > (intervals.upper - intervals.lower).iloc[:4].to_numpy())
    result = score_scoped_calibration(predicted, actual, calibration, provenance=identity, interval_level=.8)
    for group, scored in zip(calibration["scopes"], result["scopes"]):
        mask = predicted.horizon == group["scope"]["horizon"]
        scales = predicted.loc[mask, "scale"].to_numpy() if scaled else np.ones(mask.sum())
        samples = 100 + scales[:, None] * np.array(group["residuals"])[None, :]
        expected = compute_ensemble_metrics(samples, predicted.loc[mask], actual.loc[mask], interval_level=.8)
        for metric in ("crps", "coverage", "sharpness", "interval_score"):
            assert scored[metric] == pytest.approx(expected[metric])
    assert result["aggregate"]["crps"] == pytest.approx(np.mean([item["crps"] for item in result["scopes"]]))
    assert result["coverage_guarantee"] is False


def test_labels_must_be_observable_at_cutoff_even_if_target_is_earlier():
    predicted, actual = frames()
    actual.loc[0, "available_at"] = pd.Timestamp("2024-02-02T00:00Z")
    with pytest.raises(ValueError, match="not mature"):
        fit(predicted, actual)


def test_declared_cohort_cannot_omit_calibration_origins():
    predicted, actual = frames()
    with pytest.raises(ValueError, match="complete ordered origin cohort"):
        fit_scoped_calibration(predicted, actual, calibration_origins=[], calibration_end="2024-02-01T00:00Z",
                               provenance=IDENTITY, min_samples=2)


@pytest.mark.parametrize("column,value", [("instrument_id", "BTCUSDT"), ("timeframe", "H4"), ("horizon", 2)])
def test_unknown_scope_rejects_instead_of_pooling(column, value):
    predicted, _ = frames("2024-03-01")
    predicted.loc[0, column] = value
    with pytest.raises(ValueError, match="no calibration"):
        apply_scoped_calibration(predicted, fit(), provenance=IDENTITY)


def test_provenance_tamper_and_reused_fit_origins_reject():
    predicted, _ = frames("2024-03-01")
    calibration = fit()
    with pytest.raises(ValueError, match="provenance mismatch"):
        apply_scoped_calibration(predicted, calibration, provenance={**IDENTITY, "model_hash": "f" * 64})
    broken = copy.deepcopy(calibration)
    broken["scopes"][0]["residuals"][0] += .1
    with pytest.raises(ValueError, match="hash mismatch"):
        apply_scoped_calibration(predicted, broken, provenance=IDENTITY)
    with pytest.raises(ValueError, match="after calibration_end"):
        apply_scoped_calibration(frames()[0], calibration, provenance=IDENTITY)


@pytest.mark.parametrize("phase", ["fit", "apply"])
def test_scale_must_be_available_at_its_origin(phase):
    predicted, actual = frames("2024-03-01" if phase == "apply" else "2024-01-01", scales=True)
    predicted.loc[0, "scale_available_at"] += pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="scale leakage"):
        if phase == "fit":
            fit(predicted, actual, scaled=True)
        else:
            apply_scoped_calibration(predicted, fit(scaled=True), provenance={**IDENTITY, "scale_hash": "e" * 64})


def test_sparse_scope_and_misaligned_actual_reject():
    predicted, actual = frames()
    with pytest.raises(ValueError, match="insufficient calibration"):
        fit(predicted.iloc[:1], actual.iloc[:1])
    with pytest.raises(ValueError, match="identities or order differ"):
        fit(predicted, actual.iloc[::-1])


@pytest.mark.parametrize("phase", ["fit", "apply"])
@pytest.mark.parametrize("target_shift_hours", [0, 1])
def test_each_scoped_origin_has_exactly_one_target(phase, target_shift_hours):
    predicted, actual = frames("2024-03-01" if phase == "apply" else "2024-01-01")
    extra_predicted, extra_actual = predicted.iloc[[0]].copy(), actual.iloc[[0]].copy()
    shift = pd.Timedelta(hours=target_shift_hours)
    extra_predicted["timestamps"] += shift
    extra_actual["timestamps"] += shift
    extra_actual["available_at"] += shift
    predicted = pd.concat([predicted, extra_predicted], ignore_index=True)
    actual = pd.concat([actual, extra_actual], ignore_index=True)
    message = "one target per scoped origin" if target_shift_hours else "origin/target identities must be unique"
    with pytest.raises(ValueError, match=message):
        if phase == "fit":
            fit(predicted, actual)
        else:
            apply_scoped_calibration(predicted, fit(), provenance=IDENTITY)


def test_nonfinite_scale_and_malformed_residual_payload_reject():
    predicted, actual = frames(scales=True)
    predicted.loc[0, "scale"] = 0
    with pytest.raises(ValueError, match="finite and positive"):
        fit(predicted, actual, scaled=True)
    calibration = fit()
    calibration["scopes"][0]["residuals"] = []
    calibration["calibration_hash"] = hash_mapping({key: value for key, value in calibration.items()
                                                  if key != "calibration_hash"})
    with pytest.raises(ValueError, match="invalid calibration residual"):
        apply_scoped_calibration(frames("2024-03-01")[0], calibration, provenance=IDENTITY)
