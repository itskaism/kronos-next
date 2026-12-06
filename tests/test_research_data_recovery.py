"""Behavioral controls for PIT, purging, proper scores and immutable recovery."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from kronos_ops.data_contract import validate_market_csv
from kronos_ops.data_audit import check_market_quality
from kronos_ops.evaluation import compute_forecast_metrics, compute_ensemble_metrics, fit_train_calibration, calibrated_intervals
from kronos_ops.evaluation_cohort import build_evaluation_cohort, evaluate_cohort_origin, save_evaluation_checkpoint, recover_evaluation_checkpoint
from kronos_ops.split_manifest import build_time_split_manifest
from kronos_ops.walk_forward import build_walk_forward_manifest


def _frame(values, origin="2024-01-01T00:00:00Z"):
    return pd.DataFrame({"origin_timestamp": [origin] * len(values), "timestamps": pd.date_range(pd.Timestamp(origin) + pd.Timedelta(hours=1), periods=len(values), freq="h"), "close": values})


def _market(tmp_path, **changes):
    stamps = pd.date_range("2024-01-01", periods=30, freq="h", tz="UTC")
    frame = pd.DataFrame({"timestamps": stamps, "open": 10., "high": 12., "low": 9., "close": 11., "available_at": stamps})
    for key, value in changes.items():
        frame[key] = value
    path = tmp_path / "market.csv"
    frame.to_csv(path, index=False)
    return path, stamps, frame


def test_closed_bar_availability_and_quality(tmp_path):
    path, stamps, _ = _market(tmp_path)
    report = validate_market_csv(path, as_of=stamps[-1].isoformat(), expected_freq="h", available_at_col="available_at")
    assert check_market_quality(report)["ok"]
    assert len(report["content_hash"]) == 64
    with pytest.raises(ValueError, match="closed-bar"):
        validate_market_csv(path, as_of=stamps[-2].isoformat())
    with pytest.raises(ValueError, match="closed-bar"):
        validate_market_csv(path, as_of=stamps[-1].isoformat(), timestamp_semantics="open", bar_duration="1h")
    assert not check_market_quality(validate_market_csv(path))["ok"]
    changed = copy.deepcopy(report)
    changed["quality_report"]["as_of"] = stamps[0].isoformat()
    assert not check_market_quality(changed)["ok"]


def test_pit_late_availability_and_contradictory_duplicates(tmp_path):
    path, stamps, frame = _market(tmp_path)
    frame.loc[29, "available_at"] = stamps[-1] + pd.Timedelta(hours=1)
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="point-in-time"):
        validate_market_csv(path, as_of=stamps[-1].isoformat(), available_at_col="available_at")
    pd.concat([frame, frame.iloc[[-1]].assign(close=10.)]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="contradictory duplicate"):
        validate_market_csv(path)


def test_explicit_calendar_gap_reporting(tmp_path):
    path, stamps, frame = _market(tmp_path)
    frame.drop(index=5).to_csv(path, index=False)
    manifest = validate_market_csv(path, expected_timestamps=[ts.isoformat() for ts in stamps], gap_policy="report")
    assert manifest["gap_count"] == 1
    assert manifest["quality_report"]["missing_timestamps"] == [stamps[5].isoformat()]
    with pytest.raises(ValueError, match="gap"):
        validate_market_csv(path, expected_freq="h")


def test_split_and_walk_forward_purge_label_end(tmp_path):
    path, stamps, frame = _market(tmp_path)
    frame["label_end"] = stamps + pd.Timedelta(hours=2)
    frame.loc[5, "label_end"] = stamps[15]
    frame.to_csv(path, index=False)
    manifest = build_time_split_manifest(path, train_end=stamps[10].isoformat(), val_end=stamps[21].isoformat(), lookback_window=2, predict_window=2, label_end_col="label_end")
    assert 5 not in manifest["splits"]["train"]["origin_indices"]
    assert manifest["splits"]["train"]["purged_label_overlap"] == 1
    walk = build_walk_forward_manifest(stamps, train_size=8, val_size=4, label_ends=stamps + pd.Timedelta(hours=2))
    assert walk["splits"][0]["train_indices"] == list(range(6))
    with pytest.raises(ValueError, match="empty training"):
        build_walk_forward_manifest(stamps, train_size=8, val_size=4, label_ends=[stamps[-1]] * len(stamps))
    labels = list(stamps)
    labels[3] = stamps[8]
    interior = build_walk_forward_manifest(stamps, train_size=8, val_size=4, label_ends=labels)["splits"][0]
    consumed = frame.iloc[interior["train_indices"]]
    enclosing = frame.iloc[interior["train_start_index"]:interior["train_end_index"] + 1]
    assert 3 not in consumed.index
    assert 3 in enclosing.index
    assert interior["train_indices"] == [0, 1, 2, 4, 5, 6, 7]
    assert interior["train_size"] == len(consumed) == 7


@pytest.mark.parametrize("mutation", ["origin", "target", "truncate", "reorder", "duplicate"])
def test_pairing_rejects_identity_mismatch(mutation):
    predicted = _frame([10., 11.])
    actual = predicted.copy()
    if mutation == "origin":
        actual["origin_timestamp"] = "2023-12-31T23:00:00Z"
    elif mutation == "target":
        actual["timestamps"] += pd.Timedelta(minutes=1)
    elif mutation == "truncate":
        actual = actual.iloc[:1]
    elif mutation == "reorder":
        actual = actual.iloc[::-1]
    else:
        actual = pd.concat([actual.iloc[:1], actual.iloc[:1]])
    with pytest.raises(ValueError):
        compute_forecast_metrics(predicted, actual)


def test_single_row_and_no_cross_origin_returns():
    assert compute_forecast_metrics(_frame([1.]), _frame([1.]))["mae_return"] is None
    frame = pd.concat([_frame([1.]), _frame([3.], origin="2024-01-02T00:00:00Z")], ignore_index=True)
    assert compute_forecast_metrics(frame, frame)["return_rows"] == 0
    metrics = compute_forecast_metrics(_frame([1., 0., 1.]), _frame([1., 0., 1.]))
    assert metrics["undefined_return_rows"] == 1


def test_finite_ensemble_crps_matches_explicit_pairwise_formula():
    samples = np.array([[0., 2., 5.], [2., 4., 6.]])
    predicted, actual = _frame([2., 4.]), _frame([1., 8.])
    score = compute_ensemble_metrics(samples, predicted, actual, interval_level=.8)
    explicit = np.abs(samples - np.array([1., 8.])[:, None]).mean(axis=1) - .5 * np.abs(samples[:, :, None] - samples[:, None, :]).mean(axis=(1, 2))
    assert score["crps"] == pytest.approx(explicit.mean())
    assert score["coverage"] == .5
    assert score["sharpness"] == pytest.approx(3.6)
    assert score["interval_score"] == pytest.approx(15.6)
    one = compute_ensemble_metrics(np.array([[2.], [4.]]), predicted, actual)
    assert one["crps"] == 2.5
    with pytest.raises(ValueError, match="finite"):
        compute_ensemble_metrics(np.array([[np.inf], [1.]]), predicted, actual)


def test_train_calibration_rejects_contamination():
    predicted, actual = _frame([1., 2.]), _frame([2., 3.])
    args = {"train_origins": ["2024-01-01T00:00:00Z"], "train_end": "2024-01-01T02:00:00Z"}
    calibration = fit_train_calibration(predicted, actual, **args)
    heldout = _frame([1., 2.], origin="2024-01-02T00:00:00Z")
    assert calibrated_intervals(heldout, calibration)["lower"].tolist() == [2., 3.]
    with pytest.raises(ValueError, match="contamination"):
        fit_train_calibration(predicted, actual, **{**args, "train_end": "2024-01-01T01:00:00Z"})
    with pytest.raises(ValueError, match="cohort"):
        fit_train_calibration(predicted, actual, **{**args, "train_origins": ["2023-12-31T00:00:00Z"]})
    with pytest.raises(ValueError, match="contamination"):
        calibrated_intervals(predicted, calibration)


def _cohort_results():
    frames = [_frame([1., 2.]), _frame([1., 2.], origin="2024-01-02T00:00:00Z")]
    cohort = build_evaluation_cohort(origins=[{"origin_timestamp": frame["origin_timestamp"].iloc[0], "target_timestamps": frame["timestamps"].tolist(), "input_hash": "a" * 64} for frame in frames], data_hash="b" * 64, split_hash="c" * 64, model_hash="d" * 64, config_hash="e" * 64)
    results = [evaluate_cohort_origin(cohort, origin_id=origin["origin_id"], predicted=frame, actual=frame, samples=np.array([[1., 1.], [2., 2.]]), compute={"device": "cpu", "backend": "test-analytic", "wall_seconds": 0., "sample_count": 2}, representation="raw") for origin, frame in zip(cohort["origins"], frames)]
    return cohort, results


def test_cohort_checkpoint_resume_preserves_completed_results(tmp_path):
    cohort, results = _cohort_results()
    ids = [result["origin_id"] for result in results]
    first = save_evaluation_checkpoint(tmp_path, cohort, results=results[:1])
    recovered = recover_evaluation_checkpoint(tmp_path, cohort, checkpoint_hash=first["checkpoint_hash"], completed_origin_ids=ids[:1])
    final = save_evaluation_checkpoint(tmp_path, cohort, results=results, previous_checkpoint=recovered)
    assert final["complete"] and final["results"][0] == first["results"][0]
    assert recover_evaluation_checkpoint(tmp_path, cohort, checkpoint_hash=final["checkpoint_hash"], completed_origin_ids=ids) == final
    with pytest.raises(ValueError, match="drop or replace"):
        save_evaluation_checkpoint(tmp_path, cohort, results=results[1:], previous_checkpoint=recovered)
    with pytest.raises(ValueError, match="set/order"):
        recover_evaluation_checkpoint(tmp_path, cohort, checkpoint_hash=final["checkpoint_hash"], completed_origin_ids=ids[::-1])


@pytest.mark.parametrize("mutation", ["missing", "changed", "cohort"])
def test_cohort_recovery_rejects_missing_or_changed_evidence(tmp_path, mutation):
    cohort, results = _cohort_results()
    checkpoint = save_evaluation_checkpoint(tmp_path, cohort, results=results)
    path = tmp_path / f"result-{cohort['cohort_hash']}-{results[0]['origin_id']}.json"
    if mutation == "missing":
        path.unlink()
    elif mutation == "changed":
        path.write_text('{}')
    else:
        cohort = build_evaluation_cohort(origins=cohort["origins"], data_hash="f" * 64, split_hash=cohort["split_hash"], model_hash=cohort["model_hash"], config_hash=cohort["config_hash"])
    with pytest.raises(ValueError):
        recover_evaluation_checkpoint(tmp_path, cohort, checkpoint_hash=checkpoint["checkpoint_hash"], completed_origin_ids=[result["origin_id"] for result in results])


def test_floating_clock_is_not_silently_utc(tmp_path):
    path, stamps, frame = _market(tmp_path)
    frame["timestamps"] = stamps.tz_localize(None)
    frame["available_at"] = stamps.tz_localize(None)
    frame.to_csv(path, index=False)
    floating = validate_market_csv(path, as_of="2024-01-02T05:00:00", available_at_col="available_at", expected_freq="h")
    assert floating["timestamp_start"] == "2024-01-01T00:00:00"
    assert floating["quality_report"]["timestamp_timezone"] == "floating_unknown"
    assert floating["quality_report"]["closed_bar_status"] == "unknown"
    assert not check_market_quality(floating)["ok"]
    with pytest.raises(ValueError, match="floating naive"):
        validate_market_csv(path, as_of="2024-01-02T05:00:00Z")
    localized = validate_market_csv(path, as_of="2024-01-02T05:00:00Z", source_timezone="UTC", available_at_col="available_at", expected_freq="h")
    assert check_market_quality(localized)["ok"]
    assert localized["timestamp_start"].endswith("+00:00")


def test_pairing_calibration_and_cohort_reject_mixed_clocks():
    naive = _frame([1., 2.], origin="2024-01-01T00:00:00")
    aware = _frame([1., 2.])
    assert compute_forecast_metrics(naive, naive)["mae_price"] == 0.
    with pytest.raises(ValueError, match="identities"):
        compute_forecast_metrics(naive, aware)
    with pytest.raises(ValueError, match="floating naive"):
        fit_train_calibration(naive, naive, train_origins=["2024-01-01T00:00:00"], train_end="2024-01-01T02:00:00Z")
    with pytest.raises(ValueError, match="floating naive"):
        build_evaluation_cohort(origins=[{"origin_timestamp": "2024-01-01T00:00:00", "target_timestamps": ["2024-01-01T01:00:00Z"], "input_hash": "a" * 64}], data_hash="b" * 64, split_hash="c" * 64, model_hash="d" * 64, config_hash="e" * 64)
    mixed = naive.copy()
    mixed["origin_timestamp"] = ["2024-01-01T00:00:00", "2024-01-01T00:00:00Z"]
    with pytest.raises(ValueError, match="mixed naive/aware"):
        compute_forecast_metrics(mixed, mixed)


def test_split_and_label_purge_reject_mixed_clocks(tmp_path):
    path, stamps, frame = _market(tmp_path)
    with pytest.raises(ValueError, match="floating naive"):
        build_time_split_manifest(path, train_end="2024-01-01T10:00:00", val_end="2024-01-01T21:00:00", lookback_window=2, predict_window=2)
    with pytest.raises(ValueError, match="floating naive"):
        build_walk_forward_manifest(stamps, train_size=8, val_size=4, label_ends=stamps.tz_localize(None))


@pytest.mark.parametrize("truth", [1.0, 5e306])
def test_ensemble_final_mean_stays_finite_for_representable_scores(truth):
    scores = compute_ensemble_metrics(np.zeros((2, 1)), _frame([0., 0.]), _frame([truth, truth]))
    assert np.isfinite(scores["interval_score"])
    assert scores["interval_score"] == pytest.approx(20.0 * truth)
    assert scores["crps"] == pytest.approx(truth)


@pytest.mark.parametrize("residual,point,expected", [(1., 1., 2.), (1e308, 1e308, None), (-1e308, -1e308, None)])
def test_calibration_final_bounds_are_finite_or_rejected(residual, point, expected):
    calibration = fit_train_calibration(
        _frame([0.]), _frame([residual]),
        train_origins=["2024-01-01T00:00:00Z"], train_end="2024-01-01T01:00:00Z",
    )
    heldout = _frame([point], origin="2024-01-02T00:00:00Z")
    if expected is None:
        with pytest.raises(ValueError, match="bounds.*finite"):
            calibrated_intervals(heldout, calibration)
    else:
        intervals = calibrated_intervals(heldout, calibration)
        assert intervals["lower"].tolist() == [expected]
        assert intervals["upper"].tolist() == [expected]
