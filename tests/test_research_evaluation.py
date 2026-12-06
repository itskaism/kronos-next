"""Behavioral checks for research leakage boundaries and validation-only selection."""
from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest

from kronos_ops.config_hash import hash_mapping
from kronos_ops.research_evaluation import (
    fit_research_calibration,
    generate_baseline_forecasts,
    plan_research_folds,
    score_calibrated_forecasts,
    score_forecasts,
    select_research_trials,
)


def _frame(rows=100):
    return pd.DataFrame({"timestamps": pd.date_range("2025-01-01", periods=rows, freq="5min", tz="UTC"),
                         "close": 100.0 + 2 * np.arange(rows)})


def _policy(frame):
    return {"holdout_start": frame.timestamps.iloc[80].isoformat(), "train_size": 20,
            "calibration_size": 8, "validation_size": 10, "step_size": 7,
            "embargo": 2, "mode": "rolling"}


def _predictions(frame, origins, targets, means=None):
    reference = frame.close.iloc[origins].to_numpy()
    return pd.DataFrame({"origin": frame.timestamps.iloc[origins].to_numpy(),
                         "target": frame.timestamps.iloc[targets].to_numpy(),
                         "mean_close": reference if means is None else means,
                         "reference_close": reference})


def _actual(predictions, closes):
    result = predictions[["origin", "target"]].copy()
    result["close"] = closes
    return result


def test_fold_origins_cannot_look_into_next_region_or_embargo():
    frame = _frame()
    plan = plan_research_folds(frame, _policy(frame), horizon=3)
    first = plan["folds"][0]
    assert first["train_region_indices"] == list(range(20))
    assert first["train_indices"] == list(range(17))
    assert first["calibration_region_indices"] == list(range(22, 30))
    assert first["calibration_indices"] == list(range(22, 27))
    assert first["validation_region_indices"] == list(range(32, 42))
    assert first["validation_indices"] == list(range(32, 39))
    for fold in plan["folds"]:
        for name in ("train", "calibration", "validation"):
            region, origins = fold[f"{name}_region_indices"], fold[f"{name}_indices"]
            assert all(i + 3 in region for i in origins)
            assert origins[-1] + 3 == region[-1]
            assert fold["label_end_indices"][name] == [i + 3 for i in origins]
        assert max(fold["train_region_indices"]) + 3 == min(fold["calibration_region_indices"])
        assert max(fold["calibration_region_indices"]) + 3 == min(fold["validation_region_indices"])
        assert max(fold["validation_region_indices"]) < 78
    assert plan["holdout_indices"] == list(range(80, 97))
    assert plan["holdout_region_indices"] == list(range(80, 100))
    assert plan["plan_hash"] == hash_mapping({k: v for k, v in plan.items() if k != "plan_hash"})


def test_holdout_boundary_is_inclusive_and_between_bar_boundary_never_rounds_back():
    frame = _frame()
    policy = _policy(frame)
    exact = plan_research_folds(frame, policy, 1)
    assert exact["holdout_indices"][0] == 80
    policy["holdout_start"] = (frame.timestamps.iloc[79] + pd.Timedelta(minutes=2)).isoformat()
    assert plan_research_folds(frame, policy, 1)["holdout_indices"][0] == 80


def test_future_prices_do_not_change_plan_and_expanding_train_really_grows():
    frame = _frame()
    policy = _policy(frame)
    policy["mode"] = "expanding"
    before = plan_research_folds(frame, policy, 3)
    frame.loc[80:, "close"] = -999999
    assert before == plan_research_folds(frame, policy, 3)
    assert before["folds"][1]["train_indices"][0] == 0
    assert len(before["folds"][1]["train_indices"]) == len(before["folds"][0]["train_indices"]) + 7


@pytest.mark.parametrize("changes", [
    {"calibration_size": 3}, {"validation_size": 2}, {"train_size": 0},
    {"train_size": 70}, {"step_size": 0}, {"embargo": -1},
    {"holdout_start": "2025-01-01T08:15:00Z"},
    {"holdout_start": "2025-01-01T00:00:00Z"},
    {"holdout_start": "2025-01-01T03:00:00"},
])
def test_empty_undersized_or_ambiguous_splits_fail(changes):
    frame = _frame()
    policy = {**_policy(frame), **changes}
    with pytest.raises(ValueError):
        plan_research_folds(frame, policy, 3)


def test_duplicate_frame_times_and_nonrange_index_fail():
    frame = _frame()
    frame.loc[1, "timestamps"] = frame.timestamps.iloc[0]
    with pytest.raises(ValueError, match="strictly increasing"):
        plan_research_folds(frame, _policy(frame), 1)
    frame = _frame()
    frame.index = pd.Index(range(1, 101))
    with pytest.raises(ValueError, match="RangeIndex"):
        plan_research_folds(frame, _policy(frame), 1)


def test_baselines_are_hand_computable_and_future_prices_cannot_change_them():
    frame = _frame(10)
    predicted = _predictions(frame, [3, 4], [5, 7])
    baselines = generate_baseline_forecasts(frame, predicted, drift_window=2)
    assert baselines["no_change"].mean_close.tolist() == [106, 108]
    assert baselines["drift"].mean_close.tolist() == [110, 114]
    for result in baselines.values():
        pd.testing.assert_frame_equal(result[["origin", "target"]], predicted[["origin", "target"]])
    frame.loc[5:, "close"] = 999999
    changed = generate_baseline_forecasts(frame, predicted, drift_window=2)
    for name in baselines:
        pd.testing.assert_frame_equal(changed[name], baselines[name])


def test_baseline_rejects_insufficient_history_nonmatching_reference_or_target():
    frame = _frame(10)
    with pytest.raises(ValueError, match="sufficient past"):
        generate_baseline_forecasts(frame, _predictions(frame, [1], [4]), drift_window=2)
    predictions = _predictions(frame, [3], [5])
    predictions["reference_close"] += 1
    with pytest.raises(ValueError, match="reference_close"):
        generate_baseline_forecasts(frame, predictions, drift_window=2)
    predictions = _predictions(frame, [3], [5])
    predictions["target"] += pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="exact frame"):
        generate_baseline_forecasts(frame, predictions, drift_window=2)


def test_point_distribution_returns_and_brier_match_hand_calculation():
    predictions = _predictions(_frame(4), [1], [2], [1.0])
    predictions["reference_close"] = 1.0
    actual = _actual(predictions, [2.0])
    metrics = score_forecasts(predictions, actual, samples=np.array([[1.0, 3.0]]))
    assert metrics["mae_price"] == 1
    assert metrics["mae_return"] == 1
    assert metrics["rmse_return"] == 1
    assert metrics["return_rows"] == 1
    assert metrics["crps"] == pytest.approx(.5)
    assert metrics["brier_up"] == pytest.approx(.25)
    assert metrics["coverage"] == 1
    assert metrics["sharpness"] == pytest.approx(1.8)
    assert metrics["distribution"]["crps_convention"] == "finite_empirical"
    json.dumps(metrics, allow_nan=False)


@pytest.mark.parametrize("corruption", ["duplicate", "mismatch", "reverse", "same_target"])
def test_pair_identity_rejects_duplicates_mismatches_and_unordered_rows(corruption):
    predictions = _predictions(_frame(10), [2, 3], [4, 5])
    actual = _actual(predictions, [108, 110])
    if corruption == "duplicate":
        predictions = pd.concat([predictions.iloc[:1], predictions.iloc[:1]], ignore_index=True)
        actual = pd.concat([actual.iloc[:1], actual.iloc[:1]], ignore_index=True)
    elif corruption == "mismatch":
        actual.loc[0, "target"] += pd.Timedelta(seconds=1)
    elif corruption == "reverse":
        predictions, actual = predictions.iloc[::-1], actual.iloc[::-1]
    else:
        predictions["target"] = predictions["origin"]
    with pytest.raises(ValueError):
        score_forecasts(predictions, actual)


@pytest.mark.parametrize("samples", [np.array([[np.nan]]), np.ones((2, 3)), np.empty((1, 0))])
def test_bad_distribution_samples_fail(samples):
    predictions = _predictions(_frame(4), [1], [2])
    with pytest.raises(ValueError):
        score_forecasts(predictions, _actual(predictions, [103]), samples=samples)


def _calibration():
    frame = _frame(10)
    predictions = _predictions(frame, [2, 3], [3, 4], [100, 100])
    calibration = fit_research_calibration(
        predictions, _actual(predictions, [101, 103]),
        calibration_origins=predictions.origin.tolist(), calibration_end=frame.timestamps.iloc[4],
    )
    return frame, predictions, calibration


def test_frozen_calibration_has_hand_computed_intervals_crps_and_no_evaluation_fit():
    frame, _, calibration = _calibration()
    assert calibration["residuals"] == [1, 3]
    predicted = _predictions(frame, [5], [6], [100])
    predicted["reference_close"] = 100
    metrics = score_calibrated_forecasts(predicted, _actual(predicted, [102]), calibration)
    assert metrics["coverage"] == 1
    assert metrics["crps"] == pytest.approx(.5)
    assert metrics["sharpness"] == pytest.approx(1.8)
    assert metrics["brier_up"] == 0
    frozen = deepcopy(calibration)
    altered = score_calibrated_forecasts(predicted, _actual(predicted, [500]), calibration)
    assert altered["sharpness"] == metrics["sharpness"]
    assert altered["calibration_hash"] == metrics["calibration_hash"]
    assert calibration == frozen


def test_calibration_contamination_and_boundary_equality_are_rejected():
    frame, predictions, calibration = _calibration()
    with pytest.raises(ValueError, match="contamination"):
        fit_research_calibration(predictions, _actual(predictions, [101, 103]),
                                 calibration_origins=predictions.origin.tolist(),
                                 calibration_end=frame.timestamps.iloc[3])
    with pytest.raises(ValueError, match="declared train cohort"):
        fit_research_calibration(predictions, _actual(predictions, [101, 103]),
                                 calibration_origins=predictions.origin.tolist()[:1],
                                 calibration_end=frame.timestamps.iloc[4])
    evaluation = _predictions(frame, [4], [5])
    with pytest.raises(ValueError, match="contamination"):
        score_calibrated_forecasts(evaluation, _actual(evaluation, [111]), calibration)
    calibration["residuals"][0] = 900
    evaluation = _predictions(frame, [5], [6])
    with pytest.raises(ValueError, match="hash mismatch"):
        score_calibrated_forecasts(evaluation, _actual(evaluation, [111]), calibration)


def _trial(family, seed, returns=(.1, .1), timeframe="M5", horizon=3):
    folds = []
    for fold, objective in enumerate(returns):
        pair_hash = hash_mapping({"scope": [timeframe, horizon], "fold": fold})
        folds.append({"fold": fold, "forecast_metrics": {"mae_price": 1.0, "coverage": .9, "pair_hash": pair_hash},
                      "trading_metrics": {"total_return": objective, "max_drawdown": .1, "trade_count": 5},
                      "regime_metrics": {"range": {"total_return": objective}},
                      "session_metrics": {"london": {"total_return": objective}},
                      "baselines": {"drift": {"forecast_metrics": {"mae_price": 2.0, "pair_hash": pair_hash}}}})
    return {"id": f"{timeframe}-{family}-{seed}", "timeframe": timeframe, "horizon": horizon,
            "mode": "pretrained", "seed": seed, "strategy": "momentum", "parameters": {"family": family},
            "status": "complete", "folds": folds, "aggregate": {}, "errors": []}


def _selection_policy(**changes):
    return {"expected_seeds": [11, 22], "expected_folds": [0, 1], "max_drawdown": .2,
            "min_trades_per_fold": 3, "min_total_trades": 10, "min_coverage": .8, **changes}


def test_selection_groups_all_seeds_and_does_not_reward_one_lucky_seed():
    trials = [_trial("lucky", 11, (.8, .8)), _trial("lucky", 22, (-.6, -.6)),
              _trial("stable", 11, (.08, .08)), _trial("stable", 22, (.08, .08))]
    result = select_research_trials(trials, _selection_policy())
    assert result["selected_trial_ids"] == ["M5-stable-11", "M5-stable-22"]
    assert result["candidate_count"] == 2
    assert result["attempted_trial_count"] == 4
    lucky = next(item for item in result["families"] if item["family"]["parameters"]["family"] == "lucky")
    assert lucky["aggregate"]["objective_mean"] == pytest.approx(.1)
    assert lucky["aggregate"]["seed_std"] == pytest.approx(.7)
    assert lucky["regime_stability"]["range"]["observed_runs"] == 4
    assert lucky["session_stability"]["london"]["metrics"]["total_return"]["std"] == pytest.approx(.7)
    assert any("Multiple comparisons" in item for item in result["limitations"])
    json.dumps(result, allow_nan=False)


def test_holdout_aggregate_and_trial_order_cannot_affect_selection_or_hash():
    trials = [_trial("stable", seed) for seed in (11, 22)]
    original = select_research_trials(trials, _selection_policy())
    for trial in trials:
        trial["holdout"] = {"total_return": 999999, "winner": True}
        trial["aggregate"] = {"total_return": -999999}
        trial["folds"][0]["holdout"] = {"total_return": 999999}
    modified = select_research_trials(list(reversed(trials)), _selection_policy())
    assert original == modified
    trials[0]["folds"][0]["forecast_metrics"]["coverage"] = .85
    assert select_research_trials(trials, _selection_policy())["selection_hash"] != original["selection_hash"]


@pytest.mark.parametrize("kind,reason", [
    ("seed", "missing_or_unexpected_seed"), ("fold", "missing_or_unexpected_fold"),
    ("failed", "failed_trial"), ("trades", "insufficient_trades"),
    ("risk", "drawdown_threshold"), ("coverage", "coverage_threshold"),
    ("objective", "missing_or_nonfinite_objective"), ("pair", "missing_pair_evidence"),
    ("duplicate_fold", "duplicate_fold_evidence"), ("failed_fold", "failed_fold"),
])
def test_missing_failed_or_risk_failing_evidence_rejects_whole_family(kind, reason):
    trials = [_trial("stable", seed) for seed in (11, 22)]
    fold = trials[0]["folds"][0]
    if kind == "seed":
        trials.pop()
    elif kind == "fold":
        trials[0]["folds"].pop()
    elif kind == "failed":
        trials[0]["status"] = "failed"
    elif kind == "trades":
        fold["trading_metrics"]["trade_count"] = 0
    elif kind == "risk":
        fold["trading_metrics"]["max_drawdown"] = .21
    elif kind == "coverage":
        fold["forecast_metrics"]["coverage"] = .79
    elif kind == "objective":
        del fold["trading_metrics"]["total_return"]
    elif kind == "pair":
        del fold["forecast_metrics"]["pair_hash"]
    elif kind == "duplicate_fold":
        trials[0]["folds"].append(deepcopy(fold))
    elif kind == "failed_fold":
        fold["status"] = "failed"
    result = select_research_trials(trials, _selection_policy())
    assert result["selected_trial_ids"] == []
    assert any(reason in value for value in result["families"][0]["rejection_reasons"])


def test_duplicate_seed_and_trial_ids_cannot_create_extra_votes():
    trials = [_trial("stable", seed) for seed in (11, 22)]
    duplicate = deepcopy(trials[0])
    duplicate["id"] = "other-id"
    result = select_research_trials([*trials, duplicate], _selection_policy())
    assert not result["selected_trial_ids"]
    assert "duplicate_seed_evidence" in result["families"][0]["rejection_reasons"]
    with pytest.raises(ValueError, match="unique"):
        select_research_trials([*trials, trials[0]], _selection_policy())


def test_different_validation_pairs_reject_comparison_but_scopes_are_independent():
    trials = [_trial("stable", seed) for seed in (11, 22)]
    trials[0]["folds"][0]["forecast_metrics"]["pair_hash"] = "a" * 64
    result = select_research_trials(trials, _selection_policy())
    assert not result["selected_trial_ids"]
    assert "nonmatching_validation_cohorts" in result["families"][0]["rejection_reasons"]
    trials += [_trial("other", seed, (.01,), timeframe="H4") for seed in (11, 22)]
    for trial in trials[-2:]:
        trial["folds"][0]["trading_metrics"]["trade_count"] = 10
    result = select_research_trials(trials, _selection_policy(expected_folds_by_scope={"M5:3": [0, 1], "H4:3": [0]}))
    assert result["selected_trial_ids"] == ["H4-other-11", "H4-other-22"]
    assert len(result["selections"]) == 2


def test_each_scope_selects_its_own_family_even_with_lower_absolute_returns():
    trials = [_trial("stable", seed) for seed in (11, 22)]
    trials += [_trial("other", seed, (.01, .01), timeframe="H4") for seed in (11, 22)]
    result = select_research_trials(trials, _selection_policy())
    assert len(result["selected_trial_ids"]) == 4
    assert len(result["selected_family_hashes"]) == 2


def test_minimum_objective_rejects_least_losing_candidate():
    trials = [_trial("losing", seed, (-.01, -.01)) for seed in (11, 22)]
    result = select_research_trials(trials, _selection_policy(min_objective=0))
    assert not result["selected_trial_ids"]
    assert "minimum_objective_threshold" in result["families"][0]["rejection_reasons"]


@pytest.mark.parametrize("kind", ["worse", "equal", "missing", "pair"])
def test_baseline_gate_requires_strict_improvement_and_exact_evidence(kind):
    trials = [_trial("stable", seed) for seed in (11, 22)]
    policy = _selection_policy(require_baseline_improvement=True)
    assert len(select_research_trials(trials, policy)["selected_trial_ids"]) == 2
    baseline = trials[0]["folds"][0]["baselines"]["drift"]["forecast_metrics"]
    if kind == "worse":
        baseline["mae_price"] = .5
    elif kind == "equal":
        baseline["mae_price"] = 1
    elif kind == "missing":
        del baseline["mae_price"]
    else:
        baseline["pair_hash"] = "a" * 64
    assert not select_research_trials(trials, policy)["selected_trial_ids"]


def test_minimize_objective_and_invalid_holdout_objectives():
    trials = [_trial("better", seed) for seed in (11, 22)]
    trials += [_trial("worse", seed) for seed in (11, 22)]
    for trial in trials[2:]:
        for fold in trial["folds"]:
            fold["forecast_metrics"]["mae_price"] = 2
    result = select_research_trials(trials, _selection_policy(objective="forecast_metrics.mae_price", direction="minimize"))
    assert result["selected_trial_ids"] == ["M5-better-11", "M5-better-22"]
    with pytest.raises(ValueError, match="validation"):
        select_research_trials(trials, _selection_policy(objective="holdout.total_return"))


def test_fold_coverage_distinguishes_repeated_origins_from_unique_market_bars():
    frame = _frame()
    policy = _policy(frame)
    overlapping = plan_research_folds(frame, policy, 1)["validation_coverage"]
    assert overlapping == {"origin_occurrences": 54, "unique_origins": 44,
                           "bar_occurrences": 60, "unique_bars": 45, "overlapping_validation": True}
    policy["step_size"] = 10
    disjoint = plan_research_folds(frame, policy, 1)["validation_coverage"]
    assert disjoint == {"origin_occurrences": 36, "unique_origins": 36,
                        "bar_occurrences": 40, "unique_bars": 40, "overlapping_validation": False}


def test_repeating_seeds_cannot_satisfy_per_seed_trade_minimum():
    trials = [_trial("same", seed) for seed in (11, 22)]
    rejected = select_research_trials(trials, _selection_policy(min_total_trades=15))
    assert rejected["selected_trial_ids"] == []
    assert rejected["families"][0]["rejection_reasons"] == ["insufficient_total_trades"]
    accepted = select_research_trials(trials, _selection_policy(min_total_trades=10))
    assert accepted["families"][0]["aggregate"]["trades_by_seed"] == {"11": 10, "22": 10}
