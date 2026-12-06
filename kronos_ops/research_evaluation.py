"""Leakage-safe research splits, paired scores, calibration and family selection.

Split sizes count *bar regions*, not surviving origins: an origin is eligible only
when its horizon's terminal bar is inside that same region. ``*_region_indices``
include label tails; ``*_indices`` are forecast origins. Embargo counts unused
bars between regions. The final holdout starts inclusively at ``holdout_start``.

Predictions use origin/target/mean_close/reference_close; actuals use
origin/target/close. Baselines use exactly those pairs and only origin history.
Calibration declares an exact origin cohort and its inclusive last label time.

Selection policy: objective (default trading_metrics.total_return), direction
(maximize/minimize), stability_penalty (default 1), expected_seeds/expected_folds,
min_trades_per_fold/min_total_trades (default 1), max_drawdown (default 1), and
min_coverage (default 0, predictive interval coverage, not trading participation).
``expected_folds_by_scope`` optionally maps ``"M5:3"`` to fold ids and overrides
the common expected_folds. ``min_objective`` is an optional lower bound on the
family mean (independent of ranking direction). ``require_baseline_improvement``
requires every run to strictly improve over ``baseline`` (drift/no_change) on
``baseline_metric`` (default forecast_metrics.mae_price) in ``baseline_direction``
(default minimize), with matching pair evidence.
Families are timeframe/horizon/mode/strategy/parameters, never individual seeds.
One family wins per timeframe/horizon scope. Complete equal seed/fold grids and
identical forecast pair hashes are required within each scope. Only fold metrics
are read: supplied aggregate, holdout and trial-level performance are ignored.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from .config_hash import hash_mapping
from .evaluation import (
    calibrated_intervals,
    compute_ensemble_metrics,
    compute_forecast_metrics,
    fit_train_calibration,
    paired_keys,
)
from .walk_forward import generate_walk_forward_splits


def _integer(name: str, value: Any, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _utc(values: Any, name: str) -> pd.DatetimeIndex:
    parsed = [pd.Timestamp(value) for value in values]
    if any(pd.isna(value) or value.tzinfo is None for value in parsed):
        raise ValueError(f"{name} must contain explicit timezone-aware timestamps")
    return pd.DatetimeIndex([value.tz_convert("UTC") for value in parsed])


def _frame_times(frame: pd.DataFrame) -> pd.DatetimeIndex:
    if not frame.index.equals(pd.RangeIndex(len(frame))):
        raise ValueError("prepared frame must have RangeIndex")
    if "timestamps" not in frame:
        raise ValueError("prepared frame requires timestamps")
    times = _utc(frame["timestamps"], "timestamps")
    if not len(times) or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("timestamps must be nonempty and strictly increasing")
    return times


def summarize_fold_coverage(folds):
    """Count repeated and unique validation observations, not independent events."""
    origins = [index for fold in folds for index in fold["validation_indices"]]
    bars = [index for fold in folds for index in fold["validation_region_indices"]]
    return {"origin_occurrences": len(origins), "unique_origins": len(set(origins)),
            "bar_occurrences": len(bars), "unique_bars": len(set(bars)),
            "overlapping_validation": len(bars) != len(set(bars))}


def plan_research_folds(frame: pd.DataFrame, split_policy: Mapping, horizon: int) -> dict:
    """Plan rolling/expanding folds and a sealed, chronologically final holdout.

    Labels ending exactly at a region's last bar are admissible. Labels ending
    at the *next* region's first bar are not. The shared walk-forward planner
    performs label-overlap purging; region-tail trimming additionally prevents
    labels from using embargo bars. No incomplete validation folds are emitted.
    """
    times = _frame_times(frame)
    horizon = _integer("horizon", horizon)
    sizes = {name: _integer(name, split_policy.get(name)) for name in
             ("train_size", "calibration_size", "validation_size", "step_size")}
    if any(size <= horizon for key, size in sizes.items() if key != "step_size"):
        raise ValueError("train/calibration/validation regions must exceed horizon")
    embargo = _integer("embargo", split_policy.get("embargo", 0), 0)
    mode = split_policy.get("mode", "rolling")
    boundary = _utc([split_policy.get("holdout_start")], "holdout_start")[0]
    holdout_start = int(times.searchsorted(boundary, side="left"))
    if holdout_start == 0 or len(times) - holdout_start <= horizon:
        raise ValueError("empty or undersized pre-holdout/holdout region")
    development_end = holdout_start - embargo
    if development_end <= 0:
        raise ValueError("embargo leaves no pre-holdout region")
    combined = sizes["train_size"] + embargo + sizes["calibration_size"]
    # All development label ends exist in the source, including origins purged
    # near its end. They are never synthesized across missing market bars.
    labels = times[np.minimum(np.arange(development_end) + horizon, len(times) - 1)]
    outer = generate_walk_forward_splits(
        times[:development_end], train_size=combined, val_size=sizes["validation_size"],
        step_size=sizes["step_size"], mode=mode, embargo=embargo, label_ends=labels,
    )
    folds = []
    for split in outer:
        val_start = split["val_start_index"]
        cal_end = val_start - embargo
        cal_start = cal_end - sizes["calibration_size"]
        train_end = cal_start - embargo
        train_start = 0 if mode == "expanding" else train_end - sizes["train_size"]
        internal_times = times[train_start:cal_end]
        internal_labels = times[np.arange(train_start, cal_end) + horizon]
        inner = generate_walk_forward_splits(
            internal_times, train_size=train_end - train_start,
            val_size=sizes["calibration_size"], embargo=embargo,
            label_ends=internal_labels,
        )[0]
        regions = {
            "train": list(range(train_start, train_end)),
            "calibration": list(range(cal_start, cal_end)),
            "validation": list(range(val_start, split["val_end_index"] + 1)),
        }
        fold = {"fold": split["fold"], "boundaries": {}, "label_end_indices": {}}
        purged_train = {train_start + i for i in inner["train_indices"]}
        for name, region in regions.items():
            origins = [i for i in region if i + horizon <= region[-1]]
            if name == "train":
                origins = [i for i in origins if i in purged_train]
            if not origins:
                raise ValueError(f"empty {name} origins after label purge")
            fold[f"{name}_region_indices"] = region
            fold[f"{name}_indices"] = origins
            fold["label_end_indices"][name] = [i + horizon for i in origins]
            fold["boundaries"][name] = {
                "start": times[region[0]].isoformat(), "end": times[region[-1]].isoformat(),
                "origin_count": len(origins), "purged_origins": len(region) - len(origins),
            }
        fold["fold_hash"] = hash_mapping(fold)
        folds.append(fold)
    payload = {
        "schema_version": 1, "horizon": horizon, "mode": mode,
        "embargo": embargo, "sizes": sizes, "timestamp_timezone": "UTC",
        "holdout_start": boundary.isoformat(), "folds": folds,
        "holdout_indices": list(range(holdout_start, len(times) - horizon)),
        "holdout_region_indices": list(range(holdout_start, len(times))),
        "holdout_label_end_indices": list(range(holdout_start + horizon, len(times))),
        "timestamp_hash": hash_mapping({"timestamps": [time.isoformat() for time in times]}),
        "label_policy": "terminal_bar_inside_own_region_inclusive",
        "holdout_status": "sealed",
        "validation_coverage": summarize_fold_coverage(folds),
    }
    payload["plan_hash"] = hash_mapping(payload)
    return payload


def _paired_frame(frame: pd.DataFrame, *, predicted: bool) -> pd.DataFrame:
    required = ["origin", "target", "mean_close" if predicted else "close"]
    if any(column not in frame for column in required):
        raise ValueError(f"paired frame requires {required}")
    result = pd.DataFrame({
        "origin_timestamp": _utc(frame["origin"], "origin"),
        "timestamps": _utc(frame["target"], "target"),
        "close": frame[required[-1]].to_numpy(),
    })
    paired_keys(result)
    return result


def _numeric(frame: pd.DataFrame, column: str, *, positive: bool = False) -> np.ndarray:
    if column not in frame:
        raise ValueError(f"missing required column {column}")
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (positive and (values <= 0).any()):
        raise ValueError(f"{column} must contain finite{' positive' if positive else ''} values")
    return values


def _interval_metrics(truth: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                      interval_level: float) -> dict:
    if not 0 < interval_level < 1 or not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("interval bounds and level must be finite and valid")
    if (lower > upper).any():
        raise ValueError("interval lower bound exceeds upper bound")
    width = upper - lower
    interval_score = width + 2 / (1 - interval_level) * (
        np.maximum(lower - truth, 0) + np.maximum(truth - upper, 0))
    if not np.isfinite(interval_score).all():
        raise ValueError("interval scores overflowed")
    return {"interval_level": interval_level,
            "coverage": float(np.mean((truth >= lower) & (truth <= upper))),
            "sharpness": float(np.mean(width)), "interval_score": float(np.mean(interval_score))}


def score_forecasts(predictions: pd.DataFrame, actual: pd.DataFrame, *, samples=None) -> dict:
    """Score exact pairs, origin-relative returns and empirical distributions.

    Optional supplied intervals are scored at predictions.attrs['interval_level']
    (default .9). With samples, sample quantiles and sample up-probabilities take
    precedence; CRPS uses the existing finite empirical-distribution convention.
    """
    predicted = _paired_frame(predictions, predicted=True)
    observed = _paired_frame(actual, predicted=False)
    metrics = compute_forecast_metrics(predicted, observed)
    reference = _numeric(predictions, "reference_close", positive=True)
    mean = _numeric(predictions, "mean_close")
    truth = _numeric(actual, "close")
    error = (mean - truth) / reference
    metrics.update({
        "return_rows": len(reference), "undefined_return_rows": 0,
        "mae_return": float(np.mean(np.abs(error))),
        "rmse_return": float(np.sqrt(np.mean(error ** 2))),
        "directional_accuracy": float(np.mean(np.sign(mean - reference) == np.sign(truth - reference))),
        "return_convention": "terminal_close_relative_to_own_origin",
    })
    interval_level = predictions.attrs.get("interval_level", .9)
    if samples is not None:
        distribution = compute_ensemble_metrics(samples, predicted, observed, interval_level=interval_level)
        metrics["distribution"] = distribution
        for key in ("coverage", "interval_score", "sharpness", "interval_level", "crps"):
            metrics[key] = distribution[key]
        probability = (np.asarray(samples, dtype=float) > reference[:, None]).mean(axis=1)
        metrics["probability_source"] = "empirical_samples"
    else:
        probability = _numeric(predictions, "probability_up") if "probability_up" in predictions else None
        if "lower_close" in predictions or "upper_close" in predictions:
            metrics.update(_interval_metrics(truth, _numeric(predictions, "lower_close"),
                                             _numeric(predictions, "upper_close"), interval_level))
        metrics["distribution"] = None
        metrics["distribution_reason"] = "terminal samples were not supplied"
        metrics["probability_source"] = "declared" if probability is not None else None
    if probability is not None and ((probability < 0) | (probability > 1)).any():
        raise ValueError("probability_up must lie in [0, 1]")
    metrics["brier_up"] = (float(np.mean((probability - (truth > reference)) ** 2))
                           if probability is not None else None)
    if any(isinstance(value, float) and not math.isfinite(value) for value in metrics.values()):
        raise ValueError("forecast metrics overflowed")
    return metrics


def generate_baseline_forecasts(frame: pd.DataFrame, predictions: pd.DataFrame, *,
                                drift_window: int = 20) -> dict[str, pd.DataFrame]:
    """Return no-change and trailing mean price-change drift on identical pairs.

    Drift uses exactly ``drift_window`` past close-to-close increments ending at
    the origin, projected for the target's observed bar distance. Degenerate
    point distributions do not purport to estimate predictive uncertainty.
    """
    times = _frame_times(frame)
    drift_window = _integer("drift_window", drift_window)
    _paired_frame(predictions, predicted=True)
    if predictions.empty:
        raise ValueError("baseline predictions must be nonempty")
    origins = _utc(predictions["origin"], "origin")
    targets = _utc(predictions["target"], "target")
    origin_positions, target_positions = times.get_indexer(origins), times.get_indexer(targets)
    if (origin_positions < drift_window).any() or (target_positions < 0).any():
        raise ValueError("baseline pairs need exact frame timestamps and sufficient past drift history")
    close = _numeric(frame, "close", positive=True)
    reference = close[origin_positions]
    if not np.array_equal(reference, _numeric(predictions, "reference_close", positive=True)):
        raise ValueError("baseline reference_close does not match origin close")
    increments = np.array([np.diff(close[i - drift_window:i + 1]).mean() for i in origin_positions])
    drift = reference + increments * (target_positions - origin_positions)
    result = {}
    for name, mean in (("no_change", reference), ("drift", drift)):
        if not np.isfinite(mean).all():
            raise ValueError("baseline forecast overflowed")
        forecast = pd.DataFrame({
            "origin": origins, "target": targets, "mean_close": mean,
            "reference_close": reference, "lower_close": mean, "upper_close": mean,
            "probability_up": (mean > reference).astype(float),
        })
        forecast.attrs.update({"uncertainty": "degenerate_point_baseline", "past_only": True,
                               "drift_window": drift_window if name == "drift" else None})
        result[name] = forecast
    return result


def fit_research_calibration(predictions: pd.DataFrame, actual: pd.DataFrame, *,
                             calibration_origins: Sequence, calibration_end: Any) -> dict:
    """Freeze additive empirical residuals from the declared calibration only."""
    result = fit_train_calibration(
        _paired_frame(predictions, predicted=True), _paired_frame(actual, predicted=False),
        train_origins=[time.isoformat() for time in _utc(calibration_origins, "calibration_origins")],
        train_end=_utc([calibration_end], "calibration_end")[0].isoformat(),
    )
    result["method"] = "calibration_residual_empirical"
    result["fit_region"] = "calibration_only"
    result["calibration_hash"] = hash_mapping({k: v for k, v in result.items() if k != "calibration_hash"})
    return result


def score_calibrated_forecasts(predictions: pd.DataFrame, actual: pd.DataFrame,
                               calibration: dict, *, interval_level: float = .9) -> dict:
    """Apply frozen residual distribution strictly after its last calibration label.

    This estimates forecast-error uncertainty, not a conformal coverage guarantee.
    The raw ensemble is not fitted or reweighted using evaluation outcomes.
    """
    if calibration.get("fit_region") != "calibration_only":
        raise ValueError("research calibration must be fitted on calibration_only")
    predicted = _paired_frame(predictions, predicted=True)
    intervals = calibrated_intervals(predicted, calibration, interval_level=interval_level)
    residuals = np.asarray(calibration["residuals"], dtype=float)
    samples = _numeric(predictions, "mean_close")[:, None] + residuals[None, :]
    calibrated = predictions.copy()
    calibrated.attrs["interval_level"] = interval_level
    calibrated["lower_close"] = intervals["lower"].to_numpy()
    calibrated["upper_close"] = intervals["upper"].to_numpy()
    result = score_forecasts(calibrated, actual, samples=samples)
    result["calibration_hash"] = calibration["calibration_hash"]
    result["calibration"] = "frozen_calibration_residual_empirical"
    result["distribution"]["calibration"] = result["calibration"]
    result["limitations"] = ["Empirical residual calibration is not a finite-sample coverage guarantee."]
    return result


def _finite(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _metric(mapping: Mapping, path: str) -> Any:
    value = mapping
    for component in path.split("."):
        if not isinstance(value, Mapping) or component not in value:
            return None
        value = value[component]
    return value


def _summary(values: Sequence[float]) -> dict:
    data = np.asarray(values, dtype=float)
    scale = float(np.max(np.abs(data)))
    scaled = data / scale if scale else data
    return {"count": len(data), "mean": float(np.mean(scaled) * scale),
            "std": float(np.std(scaled) * scale),
            "min": float(np.min(data)), "max": float(np.max(data))}


def _numeric_leaves(value: Mapping, prefix: str = "") -> dict:
    result = {}
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, Mapping):
            result.update(_numeric_leaves(item, path))
        elif _finite(item):
            result[path] = float(item)
    return result


def _subgroup_stability(folds: Sequence[Mapping], field: str) -> dict:
    values = defaultdict(lambda: defaultdict(list))
    occurrences = defaultdict(int)
    for fold in folds:
        groups = fold.get(field, {})
        if not isinstance(groups, Mapping):
            continue
        for name, metrics in groups.items():
            if not isinstance(metrics, Mapping):
                continue
            occurrences[str(name)] += 1
            for metric, value in _numeric_leaves(metrics).items():
                values[str(name)][metric].append(value)
    return {name: {"observed_runs": occurrences[name], "total_runs": len(folds),
                   "metrics": {metric: _summary(rows) for metric, rows in sorted(values[name].items())}}
            for name in sorted(occurrences)}


def _expected(values: Any, inferred: set, name: str) -> list[int]:
    result = list(inferred) if values is None else list(values)
    if not result or any(isinstance(value, bool) or not isinstance(value, int) for value in result):
        raise ValueError(f"{name} must be a nonempty integer list")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must be unique")
    return sorted(result)


def select_research_trials(trials: Sequence[Mapping], selection_policy: Mapping) -> dict:
    """Freeze validation-only selections, rejecting incomplete/failed families.

    Every seed has equal weight and every fold within a seed has equal weight.
    Rank = signed mean minus penalty * (std(seed means) + std(fold means)).
    Risk/trade/coverage thresholds apply to *every* run, not just the average.
    Scope cohort mismatches reject the whole ambiguous comparison, not an
    arbitrarily chosen majority. Ties break by deterministic family identity.
    """
    if not trials:
        raise ValueError("selection requires attempted trials")
    required = ("timeframe", "horizon", "mode", "strategy", "parameters")
    for trial in trials:
        if not isinstance(trial, Mapping) or any(key not in trial for key in required):
            raise ValueError("trial is missing family identity fields")
        if not isinstance(trial["timeframe"], str) or not trial["timeframe"]:
            raise ValueError("trial timeframe must be a nonempty string")
        _integer("trial horizon", trial["horizon"])
        _integer("trial seed", trial.get("seed"), 0)
        if not isinstance(trial.get("folds", []), list):
            raise ValueError("trial folds must be a list")
        for fold in trial.get("folds", []):
            if not isinstance(fold, Mapping):
                raise ValueError("fold evidence must be a mapping")
            _integer("fold id", fold.get("fold"), 0)
    objective = selection_policy.get("objective", "trading_metrics.total_return")
    if not isinstance(objective, str) or objective.split(".")[0] not in {"trading_metrics", "forecast_metrics"}:
        raise ValueError("objective must reference validation trading_metrics or forecast_metrics")
    if any(part in {"holdout", "aggregate"} for part in objective.split(".")):
        raise ValueError("holdout/aggregate cannot be selection objectives")
    direction = selection_policy.get("direction", "maximize")
    if direction not in {"maximize", "minimize"}:
        raise ValueError("direction must be maximize or minimize")
    penalty = selection_policy.get("stability_penalty", 1.0)
    drawdown = selection_policy.get("max_drawdown", 1.0)
    coverage = selection_policy.get("min_coverage", 0.0)
    if not _finite(penalty) or penalty < 0:
        raise ValueError("stability_penalty must be finite and nonnegative")
    if not _finite(drawdown) or not 0 <= drawdown <= 1 or not _finite(coverage) or not 0 <= coverage <= 1:
        raise ValueError("max_drawdown/min_coverage must be fractions in [0, 1]")
    min_trades = _integer("min_trades_per_fold", selection_policy.get("min_trades_per_fold", 1), 0)
    min_total = _integer("min_total_trades", selection_policy.get("min_total_trades", 1), 0)
    minimum_objective = selection_policy.get("min_objective")
    if minimum_objective is not None and not _finite(minimum_objective):
        raise ValueError("min_objective must be finite when declared")
    require_baseline = selection_policy.get("require_baseline_improvement", False)
    baseline = selection_policy.get("baseline", "drift")
    baseline_metric = selection_policy.get("baseline_metric", "forecast_metrics.mae_price")
    baseline_direction = selection_policy.get("baseline_direction", "minimize")
    if not isinstance(require_baseline, bool) or baseline not in {"drift", "no_change"}:
        raise ValueError("baseline must be drift/no_change and require_baseline_improvement boolean")
    if (not isinstance(baseline_metric, str)
            or baseline_metric.split(".")[0] not in {"trading_metrics", "forecast_metrics"}
            or any(part in {"holdout", "aggregate"} for part in baseline_metric.split("."))):
        raise ValueError("baseline_metric must reference validation trading_metrics or forecast_metrics")
    if baseline_direction not in {"maximize", "minimize"}:
        raise ValueError("baseline_direction must be maximize or minimize")
    seeds = _expected(selection_policy.get("expected_seeds"),
                      {trial.get("seed") for trial in trials}, "expected_seeds")
    folds_by_scope = selection_policy.get("expected_folds_by_scope")
    if folds_by_scope is not None and not isinstance(folds_by_scope, Mapping):
        raise ValueError("expected_folds_by_scope must map timeframe:horizon to fold ids")
    scopes = sorted({(trial["timeframe"], trial["horizon"]) for trial in trials})
    scope_folds = {}
    for timeframe, horizon in scopes:
        scope_key = f"{timeframe}:{horizon}"
        if folds_by_scope is not None and scope_key not in folds_by_scope:
            raise ValueError(f"expected_folds_by_scope is missing {scope_key}")
        declared = (folds_by_scope[scope_key] if folds_by_scope is not None
                    else selection_policy.get("expected_folds"))
        inferred = {fold.get("fold") for trial in trials
                    if (trial["timeframe"], trial["horizon"]) == (timeframe, horizon)
                    for fold in trial.get("folds", [])}
        scope_folds[scope_key] = _expected(declared, inferred, "expected_folds")
    groups = defaultdict(list)
    all_ids = [trial.get("id") for trial in trials]
    if any(not isinstance(identity, str) or not identity for identity in all_ids) or len(set(all_ids)) != len(all_ids):
        raise ValueError("trial ids must be nonempty and unique")
    cohort_hashes = defaultdict(set)
    families = {}
    for trial in trials:
        family = {key: trial[key] for key in required}
        # Reject NaN/Infinity in identity before producing a supposedly stable hash.
        json.dumps(family, allow_nan=False, sort_keys=True)
        identity = hash_mapping(family)
        families[identity] = family
        groups[identity].append(trial)
        scope = (trial["timeframe"], trial["horizon"])
        for fold in trial.get("folds", []):
            pair_hash = _metric(fold, "forecast_metrics.pair_hash")
            if isinstance(pair_hash, str) and pair_hash:
                cohort_hashes[(*scope, fold.get("fold"))].add(pair_hash)
    results = []
    for identity, members in sorted(groups.items()):
        members = sorted(members, key=lambda trial: trial["id"])
        family = families[identity]
        scope = (family["timeframe"], family["horizon"])
        fold_ids = scope_folds[f"{scope[0]}:{scope[1]}"]
        reasons = []
        member_seeds = [trial.get("seed") for trial in members]
        if len(set(member_seeds)) != len(member_seeds):
            reasons.append("duplicate_seed_evidence")
        if set(member_seeds) != set(seeds):
            reasons.append("missing_or_unexpected_seed_evidence")
        if any(len(cohort_hashes[(*scope, fold)]) > 1 for fold in fold_ids):
            reasons.append("nonmatching_validation_cohorts")
        grid = {}
        folds = []
        evidence = []
        total_trades = 0
        trades_by_seed = {seed: 0 for seed in seeds}
        worst_drawdown = 0.0
        for trial in members:
            if trial.get("status") != "complete" or trial.get("errors"):
                reasons.append(f"failed_trial:{trial['id']}")
            observed_folds = [fold.get("fold") for fold in trial.get("folds", [])]
            if len(set(observed_folds)) != len(observed_folds):
                reasons.append(f"duplicate_fold_evidence:{trial['id']}")
            if set(observed_folds) != set(fold_ids):
                reasons.append(f"missing_or_unexpected_fold_evidence:{trial['id']}")
            for fold in trial.get("folds", []):
                label = f"{trial['id']}:{fold.get('fold')}"
                folds.append(fold)
                if fold.get("status", "complete") != "complete" or fold.get("errors"):
                    reasons.append(f"failed_fold:{label}")
                pair_hash = _metric(fold, "forecast_metrics.pair_hash")
                if not isinstance(pair_hash, str) or len(pair_hash) != 64 or any(c not in "0123456789abcdef" for c in pair_hash):
                    reasons.append(f"missing_pair_evidence:{label}")
                value = _metric(fold, objective)
                if not _finite(value):
                    reasons.append(f"missing_or_nonfinite_objective:{label}")
                else:
                    grid[(trial["seed"], fold.get("fold"))] = float(value)
                count = _metric(fold, "trading_metrics.trade_count")
                if not _finite(count) or count < 0 or int(count) != count:
                    reasons.append(f"missing_trade_count:{label}")
                else:
                    total_trades += int(count)
                    trades_by_seed[trial["seed"]] = trades_by_seed.get(trial["seed"], 0) + int(count)
                    if count < min_trades:
                        reasons.append(f"insufficient_trades:{label}")
                risk = _metric(fold, "trading_metrics.max_drawdown")
                if not _finite(risk) or not 0 <= risk <= 1:
                    reasons.append(f"missing_or_invalid_drawdown:{label}")
                else:
                    worst_drawdown = max(worst_drawdown, float(risk))
                    if risk > drawdown:
                        reasons.append(f"drawdown_threshold:{label}")
                if coverage > 0:
                    observed = _metric(fold, "forecast_metrics.coverage")
                    if not _finite(observed) or not coverage <= observed <= 1:
                        reasons.append(f"coverage_threshold:{label}")
                comparison = None
                if require_baseline:
                    baseline_fold = fold.get("baselines", {}).get(baseline, {})
                    baseline_hash = _metric(baseline_fold, "forecast_metrics.pair_hash")
                    model_value = _metric(fold, baseline_metric)
                    baseline_value = _metric(baseline_fold, baseline_metric)
                    if baseline_hash != pair_hash or baseline_hash is None:
                        reasons.append(f"nonmatching_or_missing_baseline_pairs:{label}")
                    if not _finite(model_value) or not _finite(baseline_value):
                        reasons.append(f"missing_baseline_comparison:{label}")
                    else:
                        improvement = (float(baseline_value) - float(model_value)
                                       if baseline_direction == "minimize"
                                       else float(model_value) - float(baseline_value))
                        comparison = {"model": float(model_value), "baseline": float(baseline_value),
                                      "improvement": improvement, "pair_hash": baseline_hash}
                        if not math.isfinite(improvement) or improvement <= 0:
                            reasons.append(f"baseline_not_improved:{label}")
                            if not math.isfinite(improvement):
                                comparison["improvement"] = None
                observed_coverage = _metric(fold, "forecast_metrics.coverage")
                evidence.append({
                    "trial_id": trial["id"], "seed": trial.get("seed"), "fold": fold.get("fold"),
                    "pair_hash": pair_hash if isinstance(pair_hash, str) else None,
                    "objective": float(value) if _finite(value) else None,
                    "trade_count": int(count) if _finite(count) and count >= 0 and int(count) == count else None,
                    "max_drawdown": float(risk) if _finite(risk) else None,
                    "coverage": float(observed_coverage) if _finite(observed_coverage) else None,
                    "baseline_comparison": comparison,
                })
        if any(count < min_total for count in trades_by_seed.values()):
            reasons.append("insufficient_total_trades")
        aggregate = None
        if not reasons:
            matrix = np.asarray([[grid[(seed, fold)] for fold in fold_ids] for seed in seeds])
            seed_means = np.array([_summary(row)["mean"] for row in matrix])
            fold_means = np.array([_summary(column)["mean"] for column in matrix.T])
            mean = _summary(matrix.ravel())["mean"]
            seed_std, fold_std = _summary(seed_means)["std"], _summary(fold_means)["std"]
            score = (mean if direction == "maximize" else -mean) - penalty * (seed_std + fold_std)
            if not all(math.isfinite(value) for value in (mean, seed_std, fold_std, score)):
                reasons.append("aggregate_overflow")
            else:
                aggregate = {"objective_mean": mean, "seed_std": seed_std, "fold_std": fold_std,
                             "run_std": _summary(matrix.ravel())["std"], "stability_adjusted_score": score,
                             "seed_means": {str(seed): float(value) for seed, value in zip(seeds, seed_means)},
                             "fold_means": {str(fold): float(value) for fold, value in zip(fold_ids, fold_means)},
                             "total_trade_executions": total_trades, "worst_drawdown": worst_drawdown,
                             "trades_by_seed": {str(seed): count for seed, count in trades_by_seed.items()},
                             "seed_count": len(seeds), "fold_count": len(fold_ids), "run_count": matrix.size}
                if minimum_objective is not None and mean < minimum_objective:
                    reasons.append("minimum_objective_threshold")
        results.append({
            "family_hash": identity, "family": family,
            "trial_ids": sorted(trial["id"] for trial in members),
            "eligible": not reasons, "rejection_reasons": sorted(set(reasons)), "aggregate": aggregate,
            "validation_evidence": sorted(evidence, key=lambda row: (row["trial_id"], row["fold"])),
            "regime_stability": _subgroup_stability(folds, "regime_metrics"),
            "session_stability": _subgroup_stability(folds, "session_metrics"),
        })
    selections = []
    for timeframe, horizon in scopes:
        candidates = [item for item in results if item["family"]["timeframe"] == timeframe
                      and item["family"]["horizon"] == horizon and item["eligible"]]
        ranked = sorted(candidates, key=lambda item: (-item["aggregate"]["stability_adjusted_score"], item["family_hash"]))
        winner = ranked[0] if ranked else None
        selections.append({"scope": {"timeframe": timeframe, "horizon": horizon},
                           "selected_family_hash": winner["family_hash"] if winner else None,
                           "selected_trial_ids": winner["trial_ids"] if winner else [],
                           "eligible_candidate_count": len(candidates),
                           "reasons": (["Highest validation-only stability-adjusted family score; all seed members retained."]
                                       if winner else ["No family passed complete-evidence and risk gates."])})
    policy = {"objective": objective, "direction": direction, "stability_penalty": float(penalty),
              "expected_seeds": seeds, "expected_folds_by_scope": scope_folds,
              "min_trades_per_fold": min_trades, "min_total_trades": min_total,
              "min_total_trades_basis": "per_seed_across_folds_not_independent_market_events",
              "max_drawdown": float(drawdown), "min_coverage": float(coverage),
              "min_objective": float(minimum_objective) if minimum_objective is not None else None,
              "require_baseline_improvement": require_baseline, "baseline": baseline,
              "baseline_metric": baseline_metric, "baseline_direction": baseline_direction}
    payload = {
        "method": "validation_family_seed_fold_stability", "validation_only": True,
        "policy": policy, "selections": selections, "families": results,
        "selected_trial_ids": sorted(identity for item in selections for identity in item["selected_trial_ids"]),
        "selected_family_hashes": [item["selected_family_hash"] for item in selections
                                   if item["selected_family_hash"] is not None],
        "candidate_count": len(groups), "attempted_trial_count": len(trials),
        "reasons": ["Selection excludes holdout, trial aggregates and best-seed ranking.",
                    "Different timeframe/horizon scopes are not ranked against one another."],
        "limitations": ["Multiple comparisons create selection optimism; no significance or out-of-sample alpha claim.",
                        "Fold overlap and shared market history can correlate observations; dispersion is descriptive.",
                        "Subgroup stability describes supplied regime/session evidence, not causal robustness."],
    }
    if (selection_policy.get("expected_seeds") is None
            or (selection_policy.get("expected_folds") is None and folds_by_scope is None)):
        payload["limitations"].append("Expected grid inferred from attempted trials; entirely omitted seeds/folds cannot be detected.")
    payload["selection_hash"] = hash_mapping(payload)
    return payload
