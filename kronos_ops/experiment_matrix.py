"""Explicit local XAUUSD experiment matrix and frozen-holdout CLI.

Planning does not train. Development runs share each model forecast across
strategies. The holdout command consumes a completed, immutable development
report and its final-fold checkpoints; it never reranks candidates or refits.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import copy
from datetime import datetime, timezone
import itertools
from importlib.metadata import version
from importlib.util import find_spec
import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from finetune.utils.exact_resume import file_digest

from .config_hash import hash_mapping, load_config_document
from .local_io import (
    atomic_create_text, parse_json_strict, read_regular_text_nofollow,
    release_created_files, serialize_json_strict,
)

TIMEFRAMES = {"M5": 5, "M15": 15, "H1": 60, "H4": 240}
MODES = {"pretrained", "lora", "full"}
STRATEGIES = {"trend", "momentum", "breakout", "mean_reversion", "no_trade"}


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _local_path(value, base, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} requires a local path")
    expanded = os.path.expandvars(os.path.expanduser(value))
    if "$" in expanded or "://" in expanded:
        raise ValueError(f"{name} contains an unresolved variable or remote URI")
    path = Path(expanded)
    return str(Path(os.path.abspath(path if path.is_absolute() else base / path)))


def load_study_config(path):
    """Load the complete finite design; resolve only explicitly local paths."""
    source = Path(path).absolute()
    config = load_config_document(source)
    if not isinstance(config, dict):
        raise ValueError("study configuration must be a mapping")
    config = copy.deepcopy(config)
    required = {
        "schema_version", "study_id", "data", "timeframes", "modes", "seeds",
        "strategies", "context", "splits", "training", "model_paths",
        "forecast", "execution", "risk", "selection",
    }
    missing = required - config.keys()
    if missing:
        raise ValueError(f"missing study configuration fields: {sorted(missing)}")
    unknown = config.keys() - required - {"factor_sources", "max_model_runs"}
    if unknown:
        raise ValueError(f"unknown study configuration fields: {sorted(unknown)}")
    if config["schema_version"] != 1 or type(config["schema_version"]) is not int:
        raise ValueError("study schema_version must be 1")
    if not isinstance(config["study_id"], str) or not config["study_id"].strip():
        raise ValueError("study_id must be nonempty")
    for key in ("data", "context", "splits", "training", "model_paths", "forecast", "execution", "risk", "selection"):
        if not isinstance(config[key], dict):
            raise ValueError(f"{key} must be a mapping")
    data = config["data"]
    data["path"] = _local_path(data.get("path"), source.parent, "data.path")
    if not isinstance(data.get("contract"), dict) or not data.get("as_of"):
        raise ValueError("data requires contract and an explicit as_of timestamp")
    if not isinstance(data.get("synthetic"), bool):
        raise ValueError("data.synthetic must explicitly distinguish fixtures from market data")
    if not isinstance(config["timeframes"], dict) or not config["timeframes"]:
        raise ValueError("timeframes must map M5/M15/H1/H4 to nonempty horizon lists")
    for timeframe, horizons in config["timeframes"].items():
        if timeframe not in TIMEFRAMES or not isinstance(horizons, list) or not horizons:
            raise ValueError("unsupported timeframe or empty horizon list")
        for horizon in horizons:
            _integer(horizon, f"{timeframe} horizon")
        if len(set(horizons)) != len(horizons):
            raise ValueError("duplicate horizons are not independent trials")
    for key, allowed in (("modes", MODES), ("seeds", None)):
        values = config[key]
        if not isinstance(values, list) or not values:
            raise ValueError(f"{key} must be a nonempty list")
        if key == "seeds":
            for seed in values:
                _integer(seed, "seed", 0)
        elif any(value not in allowed for value in values):
            raise ValueError("modes must be pretrained, lora, or full")
        if len(set(values)) != len(values):
            raise ValueError(f"duplicate {key} are not independent trials")
    if not isinstance(config["strategies"], list) or not config["strategies"]:
        raise ValueError("strategies must be a nonempty list")
    strategy_ids = []
    for strategy in config["strategies"]:
        if not isinstance(strategy, dict) or strategy.get("name") not in STRATEGIES:
            raise ValueError("unsupported strategy")
        if set(strategy) - {"name", "parameters", "parameters_by_timeframe"} or not isinstance(strategy.get("parameters", {}), dict):
            raise ValueError("strategy accepts name, parameters, and parameters_by_timeframe")
        overrides = strategy.get("parameters_by_timeframe", {})
        if not isinstance(overrides, dict) or set(overrides) - set(config["timeframes"]) or any(not isinstance(value, dict) for value in overrides.values()):
            raise ValueError("strategy overrides must map requested timeframes to parameter mappings")
        strategy.setdefault("parameters", {})
        strategy_ids.append(hash_mapping(strategy))
    if len(set(strategy_ids)) != len(strategy_ids):
        raise ValueError("duplicate strategies are not independent trials")
    for name in ("tokenizer", "predictor"):
        config["model_paths"][name] = _local_path(config["model_paths"].get(name), source.parent, f"model_paths.{name}")
    sources = config.setdefault("factor_sources", [])
    if not isinstance(sources, list):
        raise ValueError("factor_sources must be a list")
    for item in sources:
        if not isinstance(item, dict):
            raise ValueError("factor source must be a mapping")
        item["path"] = _local_path(item.get("path"), source.parent, "factor source path")
    _integer(config["training"].get("lookback"), "training.lookback")
    if not str(config["training"].get("device", "cuda:0")).startswith("cuda"):
        raise ValueError("research training and inference require CUDA")
    _integer(config["forecast"].get("sample_count"), "forecast.sample_count", 2)
    if set(config["forecast"]) - {"sample_count", "interval_level", "origin_stride", "drift_window"}:
        raise ValueError("unknown forecast setting")
    _integer(config["forecast"].get("origin_stride", 1), "forecast.origin_stride")
    level = config["forecast"].get("interval_level", 0.9)
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0 < level < 1:
        raise ValueError("forecast.interval_level must be in (0,1)")
    if "max_model_runs" in config:
        _integer(config["max_model_runs"], "max_model_runs")
    # Reject NaN/Infinity and non-JSON YAML objects before any file creation.
    serialize_json_strict(config)
    return config


def _split_policy(config, timeframe):
    value = copy.deepcopy(config["splits"])
    overrides = value.pop("by_timeframe", {})
    if not isinstance(overrides, dict) or set(overrides) - set(config["timeframes"]):
        raise ValueError("split overrides must name requested timeframes")
    value.update(overrides.get(timeframe, {}))
    maximum = value.pop("max_folds", None)
    if maximum is not None:
        _integer(maximum, "splits.max_folds")
    return value, maximum


def _implementation_identity():
    modules = [
        "kronos_ops." + name for name in (
            "experiment_matrix", "research_data", "research_strategy", "research_execution",
            "research_evaluation", "research_training", "research_reports", "config_hash",
            "data_contract", "evaluation", "walk_forward", "local_io",
        )
    ] + [
        "model.kronos", "model.module", "model.forecast",
        "finetune_csv.preprocessing", "finetune_csv.config_loader",
        "finetune_csv.finetune_base_model", "finetune_csv.finetune_tokenizer",
        "finetune.utils.adapters", "finetune.utils.exact_resume", "finetune.utils.training_utils",
    ]
    # Installed module files may be hardlinked by uv; they are not input artifacts.
    return {"source_sha256": {name: file_digest(find_spec(name).origin) for name in modules},
            "python": sys.version, "dependencies": {name: version(name) for name in ("torch", "numpy", "pandas")}}


def prepare_study(config):
    """Prepare causal data and hash a finite, executable design without CUDA."""
    from .research_data import prepare_research_data
    from .research_evaluation import plan_research_folds
    from .research_training import inspect_research_checkpoints, plan_training_partition

    prepared = prepare_research_data(
        config["data"]["path"], config["data"]["contract"], list(config["timeframes"]),
        as_of=config["data"]["as_of"], context=config["context"],
        factor_sources=config["factor_sources"],
    )
    checkpoint_identity = inspect_research_checkpoints(config["model_paths"])
    scopes = []
    variants = []
    for timeframe, horizons in config["timeframes"].items():
        frame = prepared["frames"][timeframe]
        resolved = [_strategy_for_timeframe(strategy, timeframe) for strategy in config["strategies"]]
        if len({hash_mapping(strategy) for strategy in resolved}) != len(resolved):
            raise ValueError("timeframe overrides create duplicate strategy trials")
        empty = pd.DataFrame(columns=["origin", "target", "mean_close", "lower_close", "upper_close", "probability_up", "reference_close"])
        for strategy in resolved:
            _simulate(frame.iloc[:2].copy(), empty, list(range(min(2, len(frame)))), strategy, config, timeframe)
        policy, maximum = _split_policy(config, timeframe)
        for horizon in horizons:
            plan = plan_research_folds(frame, policy, horizon)
            folds = plan["folds"]
            available = len(folds)
            if maximum is not None:
                folds = folds[-maximum:]
            if not folds:
                raise ValueError(f"no eligible folds for {timeframe}/{horizon}")
            folds = copy.deepcopy(folds)
            for number, fold in enumerate(folds):
                fold["source_fold"] = fold["fold"]
                fold["fold"] = number
                fold["fold_hash"] = hash_mapping({key: value for key, value in fold.items() if key != "fold_hash"})
            plan["folds"] = folds
            plan["scheduled_fold_count"] = available
            plan["selected_fold_policy"] = "all" if maximum is None else "latest_explicit_max_folds"
            from .research_evaluation import summarize_fold_coverage
            plan["validation_coverage"] = summarize_fold_coverage(folds)
            plan["plan_hash"] = hash_mapping({key: value for key, value in plan.items() if key != "plan_hash"})
            scopes.append({"timeframe": timeframe, "horizon": horizon, "plan": plan})
            for mode, seed in itertools.product(config["modes"], config["seeds"]):
                variant = {"timeframe": timeframe, "horizon": horizon, "mode": mode, "seed": seed}
                variant["id"] = hash_mapping(variant)
                for fold in folds:
                    plan_training_partition(frame, fold, variant, config["training"])
                variants.append(variant)
    model_runs = sum(len(scope["plan"]["folds"]) for scope in scopes) * len(config["modes"]) * len(config["seeds"])
    if model_runs > config.get("max_model_runs", model_runs):
        raise ValueError(f"design schedules {model_runs} model-fold runs, exceeding max_model_runs")
    plan = {
        "schema_version": 1, "study_id": config["study_id"], "config": config,
        "data_manifest": prepared["manifest"], "checkpoint_identity": checkpoint_identity,
        "implementation_identity": _implementation_identity(),
        "scopes": scopes, "variants": variants, "model_fold_runs": model_runs,
        "trial_count": len(variants) * len(config["strategies"]),
        "forecast_reuse": "one model-fold forecast shared by all strategy configurations",
        "holdout_policy": "sealed_until_frozen_validation_selection; final_fold_checkpoint_no_refit",
    }
    plan["study_hash"] = hash_mapping(plan)
    return plan, prepared


def _write_json(path, payload):
    token = atomic_create_text(Path(path), serialize_json_strict(payload, indent=2) + "\n")
    release_created_files([token])


def _read_json(path):
    text = read_regular_text_nofollow(Path(path))
    if text is None:
        raise FileNotFoundError(path)
    value = parse_json_strict(text, label="research artifact")
    if not isinstance(value, dict):
        raise ValueError("research artifact must be a mapping")
    return value


def _origins(frame, indices, config):
    first = max(config["training"]["lookback"] - 1, config["forecast"].get("drift_window", 20))
    eligible = [index for index in indices if index >= first]
    origins = eligible[::config["forecast"].get("origin_stride", 1)]
    if not origins:
        raise ValueError("evaluation region has no complete lookback/horizon origins")
    return origins


def _actual(frame, predictions):
    values = frame.set_index("timestamps")["close"]
    targets = pd.DatetimeIndex(predictions["target"])
    return pd.DataFrame({
        "origin": predictions["origin"].to_numpy(), "target": predictions["target"].to_numpy(),
        "close": values.loc[targets].to_numpy(dtype=float),
    })


def _json_records(frame):
    return [{key: value.isoformat() if isinstance(value, (pd.Timestamp, datetime)) else value
             for key, value in row.items()} for row in frame.to_dict("records")]


def _gpu_summary(records, shared_id):
    measured = [item for item in records if item.get("measured", True) and item.get("elapsed_seconds") is not None]
    return {
        "shared_compute_id": shared_id, "measured": bool(measured),
        "elapsed_seconds": sum(item["elapsed_seconds"] for item in measured) if measured else None,
        "peak_allocated_bytes": max((item.get("peak_allocated_bytes") or 0 for item in measured), default=None),
        "peak_reserved_bytes": max((item.get("peak_reserved_bytes") or 0 for item in measured), default=None),
        "devices": sorted({str(item.get("device")) for item in measured}),
        "measurements": records,
    }


def _metric_means(folds, key):
    names = {name for fold in folds for name, value in fold.get(key, {}).items()
             if type(value) in (int, float) and math.isfinite(value)}
    return {name: float(np.mean([fold[key][name] for fold in folds if type(fold.get(key, {}).get(name)) in (int, float)]))
            for name in sorted(names)}


def _trade_groups(frame, trades, field):
    tags = frame.set_index("timestamps")[field]
    groups = {}
    for trade in trades:
        stamp = pd.Timestamp(trade["decision_time"])
        if stamp not in tags.index:
            raise ValueError("trade decision does not belong to evaluation context")
        label = str(tags.loc[stamp])
        labels = label.split("|") if field == "sessions" and label else [label or "outside_sessions"]
        for name in labels:
            item = groups.setdefault(name, {"trade_count": 0, "net_pnl": 0.0, "wins": 0})
            item["trade_count"] += 1
            item["net_pnl"] += float(trade["net_pnl"])
            item["wins"] += int(trade["net_pnl"] > 0)
    for item in groups.values():
        item["win_rate"] = item.pop("wins") / item["trade_count"]
    return groups


def _simulate(frame, predictions, region, strategy, config, timeframe):
    from .research_strategy import generate_decisions
    from .research_execution import simulate_strategy

    if not region:
        raise ValueError("simulation region must contain completed bars")
    parameters = strategy.get("parameters", {})
    past = max(int(parameters.get("lookback", 20)) + 1, int(parameters.get("warmup_bars", parameters.get("lookback", 20))))
    start = max(0, region[0] - past)
    history = frame.iloc[start:region[-1] + 1].reset_index(drop=True)
    local_region = [index - start for index in region]
    decisions = generate_decisions(history, predictions, strategy, config["risk"])
    execution = {**config["execution"], "bar_interval_minutes": TIMEFRAMES[timeframe]}
    if execution["source_quote_basis"] != config["data"]["contract"]["quote_convention"]:
        raise ValueError("execution quote basis differs from the documented source")
    result = simulate_strategy(
        history.iloc[local_region].reset_index(drop=True), decisions.iloc[local_region].reset_index(drop=True),
        execution, config["risk"],
    )
    result["regime_metrics"] = _trade_groups(history, result["trades"], "regime")
    result["session_metrics"] = _trade_groups(history, result["trades"], "sessions")
    return result


def _calibrated_predictions(predictions, calibration, level):
    from .evaluation import calibrated_intervals

    canonical = predictions.rename(columns={"origin": "origin_timestamp", "target": "timestamps", "mean_close": "close"})
    intervals = calibrated_intervals(canonical, calibration, interval_level=level)
    result = predictions.copy()
    result["lower_close"] = intervals["lower"].to_numpy()
    result["upper_close"] = intervals["upper"].to_numpy()
    residuals = np.asarray(calibration["residuals"], dtype=float)
    result["probability_up"] = (
        result["mean_close"].to_numpy()[:, None] + residuals[None, :]
        > result["reference_close"].to_numpy()[:, None]
    ).mean(axis=1)
    return result


def _evaluate_predictions(frame, predictions, samples, calibration, config):
    from .research_evaluation import score_forecasts, score_calibrated_forecasts

    predictions = predictions.copy()
    level = config["forecast"].get("interval_level", 0.9)
    predictions.attrs["interval_level"] = level
    lower, upper = np.quantile(samples, [(1 - level) / 2, (1 + level) / 2], axis=1)
    predictions["lower_close"], predictions["upper_close"] = lower, upper
    actual = _actual(frame, predictions)
    scores = score_forecasts(predictions, actual, samples=samples)
    calibrated = score_calibrated_forecasts(
        predictions, actual, calibration=calibration,
        interval_level=config["forecast"].get("interval_level", 0.9),
    )
    scores["calibrated"] = calibrated
    adjusted = _calibrated_predictions(predictions, calibration, config["forecast"].get("interval_level", 0.9))
    return scores, adjusted


def _fit_calibration(frame, predictions):
    from .research_evaluation import fit_research_calibration

    return fit_research_calibration(
        predictions, _actual(frame, predictions),
        calibration_origins=[pd.Timestamp(value).isoformat() for value in predictions["origin"]],
        calibration_end=pd.Timestamp(predictions["target"].max()).isoformat(),
    )


def _strategy_for_timeframe(strategy, timeframe):
    return {"name": strategy["name"], "parameters": {
        **strategy.get("parameters", {}), **strategy.get("parameters_by_timeframe", {}).get(timeframe, {}),
    }}


def _trial(variant, strategy):
    value = {**variant, "strategy": strategy["name"], "parameters": strategy["parameters"]}
    value["id"] = hash_mapping(value)
    value.update(status="complete", folds=[], aggregate={}, gpu={}, errors=[])
    return value


def _scope(plan, variant):
    return next(scope["plan"] for scope in plan["scopes"]
                if (scope["timeframe"], scope["horizon"]) == (variant["timeframe"], variant["horizon"]))


def _selection(trials, config, plan):
    from .research_evaluation import select_research_trials

    policy = {**config["selection"], "expected_seeds": config["seeds"],
              "expected_folds_by_scope": {
                  f"{scope['timeframe']}:{scope['horizon']}": [fold["fold"] for fold in scope["plan"]["folds"]]
                  for scope in plan["scopes"]
              }}
    return select_research_trials(trials, policy)


def _check_forecast_identity(forecast, expected):
    if forecast.get("metadata", {}).get("checkpoint_identity") != expected:
        raise ValueError("forecast checkpoint identity differs from the frozen fold checkpoint")


def run_study(config, output_dir):
    """Run the complete declared development matrix, leaving holdout sealed."""
    from .research_evaluation import generate_baseline_forecasts
    from .research_training import run_research_training, forecast_research_origins, inspect_research_checkpoints
    from .research_reports import write_research_report

    plan, prepared = prepare_study(config)
    root = Path(output_dir).absolute()
    if root.exists():
        raise FileExistsError("study output directory must be absent; runs never overwrite evidence")
    _write_json(root / "plan.json", plan)
    trials, artifacts, measurements = [], {}, []
    for variant in plan["variants"]:
        frame = prepared["frames"][variant["timeframe"]]
        strategies = [_strategy_for_timeframe(strategy, variant["timeframe"]) for strategy in config["strategies"]]
        variant_trials = [_trial(variant, strategy) for strategy in strategies]
        variant_gpu = []
        for fold in _scope(plan, variant)["folds"]:
            folder = root / "models" / variant["id"] / str(fold["fold"])
            try:
                gpu = []
                if inspect_research_checkpoints(config["model_paths"]) != plan["checkpoint_identity"]:
                    raise ValueError("source checkpoint changed after study planning")
                trained = run_research_training(
                    frame, prepared["contracts"][variant["timeframe"]], fold, variant,
                    config["model_paths"], config["training"], folder,
                )
                gpu.append(trained["gpu"])
                variant_gpu.append(trained["gpu"])
                measurements.append(trained["gpu"])
                if trained["training_manifest"]["source_checkpoint_identity"] != plan["checkpoint_identity"]:
                    raise ValueError("training source checkpoint differs from the frozen plan")
                model_paths = {"tokenizer": trained["tokenizer_path"], "predictor": trained["predictor_path"]}
                forecasts = {}
                for phase in ("calibration", "validation"):
                    forecasts[phase] = forecast_research_origins(
                        frame, _origins(frame, fold[f"{phase}_indices"], config), variant["horizon"], model_paths,
                        lookback=config["training"]["lookback"], sample_count=config["forecast"]["sample_count"],
                        seed=variant["seed"], device=config["training"].get("device", "cuda:0"),
                    )
                    gpu.append(forecasts[phase]["gpu"])
                    variant_gpu.append(forecasts[phase]["gpu"])
                    measurements.append(forecasts[phase]["gpu"])
                    _check_forecast_identity(forecasts[phase], trained["checkpoint_identity"])
                calibration = _fit_calibration(frame, forecasts["calibration"]["predictions"])
                predictions = forecasts["validation"]["predictions"]
                scores, adjusted = _evaluate_predictions(frame, predictions, forecasts["validation"]["samples"], calibration, config)
                baseline_sets = {phase: generate_baseline_forecasts(
                    frame, item["predictions"], drift_window=config["forecast"].get("drift_window", 20)
                ) for phase, item in forecasts.items()}
                baseline_data = {}
                for name, baseline in baseline_sets["validation"].items():
                    baseline_cal = _fit_calibration(frame, baseline_sets["calibration"][name])
                    baseline_scores, baseline_adjusted = _evaluate_predictions(frame, baseline, baseline["mean_close"].to_numpy()[:, None], baseline_cal, config)
                    baseline_data[name] = {"scores": baseline_scores, "predictions": baseline_adjusted, "calibration": baseline_cal}
                fold_artifact = {
                    "model_paths": model_paths, "checkpoint_identity": trained["checkpoint_identity"],
                    "training_manifest": trained["training_manifest"], "calibration": calibration,
                    "baseline_calibrations": {name: item["calibration"] for name, item in baseline_data.items()},
                    "forecast_metrics": scores, "predictions": _json_records(adjusted),
                    "forecast_metadata": {phase: item["metadata"] for phase, item in forecasts.items()},
                    "gpu": gpu, "strategies": {},
                }
                for trial, strategy in zip(variant_trials, strategies):
                    simulation = _simulate(frame, adjusted, fold["validation_region_indices"], strategy, config, variant["timeframe"])
                    baselines = {}
                    for name, baseline in baseline_data.items():
                        simulation_baseline = _simulate(frame, baseline["predictions"], fold["validation_region_indices"], strategy, config, variant["timeframe"])
                        baselines[name] = {"forecast_metrics": baseline["scores"], "trading_metrics": simulation_baseline["metrics"]}
                    trial["folds"].append({
                        "fold": fold["fold"], "cohort_hash": scores["pair_hash"], "forecast_metrics": scores,
                        "trading_metrics": simulation["metrics"], "regime_metrics": simulation["regime_metrics"],
                        "session_metrics": simulation["session_metrics"], "decision_counts": simulation["decision_counts"],
                        "calibration": calibration, "baselines": baselines,
                    })
                    fold_artifact["strategies"][trial["id"]] = simulation
                fold_artifact["artifact_hash"] = hash_mapping(fold_artifact)
                _write_json(folder / "evaluation.json", fold_artifact)
                artifacts[f"{variant['id']}:{fold['fold']}"] = fold_artifact["artifact_hash"]
            except (ValueError, RuntimeError, OSError, KeyError) as exc:
                for trial in variant_trials:
                    trial["status"] = "failed"
                    trial["errors"].append(f"fold {fold['fold']}: {type(exc).__name__}: {exc}")
        for trial in variant_trials:
            trial["aggregate"] = {"forecast_metrics": _metric_means(trial["folds"], "forecast_metrics"),
                                  "trading_metrics": _metric_means(trial["folds"], "trading_metrics"),
                                  "aggregation": "unweighted_fold_mean_not_a_continuous_equity_curve"}
            trial["gpu"] = _gpu_summary(variant_gpu, variant["id"])
        trials.extend(variant_trials)
    if _implementation_identity() != plan["implementation_identity"]:
        raise RuntimeError("research implementation changed during the run; results cannot be sealed")
    report = {
        "schema_version": 1, "report_type": "xauusd_research", "study_id": config["study_id"],
        "created_at": datetime.now(timezone.utc).isoformat(), "study_hash": plan["study_hash"],
        "status": "complete" if all(trial["status"] == "complete" for trial in trials) else "incomplete",
        "data_manifest": prepared["manifest"], "synthetic": config["data"]["synthetic"], "trials": trials,
        "selection": _selection(trials, config, plan), "holdout": {"status": "sealed", "results": []},
        "artifacts": artifacts, "compute": _gpu_summary(measurements, plan["study_hash"]),
        "implementation_identity": plan["implementation_identity"],
        "validation_coverage": [{"timeframe": scope["timeframe"], "horizon": scope["horizon"],
                                 **scope["plan"]["validation_coverage"]} for scope in plan["scopes"]],
        "limitations": [
            "Synthetic fixture results are not market evidence." if config["data"]["synthetic"] else "Data rights are caller-declared; this software does not grant a market-data license.",
            "Validation selection over multiple candidates is exploratory, not proof of alpha or statistical significance.",
            "Final holdout uses the selected final-fold checkpoint and frozen calibration, without refitting.",
            "OHLC simulation cannot reconstruct order-book depth or intrabar ordering; assumptions are recorded per simulation.",
            "Session groups can overlap and must not be summed; GPU work is shared across strategies and counted once in compute.",
        ],
    }
    return write_research_report(report, root / "reports")


def evaluate_holdout(run_dir, report_hash):
    """Evaluate only frozen winners against the unchanged sealed input corpus."""
    from .research_reports import load_research_report, write_research_report
    from .research_training import inspect_research_checkpoints, forecast_research_origins
    from .research_evaluation import generate_baseline_forecasts

    root = Path(run_dir).absolute()
    previous = load_research_report(root / "reports", report_hash)
    if previous["status"] != "complete" or previous["holdout"]["status"] != "sealed":
        raise ValueError("holdout requires a complete, sealed development report")
    stored_plan = _read_json(root / "plan.json")
    plan, prepared = prepare_study(stored_plan["config"])
    if plan != stored_plan or plan["study_hash"] != previous["study_hash"]:
        raise ValueError("study input/config/checkpoint identity changed after validation selection")
    config = plan["config"]
    if _selection(previous["trials"], config, plan) != previous["selection"]:
        raise ValueError("frozen selection does not match the original validation evidence")
    marker = root / f"holdout-{report_hash}.json"
    if marker.exists():
        raise FileExistsError("holdout was already evaluated or started for this development report")
    # Claim before the first label is scored; a failed attempt cannot silently be rerun.
    _write_json(marker, {"development_report_hash": report_hash, "selection_hash": previous["selection"]["selection_hash"],
                         "started_at": datetime.now(timezone.utc).isoformat()})
    selected = set(previous["selection"]["selected_trial_ids"])
    results, cache, measurements = [], {}, []
    for trial in previous["trials"]:
        if trial["id"] not in selected:
            continue
        variant = next(value for value in plan["variants"] if all(value[key] == trial[key] for key in ("timeframe", "horizon", "mode", "seed")))
        scope = _scope(plan, variant)
        frame = prepared["frames"][trial["timeframe"]]
        last_fold = scope["folds"][-1]
        artifact_key = f"{variant['id']}:{last_fold['fold']}"
        artifact = _read_json(root / "models" / variant["id"] / str(last_fold["fold"]) / "evaluation.json")
        claimed = artifact.pop("artifact_hash", None)
        if claimed != previous["artifacts"].get(artifact_key) or claimed != hash_mapping(artifact):
            raise ValueError("final-fold evaluation artifact changed after selection")
        if inspect_research_checkpoints(artifact["model_paths"]) != artifact["checkpoint_identity"]:
            raise ValueError("selected checkpoint changed after selection")
        if variant["id"] not in cache:
            forecast = forecast_research_origins(
                frame, _origins(frame, scope["holdout_indices"], config), trial["horizon"], artifact["model_paths"],
                lookback=config["training"]["lookback"], sample_count=config["forecast"]["sample_count"],
                seed=trial["seed"], device=config["training"].get("device", "cuda:0"),
            )
            measurements.append(forecast["gpu"])
            _check_forecast_identity(forecast, artifact["checkpoint_identity"])
            scores, adjusted = _evaluate_predictions(frame, forecast["predictions"], forecast["samples"], artifact["calibration"], config)
            cache[variant["id"]] = (forecast, scores, adjusted)
        forecast, scores, adjusted = cache[variant["id"]]
        strategy = {"name": trial["strategy"], "parameters": trial["parameters"]}
        simulation = _simulate(frame, adjusted, scope["holdout_region_indices"], strategy, config, trial["timeframe"])
        baselines = {}
        for name, baseline in generate_baseline_forecasts(frame, forecast["predictions"], drift_window=config["forecast"].get("drift_window", 20)).items():
            base_scores, base_adjusted = _evaluate_predictions(frame, baseline, baseline["mean_close"].to_numpy()[:, None], artifact["baseline_calibrations"][name], config)
            base_simulation = _simulate(frame, base_adjusted, scope["holdout_region_indices"], strategy, config, trial["timeframe"])
            baselines[name] = {"forecast_metrics": base_scores, "trading_metrics": base_simulation["metrics"]}
        result = {"trial_id": trial["id"], "timeframe": trial["timeframe"], "horizon": trial["horizon"],
                  "mode": trial["mode"], "seed": trial["seed"], "strategy": trial["strategy"],
                  "cohort_hash": scores["pair_hash"], "forecast_metrics": scores, "trading_metrics": simulation["metrics"],
                  "regime_metrics": simulation["regime_metrics"], "session_metrics": simulation["session_metrics"],
                  "decision_counts": simulation["decision_counts"], "baselines": baselines}
        results.append(result)
        _write_json(root / "holdout" / f"{trial['id']}.json", {"result": result, "simulation": simulation})
    report = {key: value for key, value in previous.items() if key != "report_hash"}
    report["created_at"] = datetime.now(timezone.utc).isoformat()
    report["development_report_hash"] = report_hash
    report["holdout"] = {"status": "evaluated" if results else "unavailable", "results": results,
                         "selection_hash": previous["selection"]["selection_hash"], "compute": _gpu_summary(measurements, plan["study_hash"]),
                         "reason": None if results else "No candidate satisfied the frozen validation policy."}
    return write_research_report(report, root / "reports")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True)
        if name == "run":
            command.add_argument("--output-dir", required=True)
    holdout = commands.add_parser("holdout")
    holdout.add_argument("--run-dir", required=True)
    holdout.add_argument("--report-hash", required=True)
    args = parser.parse_args(argv)
    try:
        with redirect_stdout(sys.stderr):
            if args.command == "plan":
                result, _ = prepare_study(load_study_config(args.config))
            elif args.command == "run":
                result = run_study(load_study_config(args.config), args.output_dir)
            else:
                result = evaluate_holdout(args.run_dir, args.report_hash)
        print(serialize_json_strict(result, indent=2))
        return 1 if result.get("status") == "incomplete" else 0
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"kronos-research: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
