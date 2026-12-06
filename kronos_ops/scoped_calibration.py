"""Frozen empirical residual calibration with explicit market, horizon and time scopes.

These intervals are descriptive empirical intervals, not coverage guarantees.
The legacy calibration API in ``evaluation`` remains unchanged.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
import re

import numpy as np
import pandas as pd

from .config_hash import hash_mapping
from .data_contract import parse_research_timestamps, require_same_clock
from .evaluation import _finite_mean

SCOPE_COLUMNS = ("instrument_id", "timeframe", "horizon")
IDENTITY_FIELDS = ("model_hash", "tokenizer_hash", "preprocessing_hash", "data_contract_hash")
MAX_ROWS = 100_000
MAX_SCOPES = 256


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _identity(provenance, scaled):
    if not isinstance(provenance, Mapping):
        raise ValueError("provenance must be a mapping of SHA-256 identities")
    required = IDENTITY_FIELDS + (("scale_hash",) if scaled else ())
    if set(provenance) != set(required):
        raise ValueError(f"provenance requires exactly {required}")
    if any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
           for value in provenance.values()):
        raise ValueError("provenance values must be SHA-256 digests")
    return dict(provenance)


def _rows(frame, price_col, *, scale_col=None, labels=False):
    if not isinstance(frame, pd.DataFrame) or not 0 < len(frame) <= MAX_ROWS or not frame.columns.is_unique:
        raise ValueError(f"frame must have unique columns and between 1 and {MAX_ROWS} rows")
    required = (*SCOPE_COLUMNS, "origin_timestamp", "timestamps", price_col)
    if labels:
        required += ("available_at",)
    if scale_col is not None:
        required += (scale_col, "scale_available_at")
    if any(column not in frame for column in required):
        raise ValueError(f"frame requires columns {required}")
    origins = parse_research_timestamps(frame["origin_timestamp"])
    targets = parse_research_timestamps(frame["timestamps"])
    require_same_clock(origins, targets)
    if (targets <= origins).any():
        raise ValueError("targets must follow their forecast origins")
    scopes = []
    for instrument, timeframe, horizon in frame[list(SCOPE_COLUMNS)].itertuples(index=False, name=None):
        if any(not isinstance(value, str) or not value.strip() for value in (instrument, timeframe)):
            raise ValueError("instrument_id and timeframe must be nonempty strings")
        scopes.append((instrument, timeframe, _positive_int(horizon, "horizon")))
    if len(set(scopes)) > MAX_SCOPES:
        raise ValueError(f"a calibration request supports at most {MAX_SCOPES} scopes")
    keys = [(*scope, origin.isoformat(), target.isoformat())
            for scope, origin, target in zip(scopes, origins, targets)]
    if len(set(keys)) != len(keys):
        raise ValueError("scoped origin/target identities must be unique")
    if len({key[:-1] for key in keys}) != len(keys):
        raise ValueError("calibration requires one target per scoped origin")
    prices = pd.to_numeric(frame[price_col], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(prices).all():
        raise ValueError("prices must be finite numeric values")
    scales = np.ones(len(frame), dtype=float)
    if scale_col is not None:
        scales = pd.to_numeric(frame[scale_col], errors="coerce").to_numpy(dtype=float)
        available = parse_research_timestamps(frame["scale_available_at"])
        require_same_clock(origins, available)
        if not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("volatility scales must be finite and positive, in target price units")
        if (available > origins).any():
            raise ValueError("scale leakage: scale is unavailable at the forecast origin")
    availability = None
    if labels:
        availability = parse_research_timestamps(frame["available_at"])
        require_same_clock(targets, availability)
        if (availability < targets).any():
            raise ValueError("label availability cannot precede its target timestamp")
    return keys, scopes, origins, prices, scales, availability


def fit_scoped_calibration(predicted, actual, *, calibration_origins, calibration_end,
                           provenance, price_col="close", scale_col=None, min_samples=20):
    """Fit each instrument/timeframe/horizon using labels mature at the cutoff.

    ``actual.available_at`` declares when each label was observable. Optional
    scales must be known at the origin and have price units; they are not fit
    here. ``scale_hash`` identifies the frozen scale estimator/configuration.
    ``calibration_origins`` must equal the sorted distinct observed origins.
    """
    min_samples = _positive_int(min_samples, "min_samples")
    identity = _identity(provenance, scale_col is not None)
    keys, scopes, origins, point, scales, _ = _rows(predicted, price_col, scale_col=scale_col)
    actual_keys, _, _, truth, _, availability = _rows(actual, price_col, labels=True)
    if keys != actual_keys:
        raise ValueError("predicted and actual scoped identities or order differ")
    boundary = parse_research_timestamps([calibration_end])[0]
    require_same_clock(origins, availability, [boundary])
    if (availability > boundary).any():
        raise ValueError("calibration contamination: labels are not mature at calibration_end")
    declared = parse_research_timestamps(calibration_origins)
    require_same_clock(origins, declared)
    if list(declared) != sorted(set(origins)):
        raise ValueError("calibration_origins must equal the complete ordered origin cohort")
    with np.errstate(over="ignore", invalid="ignore"):
        residuals = (truth - point) / scales
    if not np.isfinite(residuals).all():
        raise ValueError("calibration residuals exceed finite numeric range")
    groups = []
    for scope in sorted(set(scopes)):
        values = residuals[[item == scope for item in scopes]]
        if len(values) < min_samples:
            raise ValueError(f"insufficient calibration samples for scope {scope}: {len(values)} < {min_samples}")
        groups.append({"scope": dict(zip(SCOPE_COLUMNS, scope)), "rows": len(values),
                       "residuals": np.sort(values).tolist()})
    payload = {
        "schema_version": 1, "method": "scoped_residual_empirical", "fit_region": "calibration_only",
        "price_col": price_col, "scale_col": scale_col, "provenance": identity,
        "calibration_end": boundary.isoformat(), "min_samples": min_samples,
        "calibration_origins": [origin.isoformat() for origin in declared], "scopes": groups,
        "fit_hash": hash_mapping({"keys": keys, "point": point.tolist(), "truth": truth.tolist(),
                                  "scales": scales.tolist(), "available_at": [ts.isoformat() for ts in availability]}),
        "limitations": ["Empirical residual quantiles do not guarantee future coverage.",
                        "Availability and identity declarations must reflect the source data."],
    }
    return {**payload, "calibration_hash": hash_mapping(payload)}


def _validated(calibration, provenance):
    if not isinstance(calibration, dict):
        raise ValueError("calibration must be a sealed mapping")
    payload = {key: value for key, value in calibration.items() if key != "calibration_hash"}
    if calibration.get("calibration_hash") != hash_mapping(payload):
        raise ValueError("calibration hash mismatch")
    if (calibration.get("schema_version") != 1 or calibration.get("method") != "scoped_residual_empirical"
            or calibration.get("fit_region") != "calibration_only"):
        raise ValueError("unsupported scoped calibration schema")
    if _identity(provenance, calibration["scale_col"] is not None) != calibration["provenance"]:
        raise ValueError("calibration provenance mismatch")
    groups = {}
    for group in calibration["scopes"]:
        scope = tuple(group["scope"][column] for column in SCOPE_COLUMNS)
        values = np.asarray(group["residuals"], dtype=float)
        if (scope in groups or values.ndim != 1 or len(values) != group["rows"]
                or not calibration["min_samples"] <= len(values) <= MAX_ROWS
                or not np.isfinite(values).all() or (np.diff(values) < 0).any()):
            raise ValueError("invalid calibration residual group")
        groups[scope] = values
    if not groups:
        raise ValueError("calibration requires residual groups")
    return groups


def _apply(predicted, calibration, provenance, interval_level):
    if isinstance(interval_level, bool) or not math.isfinite(interval_level) or not 0 < interval_level < 1:
        raise ValueError("interval_level must be between zero and one")
    groups = _validated(calibration, provenance)
    rows = _rows(predicted, calibration["price_col"], scale_col=calibration["scale_col"])
    keys, scopes, origins, point, scales, _ = rows
    boundary = parse_research_timestamps([calibration["calibration_end"]])[0]
    require_same_clock(origins, [boundary])
    if (origins <= boundary).any():
        raise ValueError("evaluation origins must be after calibration_end")
    if any(scope not in groups for scope in scopes):
        raise ValueError("no calibration for requested instrument/timeframe/horizon scope")
    alpha = 1 - interval_level
    offsets = {scope: np.quantile(values, [alpha / 2, 1 - alpha / 2]) for scope, values in groups.items()}
    with np.errstate(over="ignore", invalid="ignore"):
        endpoints = np.asarray([point[i] + scales[i] * offsets[scope] for i, scope in enumerate(scopes)])
    if not np.isfinite(endpoints).all():
        raise ValueError("calibrated interval endpoints exceed finite numeric range")
    result = predicted[[*SCOPE_COLUMNS, "origin_timestamp", "timestamps"]].reset_index(drop=True).copy()
    result["lower"], result["upper"] = endpoints[:, 0], endpoints[:, 1]
    result.attrs.update(calibration_hash=calibration["calibration_hash"], interval_level=interval_level,
                        calibration="scoped_residual_empirical")
    return result, rows, groups


def apply_scoped_calibration(predicted, calibration, *, provenance, interval_level=0.9):
    """Apply a frozen scope only to later origins with matching provenance."""
    return _apply(predicted, calibration, provenance, interval_level)[0]


def score_scoped_calibration(predicted, actual, calibration, *, provenance, interval_level=0.9):
    """Score intervals and their residual distribution, without allocating N by M samples.

    CRPS uses the finite empirical distribution; interval score and pinball
    losses use the central interval's two quantiles. Aggregation weights rows.
    """
    intervals, rows, groups = _apply(predicted, calibration, provenance, interval_level)
    keys, scopes, _, point, scales, _ = rows
    actual_keys, _, _, truth, _, _ = _rows(actual, calibration["price_col"], labels=True)
    if keys != actual_keys:
        raise ValueError("predicted and actual scoped identities or order differ")
    alpha = 1 - interval_level
    lower, upper = intervals["lower"].to_numpy(), intervals["upper"].to_numpy()
    with np.errstate(over="ignore", invalid="ignore"):
        width = upper - lower
        score = width + 2 / alpha * (np.maximum(lower - truth, 0) + np.maximum(truth - upper, 0))
        low_error, high_error = truth - lower, truth - upper
        low_pinball = np.maximum(alpha / 2 * low_error, (alpha / 2 - 1) * low_error)
        high_pinball = np.maximum((1 - alpha / 2) * high_error, -alpha / 2 * high_error)
        crps = np.empty(len(keys))
        for scope, residuals in groups.items():
            mask = np.asarray([item == scope for item in scopes])
            if not mask.any():
                continue
            count = len(residuals)
            z = (truth[mask] - point[mask]) / scales[mask]
            positions = np.searchsorted(residuals, z)
            prefix = np.r_[0.0, np.cumsum(residuals)]
            absolute = ((2 * positions - count) * z + prefix[-1] - 2 * prefix[positions]) / count
            pair_half = np.sum((2 * np.arange(1, count + 1) - count - 1) * residuals) / count**2
            crps[mask] = scales[mask] * (absolute - pair_half)
    scores = {"crps": crps, "interval_score": score, "sharpness": width,
              "lower_pinball": low_pinball, "upper_pinball": high_pinball,
              "coverage": ((truth >= lower) & (truth <= upper)).astype(float)}
    if any(not np.isfinite(values).all() for values in scores.values()):
        raise ValueError("calibration scores exceed finite numeric range")
    by_scope = []
    for scope in sorted(set(scopes)):
        mask = np.asarray([item == scope for item in scopes])
        by_scope.append({"scope": dict(zip(SCOPE_COLUMNS, scope)), "rows": int(mask.sum()),
                         **{name: _finite_mean(values[mask]) for name, values in scores.items()}})
    payload = {"schema_version": 1, "calibration_hash": calibration["calibration_hash"],
               "pair_hash": hash_mapping({"keys": keys}), "interval_level": interval_level,
               "crps_convention": "finite_empirical", "rows": len(keys), "scopes": by_scope,
               "aggregate": {name: _finite_mean(values) for name, values in scores.items()},
               "coverage_guarantee": False}
    return {**payload, "result_hash": hash_mapping(payload)}
