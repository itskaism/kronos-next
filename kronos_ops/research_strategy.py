"""Past-only research signals; prices and distances retain source quote units.

``strategy`` is ``{name, parameters}``; names: trend, momentum, breakout,
mean_reversion, no_trade. Parameters: lookback/warmup_bars (20),
min_confidence (.55), min_edge_bps/cost_threshold_bps (0), sessions/regimes
(allow lists), require_context (True), require_confirmation (False),
factor_rules ([{name, min?, max?}]), stop_distance (optional price distance),
stop_atr_multiple (2), take_profit_multiple (2), max_holding_bars (12),
breakout_buffer_bps (0), zscore_threshold (1.5). Factors must have finite
``factor_<name>`` values and, when supplied, true ``factor_<name>_available``.
Risk limits are consumed by research_execution; an optional ``allow_short``
boolean is also enforced here. Forecasts are terminal price distributions,
not realized future observations. No forward fills or implicit shorts.
"""
from __future__ import annotations

import math
from numbers import Real

import numpy as np
import pandas as pd


def _number(value, name, *, minimum=0.0, strict=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be numeric")
    value = float(value)
    if not math.isfinite(value) or value < minimum or (strict and value == minimum):
        raise ValueError(f"{name} must be finite and {'greater than' if strict else 'at least'} {minimum}")
    return value


def _integer(value, name, minimum=1):
    number = _number(value, name, minimum=minimum)
    if not number.is_integer():
        raise ValueError(f"{name} must be an integer")
    return int(number)


def _timestamps(values, name):
    result = []
    for value in values:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp) or timestamp.tzinfo is None or timestamp.utcoffset().total_seconds() != 0:
            raise ValueError(f"{name} must contain UTC-aware timestamps")
        result.append(timestamp.tz_convert("UTC"))
    return pd.DatetimeIndex(result, tz="UTC")


def _validate_frame(frame):
    if not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.RangeIndex) or frame.index.start != 0 or frame.index.step != 1:
        raise ValueError("frame must have a zero-based RangeIndex")
    required = {"timestamps", "open", "high", "low", "close"}
    if not required.issubset(frame.columns):
        raise ValueError(f"frame missing columns: {sorted(required - set(frame.columns))}")
    times = _timestamps(frame["timestamps"], "timestamps")
    if not times.is_monotonic_increasing or times.has_duplicates:
        raise ValueError("timestamps must be strictly increasing")
    if any(isinstance(value, (bool, np.bool_)) for value in frame[["open", "high", "low", "close"]].to_numpy(dtype=object).flat):
        raise ValueError("OHLC cannot contain boolean prices")
    prices = frame[["open", "high", "low", "close"]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("OHLC must be positive finite unscaled prices")
    if len(prices) and ((prices[:, 1] < prices.max(axis=1)).any() or (prices[:, 2] > prices.min(axis=1)).any()):
        raise ValueError("OHLC bounds are inconsistent")
    return times


def _true(value):
    return isinstance(value, (bool, np.bool_)) and bool(value)


def generate_decisions(frame, forecasts, strategy, risk):
    """Return one explicit decision per close, executable only at next open."""
    times = _validate_frame(frame)
    if not isinstance(strategy, dict) or not isinstance(risk, dict):
        raise ValueError("strategy and risk must be mappings")
    name = strategy.get("name")
    p = strategy.get("parameters", {})
    if not isinstance(p, dict):
        raise ValueError("strategy parameters must be a mapping")
    accepted = {"lookback", "warmup_bars", "min_confidence", "min_edge_bps", "cost_threshold_bps", "sessions", "regimes", "require_context", "require_confirmation", "factor_rules", "stop_distance", "stop_atr_multiple", "take_profit_multiple", "max_holding_bars", "breakout_buffer_bps", "zscore_threshold"}
    if set(p) - accepted:
        raise ValueError(f"unknown strategy parameters: {sorted(set(p) - accepted)}")
    lookback = _integer(p.get("lookback", 20), "lookback", 2)
    warmup = _integer(p.get("warmup_bars", lookback), "warmup_bars")
    holding = _integer(p.get("max_holding_bars", 12), "max_holding_bars")
    confidence = _number(p.get("min_confidence", .55), "min_confidence", minimum=.5)
    if confidence > 1:
        raise ValueError("min_confidence cannot exceed 1")
    edge_threshold = _number(p.get("min_edge_bps", 0), "min_edge_bps") + _number(p.get("cost_threshold_bps", 0), "cost_threshold_bps")
    atr_multiple = _number(p.get("stop_atr_multiple", 2), "stop_atr_multiple", strict=True)
    take_multiple = _number(p.get("take_profit_multiple", 2), "take_profit_multiple", strict=True)
    stop_fixed = None if "stop_distance" not in p else _number(p["stop_distance"], "stop_distance", strict=True)
    buffer = _number(p.get("breakout_buffer_bps", 0), "breakout_buffer_bps") / 10000
    z_threshold = _number(p.get("zscore_threshold", 1.5), "zscore_threshold", strict=True)
    for key in ("require_context", "require_confirmation"):
        if key in p and not isinstance(p[key], bool):
            raise ValueError(f"{key} must be boolean")
    if "allow_short" in risk and not isinstance(risk["allow_short"], bool):
        raise ValueError("allow_short must be boolean")
    for key in ("sessions", "regimes"):
        if not isinstance(p.get(key, []), list) or any(not isinstance(x, str) for x in p.get(key, [])):
            raise ValueError(f"{key} must be a list of strings")
    rules = p.get("factor_rules", [])
    if not isinstance(rules, list):
        raise ValueError("factor_rules must be a list")
    for rule in rules:
        if not isinstance(rule, dict) or not isinstance(rule.get("name"), str) or not rule["name"] or set(rule) - {"name", "min", "max"}:
            raise ValueError("factor rule requires name and optional min/max")
        for key in ("min", "max"):
            if key in rule:
                _number(rule[key], f"factor {key}", minimum=-math.inf)
        if rule.get("min", -math.inf) > rule.get("max", math.inf):
            raise ValueError("factor min cannot exceed max")
    forecast_columns = {"origin", "target", "mean_close", "lower_close", "upper_close", "probability_up", "reference_close"}
    if not isinstance(forecasts, pd.DataFrame):
        raise ValueError("forecasts must be a DataFrame")
    by_origin = {}
    if len(forecasts):
        if not forecast_columns.issubset(forecasts.columns):
            raise ValueError("forecasts missing required columns")
        origins = _timestamps(forecasts["origin"], "origin")
        targets = _timestamps(forecasts["target"], "target")
        if origins.has_duplicates:
            raise ValueError("one forecast per origin is required")
        close_by_time = dict(zip(times, frame["close"]))
        for (_, row), origin, target in zip(forecasts.iterrows(), origins, targets):
            if origin not in close_by_time or target <= origin:
                raise ValueError("forecast origin must be in frame and target later than origin")
            for key in ("mean_close", "lower_close", "upper_close", "reference_close"):
                _number(row[key], key, strict=True)
            probability = _number(row["probability_up"], "probability_up")
            if probability > 1 or row["lower_close"] > row["upper_close"]:
                raise ValueError("invalid forecast interval or probability")
            if not math.isclose(float(row["reference_close"]), float(close_by_time[origin]), rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("forecast reference_close must match unscaled origin close")
            by_origin[origin] = row
    close = frame["close"].astype(float)
    previous = close.shift(1)
    true_range = pd.concat([frame["high"] - frame["low"], (frame["high"] - previous).abs(), (frame["low"] - previous).abs()], axis=1).max(axis=1)
    atr = true_range.rolling(lookback, min_periods=lookback).mean()
    prior_mean = close.shift(1).rolling(lookback, min_periods=lookback).mean()
    prior_std = close.shift(1).rolling(lookback, min_periods=lookback).std(ddof=0)
    prior_high = frame["high"].shift(1).rolling(lookback, min_periods=lookback).max()
    prior_low = frame["low"].shift(1).rolling(lookback, min_periods=lookback).min()
    rows = []
    for i, row in frame.iterrows():
        distance = stop_fixed if stop_fixed is not None else float(atr.iloc[i]) * atr_multiple
        valid_distance = math.isfinite(distance) and distance > 0
        out = {"timestamps": times[i], "target_position": 0, "reason": "no_signal", "stop_distance": distance if valid_distance else 0.0, "take_profit_distance": distance * take_multiple if valid_distance else 0.0, "max_holding_bars": holding}
        reason = None
        forecast = by_origin.get(times[i])
        if name not in {"trend", "momentum", "breakout", "mean_reversion", "no_trade"}:
            reason = "unknown_strategy"
        elif name == "no_trade":
            reason = "no_trade_strategy"
        elif i + 1 < max(warmup, lookback + 1) or not valid_distance:
            reason = "insufficient_history"
        elif _true(row.get("liquidity_veto", False)):
            reason = "liquidity_unavailable" if row.get("liquidity", "unknown") == "unknown" else "wide_spread"
        elif _true(row.get("session_transition_blackout", False)):
            reason = "session_transition"
        elif p.get("require_context", True) and not _true(row.get("context_ready", False)):
            reason = "no_context"
        elif _true(row.get("event_blackout", False)):
            reason = "event_blackout"
        elif p.get("sessions") and not set(str(row.get("sessions", "")).split("|")).intersection(p["sessions"]):
            reason = "session_filter"
        elif p.get("regimes") and row.get("regime") not in p["regimes"]:
            reason = "regime_filter"
        elif p.get("require_confirmation", False) and not _true(row.get("confirmation_ready", False)):
            reason = "confirmation_unavailable"
        else:
            for rule in rules:
                column = "factor_" + rule["name"]
                value = row.get(column)
                unavailable = not _true(row.get(column + "_available", True))
                unavailable = unavailable or _true(row.get(column + "_missing", False)) or _true(row.get(column + "_stale", False))
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(float(value)) or unavailable:
                    reason = "factor_unavailable"
                    break
                if not rule.get("min", -math.inf) <= value <= rule.get("max", math.inf):
                    reason = "factor_filter"
                    break
        if reason is None and forecast is None:
            reason = "no_forecast"
        if reason is None:
            price = float(row["close"])
            predicted = float(forecast["mean_close"]) - price
            direction = int(np.sign(predicted))
            probability = float(forecast["probability_up"])
            if direction == 0 or abs(predicted) / price * 10000 <= edge_threshold:
                reason = "insufficient_edge"
            elif (probability if direction > 0 else 1 - probability) < confidence:
                reason = "low_confidence"
            elif direction < 0 and not risk.get("allow_short", True):
                reason = "short_disabled"
            elif p.get("require_confirmation", False) and row.get("confirmation") != direction:
                reason = "confirmation_filter"
            else:
                momentum = price - float(close.iloc[i - lookback])
                trend = row.get("trend")
                if name == "trend" and (not isinstance(trend, Real) or not math.isfinite(float(trend))):
                    reason = "no_context"
                elif name in {"trend", "momentum"} and (direction * momentum <= 0 or (name == "trend" and direction * trend <= 0)):
                    reason = "trend_filter"
                elif name == "breakout" and not (price > prior_high.iloc[i] * (1 + buffer) if direction > 0 else price < prior_low.iloc[i] * (1 - buffer)):
                    reason = "no_breakout"
                elif name == "mean_reversion" and (prior_std.iloc[i] <= 0 or direction * (price - prior_mean.iloc[i]) / prior_std.iloc[i] > -z_threshold):
                    reason = "no_mean_reversion"
                else:
                    out["target_position"] = direction
                    reason = name + ("_long" if direction > 0 else "_short")
        out["reason"] = reason
        rows.append(out)
    return pd.DataFrame(rows, columns=["timestamps", "target_position", "reason", "stop_distance", "take_profit_distance", "max_holding_bars"])
