from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config_hash import hash_mapping
from .data_contract import parse_research_timestamps, require_same_clock


def _as_numeric_series(frame: pd.DataFrame, column: str, name: str) -> pd.Series:
    if column not in frame.columns:
        raise ValueError(f"{name} is missing required column {column!r}")
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.isna().any():
        raise ValueError(f"{name} column {column!r} contains NaN or non-numeric values")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"{name} column {column!r} contains non-finite values")
    return values.astype(float).reset_index(drop=True)

def _finite_mean(values: np.ndarray) -> float:
    """Average finite scores without overflowing the intermediate row sum."""
    scale = float(np.max(np.abs(values)))
    result = float(np.mean(values / scale) * scale) if scale else 0.0
    if not math.isfinite(result):
        raise ValueError("aggregate score overflowed finite numeric range")
    return result


def _add_finite_offset(values: pd.Series, offset: float) -> pd.Series:
    """Reject unrepresentable interval endpoints before performing the addition."""
    if not math.isfinite(offset):
        raise ValueError("calibration interval offset must be finite")
    maximum = np.finfo(float).max
    if (offset > 0 and (values > maximum - offset).any()) or (offset < 0 and (values < -maximum - offset).any()):
        raise ValueError("calibration interval bounds exceed finite numeric range")
    result = values + offset
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("calibration interval bounds must be finite")
    return result


def paired_keys(frame: pd.DataFrame) -> list[tuple[str, str]]:
    """Require exact, ordered (forecast origin, target close) identities."""
    columns = ("origin_timestamp", "timestamps")
    if any(column not in frame for column in columns):
        raise ValueError("evaluation requires origin_timestamp and timestamps columns")
    parsed = []
    for column in columns:
        values = parse_research_timestamps(frame[column])
        parsed.append(values)
    require_same_clock(*parsed)
    if (parsed[1] <= parsed[0]).any():
        raise ValueError("target timestamps must be after forecast origins")
    keys = list(zip(*(values.map(lambda ts: ts.isoformat()) for values in parsed)))
    if len(set(keys)) != len(keys) or keys != sorted(keys):
        raise ValueError("origin/target pairs must be unique and chronologically ordered")
    return keys


def _require_pairs(predicted: pd.DataFrame, actual: pd.DataFrame) -> list[tuple[str, str]]:
    keys = paired_keys(predicted)
    if keys != paired_keys(actual):
        raise ValueError("predicted and actual origin/target identities or order differ")
    return keys



def compute_forecast_metrics(
    predicted: pd.DataFrame,
    actual: pd.DataFrame,
    *,
    price_col: str = "close",
) -> dict:
    """Compute point metrics only for exact paired forecast origin/target rows."""
    pred_close = _as_numeric_series(predicted, price_col, "predicted")
    actual_close = _as_numeric_series(actual, price_col, "actual")
    rows = len(pred_close)
    if rows == 0:
        raise ValueError("No overlapping rows to evaluate")
    keys = _require_pairs(predicted, actual)
    price_error = pred_close - actual_close

    metrics = {
        "rows": int(rows),
        "mae_price": float(np.mean(np.abs(price_error))),
        "rmse_price": float(math.sqrt(np.mean(np.square(price_error)))),
        "pair_hash": hash_mapping({"pairs": keys}),
    }

    same_origin = np.array([keys[i][0] == keys[i - 1][0] for i in range(1, rows)], dtype=bool)
    nonzero = (pred_close.to_numpy()[:-1] != 0) & (actual_close.to_numpy()[:-1] != 0)
    return_pairs = same_origin & nonzero
    metrics["return_rows"] = int(return_pairs.sum())
    metrics["undefined_return_rows"] = int((same_origin & ~nonzero).sum())
    if return_pairs.any():
        pred_returns = np.diff(pred_close.to_numpy())[return_pairs] / pred_close.to_numpy()[:-1][return_pairs]
        actual_returns = np.diff(actual_close.to_numpy())[return_pairs] / actual_close.to_numpy()[:-1][return_pairs]
        return_error = pred_returns - actual_returns
        metrics.update(
            {
                "mae_return": float(np.mean(np.abs(return_error))),
                "rmse_return": float(math.sqrt(np.mean(np.square(return_error)))),
                "directional_accuracy": float(
                    np.mean(np.sign(pred_returns) == np.sign(actual_returns))
                ),
            }
        )
    else:
        metrics.update(
            {
                "mae_return": None,
                "rmse_return": None,
                "directional_accuracy": None,
            }
        )
    if any(isinstance(value, float) and not math.isfinite(value) for value in metrics.values()):
        raise ValueError("forecast metrics overflowed finite numeric range")

    return metrics


def compute_ensemble_metrics(
    samples: np.ndarray,
    predicted: pd.DataFrame,
    actual: pd.DataFrame,
    *,
    price_col: str = "close",
    interval_level: float = 0.9,
) -> dict:
    """Score empirical predictive distributions; samples have shape [rows, members].

    CRPS uses the finite empirical distribution (denominator M², not the
    unbiased/fair-estimator M(M-1)). No distributional or alpha claim is made.
    """
    keys = _require_pairs(predicted, actual)
    values = np.asarray(samples, dtype=float)
    truth = _as_numeric_series(actual, price_col, "actual").to_numpy()
    if values.ndim != 2 or values.shape[0] != len(keys) or not values.shape[1] or not len(keys):
        raise ValueError("samples must have nonempty shape [paired rows, ensemble members]")
    if not np.isfinite(values).all():
        raise ValueError("ensemble samples must be finite")
    if not 0 < interval_level < 1:
        raise ValueError("interval_level must be between zero and one")
    members = values.shape[1]
    ordered = np.sort(values, axis=1)
    coefficients = 2 * np.arange(1, members + 1) - members - 1
    crps = np.abs(values - truth[:, None]).mean(axis=1) - (ordered * coefficients).sum(axis=1) / members**2
    alpha = 1 - interval_level
    lower, upper = np.quantile(values, [alpha / 2, 1 - alpha / 2], axis=1)
    widths = upper - lower
    interval_score = widths + 2 / alpha * (np.maximum(lower - truth, 0) + np.maximum(truth - upper, 0))
    if not all(np.isfinite(value).all() for value in (crps, widths, interval_score)):
        raise ValueError("ensemble scores overflowed finite numeric range")
    return {
        "rows": len(keys), "members": members,
        "pair_hash": hash_mapping({"pairs": keys}),
        "crps": _finite_mean(crps), "crps_convention": "finite_empirical",
        "interval_level": interval_level, "interval_score": _finite_mean(interval_score),
        "coverage": float(((truth >= lower) & (truth <= upper)).mean()),
        "sharpness": _finite_mean(widths), "calibration": "uncalibrated",
    }


def fit_train_calibration(
    predicted: pd.DataFrame, actual: pd.DataFrame, *,
    train_origins: list[str], train_end: str, price_col: str = "close",
) -> dict:
    """Fit additive residual quantiles on the exact declared training cohort only."""
    keys = _require_pairs(predicted, actual)
    declared = [value.isoformat() for value in parse_research_timestamps(train_origins)]
    observed = list(dict.fromkeys(origin for origin, _ in keys))
    if not declared or declared != observed or len(set(declared)) != len(declared):
        raise ValueError("calibration origins must equal the declared train cohort in order")
    boundary = parse_research_timestamps([train_end])[0]
    require_same_clock([pd.Timestamp(target) for _, target in keys], [boundary])
    if pd.isna(boundary) or any(pd.Timestamp(target) > boundary for _, target in keys):
        raise ValueError("calibration contamination: labels extend beyond train_end")
    residuals = _as_numeric_series(actual, price_col, "actual") - _as_numeric_series(predicted, price_col, "predicted")
    if not np.isfinite(residuals.to_numpy()).all():
        raise ValueError("calibration residuals must be finite")
    payload = {
        "schema_version": 1, "method": "train_residual_empirical", "price_col": price_col,
        "train_end": boundary.isoformat(), "train_origins": declared,
        "timestamp_timezone": str(boundary.tzinfo) if boundary.tzinfo is not None else "floating_unknown",
        "pair_hash": hash_mapping({"pairs": keys}), "residuals": sorted(residuals.tolist()),
        "training_values_hash": hash_mapping({"predicted": predicted[price_col].tolist(), "actual": actual[price_col].tolist()}),
    }
    payload["calibration_hash"] = hash_mapping(payload)
    return payload


def calibrated_intervals(
    predicted: pd.DataFrame, calibration: dict, *, interval_level: float = 0.9,
) -> pd.DataFrame:
    """Apply frozen training residual quantiles only to later, unseen origins."""
    payload = {key: value for key, value in calibration.items() if key != "calibration_hash"}
    if calibration.get("calibration_hash") != hash_mapping(payload):
        raise ValueError("calibration hash mismatch")
    keys = paired_keys(predicted)
    boundary = pd.Timestamp(calibration["train_end"])
    require_same_clock([pd.Timestamp(origin) for origin, _ in keys], [boundary])
    if any(pd.Timestamp(origin) <= boundary for origin, _ in keys):
        raise ValueError("calibration contamination: evaluation origin is not after train_end")
    if not 0 < interval_level < 1:
        raise ValueError("interval_level must be between zero and one")
    residuals = np.asarray(calibration["residuals"], dtype=float)
    if residuals.ndim != 1 or not residuals.size or not np.isfinite(residuals).all():
        raise ValueError("calibration residuals must be finite and nonempty")
    alpha = 1 - interval_level
    lower, upper = np.quantile(residuals, [alpha / 2, 1 - alpha / 2])
    point = _as_numeric_series(predicted, calibration["price_col"], "predicted")
    result = predicted[["origin_timestamp", "timestamps"]].reset_index(drop=True).copy()
    result["lower"] = _add_finite_offset(point, float(lower))
    result["upper"] = _add_finite_offset(point, float(upper))
    result.attrs["calibration_hash"] = calibration["calibration_hash"]
    result.attrs["interval_level"] = interval_level
    return result
