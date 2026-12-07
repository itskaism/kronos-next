"""Information in a forecast beyond a predeclared model-free surrogate."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _center(values):
    # Scale before centering so finite extreme inputs do not overflow the mean.
    scale = np.max(np.abs(values))
    values = values / scale if scale else values
    return values - values.mean()


def _correlation(left, right):
    left, right = _center(left), _center(right)
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return None if denominator == 0 else float(np.clip(left @ right / denominator, -1., 1.))


def incremental_information_coefficient(forecast, actual, surrogate, *, method="spearman"):
    """Report raw, surrogate and residual-forecast IC on exactly aligned Series.

    Each Series index identifies the same ordered forecast origins (or unique
    origin/instrument pairs). No rows are joined, reordered, or dropped. Values
    must be finite and include at least three observations of one target horizon.

    ``method='spearman'`` uses average ranks for ties, regresses the forecast
    ranks on the surrogate ranks plus an intercept, and reports Spearman IC of
    the residual against actual outcomes. ``'pearson'`` uses values throughout.
    This is a descriptive evaluation diagnostic, not IC subtraction, a fitted
    trading signal, or a significance test. Projection does not use outcomes.
    A constant input or fully explained forecast has undefined IC (``None``).
    """
    if method not in ("spearman", "pearson"):
        raise ValueError("method must be spearman or pearson")
    series = (forecast, actual, surrogate)
    if not all(isinstance(item, pd.Series) for item in series):
        raise ValueError("forecast, actual and surrogate must be indexed pandas Series")
    if (len(forecast) < 3 or not forecast.index.is_unique
            or forecast.index.to_frame(index=False).isna().to_numpy().any()
            or any(not item.index.equals(forecast.index) for item in series[1:])):
        raise ValueError("inputs require at least three unique, nonmissing, identically ordered origins")
    values = []
    for item in series:
        if not pd.api.types.is_numeric_dtype(item.dtype) or pd.api.types.is_complex_dtype(item.dtype):
            raise ValueError("IC inputs must be finite real numbers")
        value = item.to_numpy(dtype=np.float64, na_value=np.nan)
        if not np.isfinite(value).all():
            raise ValueError("IC inputs must be finite real numbers; no observations are dropped")
        if method == "spearman":
            value = pd.Series(value).rank(method="average").to_numpy()
        values.append(_center(value))
    prediction, truth, control = values
    control_energy = float(control @ control)
    residual = prediction.copy()
    if control_energy:
        residual -= control * ((prediction @ control) / control_energy)
    prediction_norm = np.linalg.norm(prediction)
    residual_norm = np.linalg.norm(residual)
    explained = residual_norm <= 64 * np.finfo(float).eps * max(prediction_norm, 1.)
    residual_fraction = (float((residual_norm / prediction_norm) ** 2)
                         if prediction_norm else None)
    if explained:
        incremental = None
        residual_fraction = 0. if prediction_norm else None
    else:
        residual_score = (pd.Series(residual).rank(method="average").to_numpy()
                          if method == "spearman" else residual)
        incremental = _correlation(residual_score, truth)
    return {"observations": len(forecast), "method": method,
            "raw_ic": _correlation(prediction, truth),
            "surrogate_ic": _correlation(control, truth),
            "incremental_ic": incremental,
            "residual_variance_fraction": residual_fraction}
