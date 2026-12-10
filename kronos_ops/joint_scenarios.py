"""Research-only joint return scenarios and proper multivariate scores.

One horizon, fixed ordered assets, caller-aligned realized returns and
past-issued marginal forecasts. No trading, calibration or tail-fit claim.
"""
from __future__ import annotations

import numpy as np


MAX_ASSETS = 64
MAX_ROWS = 10000
MAX_DRAWS = 512


def _matrix(value, name):
    x = np.asarray(value, dtype=np.float64)
    if x.ndim != 2 or not 1 <= len(x) <= MAX_ROWS or not 2 <= x.shape[1] <= MAX_ASSETS:
        raise ValueError(f"{name}: require nonempty rows and 2..64 assets")
    if not np.isfinite(x).all():
        raise ValueError(f"{name}: require finite values")
    return x


def fit_residual_correlation(actual, center, scale, origin, label_end, label_ready,
                             *, cutoff, shrinkage=0.2):
    """Fit a shrunk correlation from completed, delivered forecast residuals.

    Inputs are [origin, asset] matrices on one fixed asset order and horizon.
    Centers/scales must be historical out-of-sample forecasts in return units.
    Reject any unavailable training label rather than silently dropping it.
    """
    a, c, s = (_matrix(v, n) for v, n in ((actual, "actual"), (center, "center"), (scale, "scale")))
    o, e, r = map(np.asarray, (origin, label_end, label_ready))
    if a.shape != c.shape or a.shape != s.shape or (s <= 0).any() or len(a) < 3:
        raise ValueError("require at least three aligned rows and positive scale")
    if (type(cutoff) is not int or o.shape != (len(a),) or e.shape != a.shape or r.shape != a.shape
            or any(x.dtype.kind != "i" for x in (o, e, r)) or (o[1:] <= o[:-1]).any()
            or (e <= o[:, None]).any() or (r < e).any() or (r > cutoff).any()):
        raise ValueError("training origin/label clocks must be ordered and delivered by cutoff")
    if isinstance(shrinkage, bool) or not np.isfinite(shrinkage) or not 0 < shrinkage <= 1:
        raise ValueError("shrinkage must be in (0, 1]")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        z = (a - c) / s
        # Scale before centering to avoid a large squared-residual sum.
        magnitude = np.max(np.abs(z), axis=0)
        if not np.isfinite(z).all() or (magnitude == 0).any():
            raise ValueError("invalid or constant residual series")
        z = z / magnitude
        z -= z.mean(axis=0)
        norm = np.linalg.norm(z, axis=0)
        if (norm == 0).any():
            raise ValueError("constant residual series")
        z /= norm
        corr = (1.0 - shrinkage) * (z.T @ z) + shrinkage * np.eye(a.shape[1])
        np.fill_diagonal(corr, 1.0)
    if not np.isfinite(corr).all():
        raise ValueError("nonfinite residual correlation")
    np.linalg.cholesky(corr)
    return corr


def draw_joint_returns(center, scale, correlation, *, draws=256, seed=0):
    """Draw joint Gaussian scenarios, not independent per-asset quantiles."""
    c, s = np.asarray(center, dtype=float), np.asarray(scale, dtype=float)
    corr = np.asarray(correlation, dtype=float)
    if (c.ndim != 1 or not 2 <= len(c) <= MAX_ASSETS or s.shape != c.shape
            or not np.isfinite(c).all() or not np.isfinite(s).all() or (s <= 0).any()
            or corr.shape != (len(c), len(c)) or not np.isfinite(corr).all()
            or not np.allclose(corr, corr.T, rtol=0, atol=1e-12)
            or not np.allclose(np.diag(corr), 1, rtol=0, atol=1e-12)):
        raise ValueError("require finite aligned marginals and symmetric unit-diagonal correlation")
    if type(draws) is not int or not 2 <= draws <= MAX_DRAWS or type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("invalid scenario count or seed")
    try:
        chol = np.linalg.cholesky(corr)
    except np.linalg.LinAlgError as exc:
        raise ValueError("correlation must be positive definite") from exc
    with np.errstate(over="ignore", invalid="ignore"):
        paths = c + (np.random.default_rng(seed).standard_normal((draws, len(c))) @ chol.T) * s
    if not np.isfinite(paths).all():
        raise ValueError("scenario arithmetic overflowed")
    return paths


def joint_scores(paths, actual):
    """Empirical energy score (V-statistic) and equal-pair variogram score p=0.5.

    Use identical assets, units, draws and origins for comparisons. These
    scores assess a supplied joint empirical distribution, not its calibration.
    """
    x = _matrix(paths, "paths")
    y = np.asarray(actual, dtype=float)
    if not 2 <= len(x) <= MAX_DRAWS or y.shape != (x.shape[1],) or not np.isfinite(y).all():
        raise ValueError("require 2..512 paths and one aligned finite outcome")
    with np.errstate(over="ignore", invalid="ignore"):
        first = np.linalg.norm(x - y, axis=1).mean()
        # Avoid a full [draws, draws, assets] allocation.
        pair = sum(np.linalg.norm(x - row, axis=1).mean() for row in x) / len(x)
        i, j = np.triu_indices(x.shape[1], 1)
        variogram = np.mean((np.sqrt(np.abs(y[i] - y[j])) - np.sqrt(np.abs(x[:, i] - x[:, j])).mean(axis=0)) ** 2)
        energy = first - 0.5 * pair
    if not np.isfinite([energy, variogram]).all():
        raise ValueError("joint score overflowed")
    return {"energy": float(energy), "variogram": float(variogram)}
