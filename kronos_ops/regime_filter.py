"""A causal two-state log-variance regime baseline; never a smoothed label.

The states are defined by a training-only median, not latent HMM discovery.
A complete scheduled session grid is supplied by the caller. Late sessions
are not backfilled into historical decisions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def _series(close, available, variance):
    c, a = np.asarray(close), np.asarray(available)
    x = np.asarray(variance, dtype=np.float64)
    if (c.ndim != 1 or not 1 <= len(c) <= 100_000 or c.shape != a.shape or c.shape != x.shape
            or c.dtype.kind != "i" or a.dtype.kind != "i" or (c[1:] <= c[:-1]).any()):
        raise ValueError("require ordered signed integer session clocks and aligned variance")
    seen = ~np.isnan(x)
    if not np.isfinite(x[seen]).all() or (x[seen] <= 0).any() or (a[seen] < c[seen]).any():
        raise ValueError("observed variance must be positive, finite and delivered after close")
    return c, a, x, seen


@dataclass(frozen=True)
class VolatilityRegime:
    cutoff: int
    log_threshold: float
    means: tuple[float, float]
    stds: tuple[float, float]
    transition: tuple[tuple[float, float], tuple[float, float]]
    prior: tuple[float, float]
    train_counts: tuple[int, int]


def fit_volatility_regime(close_at, available_at, variance, *, cutoff):
    """Fit emissions and adjacent-session transitions on delivered train rows.

    Laplace transition smoothing and a 0.1 log-unit emission scale floor are
    fixed research choices. Missing/late rows break transition pairs.
    """
    if type(cutoff) is not int:
        raise ValueError("cutoff must be UTC epoch seconds")
    c, a, x, seen = _series(close_at, available_at, variance)
    train = seen & (c <= cutoff) & (a <= cutoff)
    log = np.zeros_like(x)
    log[train] = np.log(x[train])
    if train.sum() < 16:
        raise ValueError("require at least 16 delivered training sessions")
    threshold = float(np.median(log[train]))
    state = (log > threshold).astype(int)
    counts = tuple(int((train & (state == i)).sum()) for i in (0, 1))
    if min(counts) < 8:
        raise ValueError("each training state needs at least eight observations")
    emissions = [log[train & (state == i)] for i in (0, 1)]
    means = tuple(float(v.mean()) for v in emissions)
    stds = tuple(max(float(v.std()), .1) for v in emissions)
    valid = train[:-1] & train[1:]
    if not valid.any():
        raise ValueError("no delivered adjacent training sessions")
    transition = np.ones((2, 2), dtype=float)
    np.add.at(transition, (state[:-1][valid], state[1:][valid]), 1.)
    transition /= transition.sum(axis=1, keepdims=True)
    # Stationary distribution for a strictly positive two-state transition.
    p_high = transition[0, 1] / (transition[0, 1] + transition[1, 0])
    return VolatilityRegime(cutoff, threshold, means, stds,
                            tuple(tuple(float(z) for z in row) for row in transition),
                            (float(1-p_high), float(p_high)), counts)


def filter_volatility_regime(model, close_at, available_at, decision_at, variance):
    """Filter forward on a complete grid after the fit cutoff.

    Use the stationary prior at the beginning of the supplied evaluation grid;
    subsequent calls need the same prefix for identical state probabilities.
    A missing or late observation advances the transition without an emission.
    Outputs are model-based probabilities, not calibrated market regimes.
    """
    if not isinstance(model, VolatilityRegime):
        raise ValueError("require a fitted volatility regime")
    c, a, x, seen = _series(close_at, available_at, variance)
    origin = np.asarray(decision_at)
    if (origin.shape != c.shape or origin.dtype.kind != "i" or (c <= model.cutoff).any()
            or (origin < c).any() or (origin[:-1] >= c[1:]).any()):
        raise ValueError("evaluation sessions must follow fit; decisions precede next close")
    transition = np.asarray(model.transition, dtype=float)
    means, stds, prior = map(lambda v: np.asarray(v, dtype=float), (model.means, model.stds, model.prior))
    if (transition.shape != (2, 2) or prior.shape != (2,) or means.shape != (2,) or stds.shape != (2,)
            or not np.isfinite(transition).all() or not np.isfinite(prior).all()
            or not np.isfinite(means).all() or not np.isfinite(stds).all() or (stds <= 0).any()
            or (transition <= 0).any() or (prior <= 0).any()
            or not np.allclose(transition.sum(axis=1), 1.) or not math.isclose(float(prior.sum()), 1.)):
        raise ValueError("invalid regime parameters")
    observed = seen & (a <= origin)
    posterior = np.empty((len(c), 2), dtype=float)
    p = prior
    for i in range(len(c)):
        p = p @ transition
        if observed[i]:
            logp = np.log(p) - np.log(stds) - .5 * np.square((np.log(x[i]) - means) / stds)
            if not np.isfinite(logp).all():
                raise ValueError("nonfinite emission score")
            p = np.exp(logp - logp.max())
            p /= p.sum()
        posterior[i] = p
    return {"origin": origin.copy(), "probabilities": posterior, "observed": observed}
