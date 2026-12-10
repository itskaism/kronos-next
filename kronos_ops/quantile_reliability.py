"""Separate calibration and eligibility for direct return-quantile intervals.

Each fit is one fixed instrument/domain, horizon, model and interval level.
Chronological dependence makes the empirical rank rule descriptive, not a
finite-sample coverage guarantee for financial returns.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

import numpy as np


def _intervals(lower, upper):
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if (lo.shape != hi.shape or not lo.size or not np.isfinite(lo).all()
            or not np.isfinite(hi).all() or (lo > hi).any()):
        raise ValueError("interval endpoints must be aligned, finite and ordered")
    return lo, hi


def _alpha(alpha):
    if (isinstance(alpha, bool) or not isinstance(alpha, (int, float))
            or not math.isfinite(alpha) or not 0 < alpha < 1):
        raise ValueError("alpha must be in (0, 1)")
    return float(alpha)


def _identity(scope, model_sha):
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError("scope must identify the fixed target and horizon")
    if not isinstance(model_sha, str) or re.fullmatch(r"[0-9a-f]{64}", model_sha) is None:
        raise ValueError("model_sha must bind the predictor and preprocessing identity")


@dataclass(frozen=True)
class IntervalExpansion:
    scope: str
    model_sha: str
    cutoff: int
    alpha: float
    rows: int
    expansion: float

    def __post_init__(self):
        _identity(self.scope, self.model_sha)
        _alpha(self.alpha)
        if (type(self.cutoff) is not int or type(self.rows) is not int or self.rows < 1
                or not math.isfinite(self.expansion) or self.expansion < 0):
            raise ValueError("invalid interval expansion")


def fit_interval_expansion(lower, upper, actual, origin, label_end, label_ready,
                           *, train_cutoff, calibration_cutoff, scope, model_sha, alpha=.2):
    """Fit nonnegative symmetric excess using separately issued calibration rows.

    Predictions must be fixed before labels are available. The caller owns
    model identity, cohort completeness and the predeclared calibration split.
    All clocks are UTC epoch seconds. Never fit using test outcomes.
    """
    _identity(scope, model_sha)
    alpha = _alpha(alpha)
    lo, hi = _intervals(lower, upper)
    y = np.asarray(actual, dtype=float)
    o, e, r = map(np.asarray, (origin, label_end, label_ready))
    if (lo.ndim != 1 or not 1 <= len(lo) <= 100000 or y.shape != lo.shape or not np.isfinite(y).all()
            or any(x.shape != lo.shape or x.dtype.kind != "i" for x in (o, e, r))
            or type(train_cutoff) is not int or type(calibration_cutoff) is not int
            or train_cutoff >= calibration_cutoff or (o <= train_cutoff).any()
            or (o[1:] <= o[:-1]).any() or (e <= o).any() or (r < e).any()
            or (r > calibration_cutoff).any()):
        raise ValueError("calibration requires ordered, delivered labels strictly after training")
    rank = math.ceil((len(lo) + 1) * (1 - alpha))
    if rank > len(lo):
        raise ValueError("insufficient calibration rows for the registered rank")
    with np.errstate(over="ignore", invalid="ignore"):
        score = np.maximum(np.maximum(lo - y, y - hi), 0.)
    if not np.isfinite(score).all():
        raise ValueError("calibration excess overflowed")
    expansion = float(np.partition(score, rank - 1)[rank - 1])
    return IntervalExpansion(scope, model_sha, calibration_cutoff, alpha, len(lo), expansion)


def apply_interval_expansion(lower, upper, origin, fitted, *, scope, model_sha):
    """Apply only after the frozen calibration cutoff to the same model/scope."""
    if not isinstance(fitted, IntervalExpansion) or (scope, model_sha) != (fitted.scope, fitted.model_sha):
        raise ValueError("calibration model/scope mismatch")
    lo, hi = _intervals(lower, upper)
    o = np.asarray(origin)
    if o.shape != lo.shape or o.dtype.kind != "i" or (o <= fitted.cutoff).any():
        raise ValueError("evaluation origins must follow calibration cutoff")
    with np.errstate(over="ignore", invalid="ignore"):
        return _intervals(lo - fitted.expansion, hi + fitted.expansion)


def interval_scores(lower, upper, actual, *, alpha):
    """Per-origin inclusive coverage, width and central interval score."""
    alpha = _alpha(alpha)
    lo, hi = _intervals(lower, upper)
    y = np.asarray(actual, dtype=float)
    if y.shape != lo.shape or not np.isfinite(y).all():
        raise ValueError("actual must be finite and aligned")
    with np.errstate(over="ignore", invalid="ignore"):
        width = hi - lo
        score = width + (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    if not np.isfinite(score).all():
        raise ValueError("interval score overflowed")
    return {"covered": (y >= lo) & (y <= hi), "width": width, "score": score}


def select_research_interval(candidate, baseline, *, data_ready, candidate_eligible, max_width):
    """Deterministic research fallback, not trading authority or an OOD model.

    Both interval sources must refer to the same origin, scope and level.
    Caller-supplied eligibility is fixed before the outcome. Missing required
    data blocks both sources; an excessively wide baseline yields abstention.
    """
    if (type(data_ready) is not bool or type(candidate_eligible) is not bool
            or isinstance(max_width, bool) or not isinstance(max_width, (int, float))
            or not math.isfinite(max_width) or max_width <= 0):
        raise ValueError("invalid eligibility policy")
    def validate(pair):
        if pair is None:
            return None
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError("interval must be a pair or absent")
        lo, hi = _intervals(*pair)
        if lo.ndim != 0:
            raise ValueError("select exactly one interval")
        return float(lo), float(hi)

    candidate, baseline = validate(candidate), validate(baseline)
    if not data_ready:
        return {"source": "abstain", "reason": "required_data_unavailable", "interval": None}
    if candidate_eligible and candidate is not None and candidate[1] - candidate[0] <= max_width:
        return {"source": "candidate", "reason": "eligible", "interval": candidate}
    if baseline is not None and baseline[1] - baseline[0] <= max_width:
        return {"source": "baseline", "reason": "candidate_unavailable_or_ineligible", "interval": baseline}
    return {"source": "abstain", "reason": "no_eligible_interval", "interval": None}
