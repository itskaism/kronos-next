"""Common realized-variance cohorts for experimental model comparisons.

A caller supplies the complete ordered session grid, realized variance in a
single declared unit, and observed availability. No calendars or returns are
inferred from reference prices. NaN is a missing session, never zero variance.
"""
from __future__ import annotations

import numpy as np


def _clocks(values, name):
    x = np.asarray(values)
    if x.ndim != 1 or x.dtype.kind != "i" or x.size == 0:
        raise ValueError(f"{name} requires nonempty signed integer UTC epoch seconds")
    return x.astype(np.int64, copy=False)


def build_variance_windows(close_at, available_at, decision_at, variance, *, horizons=(1, 5, 22)):
    """Create common-origin histories and mean future session variance targets.

    Each grid row is a complete scheduled session, including explicit NaN
    for missing values. A decision must occur from its close to strictly
    before the next session close. History is 22 sessions; horizon lengths
    count sessions, not calendar days. Complete origins are shared by all
    horizons. Label availability is the maximum delivery of its target rows.
    """
    close = _clocks(close_at, "close_at")
    available = _clocks(available_at, "available_at")
    decision = _clocks(decision_at, "decision_at")
    raw = np.asarray(variance, dtype=np.float64)
    if not (close.shape == available.shape == decision.shape == raw.shape):
        raise ValueError("session arrays must align")
    if (np.any(close[1:] <= close[:-1]) or np.any(decision < close)
            or np.any(decision[:-1] >= close[1:])):
        raise ValueError("session closes must be ordered; decision must precede next close")
    observed = ~np.isnan(raw)
    if np.any(~np.isfinite(raw[observed])) or np.any(raw[observed] <= 0):
        raise ValueError("observed variances must be positive and finite; define zero policy upstream")
    if np.any(available[observed] < close[observed]):
        raise ValueError("observed variance cannot arrive before close")
    if (not isinstance(horizons, tuple) or not horizons
            or any(type(h) is not int or h < 1 for h in horizons)
            or tuple(sorted(set(horizons))) != horizons):
        raise ValueError("horizons must be a strictly increasing tuple of positive integers")
    longest = horizons[-1]
    indices, histories, targets, ends, ready = [], [], [], [], []
    excluded = {"missing": 0, "late_history": 0}
    for i in range(21, len(close) - longest):
        if not observed[i - 21:i + longest + 1].all():
            excluded["missing"] += 1
            continue
        if np.any(available[i - 21:i + 1] > decision[i]):
            excluded["late_history"] += 1
            continue
        indices.append(i)
        histories.append(raw[i - 21:i + 1])
        targets.append([raw[i + 1:i + h + 1].mean() for h in horizons])
        ends.append([close[i + h] for h in horizons])
        ready.append([available[i + 1:i + h + 1].max() for h in horizons])
    ix = np.asarray(indices, dtype=np.int64)
    history = np.asarray(histories, dtype=np.float64).reshape(-1, 22)
    actual = np.asarray(targets, dtype=np.float64).reshape(-1, len(horizons))
    if not np.isfinite(actual).all():
        raise ValueError("target means overflowed")
    return {"horizons": horizons, "origin_index": ix, "origin": decision[ix],
            "history": history, "actual": actual,
            "label_end": np.asarray(ends, dtype=np.int64).reshape(-1, len(horizons)),
            "label_ready": np.asarray(ready, dtype=np.int64).reshape(-1, len(horizons)),
            "excluded": excluded}


def chronological_masks(windows, *, train_end, test_end, score_as_of):
    """Select disjoint train/test rows using common UTC cutoffs across assets.

    Training labels must already be delivered at train_end. Test decisions
    must be later than train_end and all targets end by test_end; scoring
    requires delivery by score_as_of. Overlapping histories are allowed.
    """
    for cutoff in (train_end, test_end, score_as_of):
        if type(cutoff) is not int:
            raise ValueError("cutoffs must be integer UTC epoch seconds")
    if not train_end < test_end <= score_as_of:
        raise ValueError("cutoffs must satisfy train_end < test_end <= score_as_of")
    origin = windows["origin"]
    end = windows["label_end"].max(axis=1)
    ready = windows["label_ready"].max(axis=1)
    return ((origin <= train_end) & (end <= train_end) & (ready <= train_end),
            (origin > train_end) & (end <= test_end) & (ready <= score_as_of))


def log_har_forecast(train_history, train_actual, test_history, *, weights=None):
    """Direct horizon-specific log-HAR OLS or predeclared positive WLS.

    Features are logs of trailing 1/5/22-session mean variance. Target is log
    of mean future session variance. Exponentiation uses no bias correction;
    any calibration or WLS rule must be fitted using training rows only.
    """
    def design(history):
        x = np.asarray(history, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 22 or not len(x) or not np.isfinite(x).all() or (x <= 0).any():
            raise ValueError("history requires positive finite [rows, 22] variances")
        features = np.column_stack([np.ones(len(x)), *[np.log(x[:, -n:].mean(axis=1)) for n in (1, 5, 22)]])
        if not np.isfinite(features).all():
            raise ValueError("HAR features overflowed")
        return features

    x, test = design(train_history), design(test_history)
    y = np.asarray(train_actual, dtype=np.float64)
    if (y.ndim != 2 or y.shape[0] != len(x) or y.shape[1] == 0
            or not np.isfinite(y).all() or (y <= 0).any() or len(x) < 4):
        raise ValueError("HAR requires at least four aligned positive training targets")
    y = np.log(y)
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (len(x),) or not np.isfinite(w).all() or (w <= 0).any():
            raise ValueError("WLS requires one positive finite weight per training row")
        scale = np.sqrt(w / w.max())[:, None]
        x, y = x * scale, y * scale
    coefficients, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("HAR design is rank deficient; report an unusable cohort")
    with np.errstate(over="ignore", under="ignore"):
        forecast = np.exp(test @ coefficients)
    if not np.isfinite(forecast).all() or (forecast <= 0).any():
        raise ValueError("HAR forecast overflowed or underflowed")
    return forecast
