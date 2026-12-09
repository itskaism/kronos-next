"""Monte Carlo uncertainty of events evaluated on independently sampled paths."""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np


def event_probability_diagnostics(events, *, confidence=.95):
    """Return event probabilities, Monte Carlo standard errors and Wilson intervals.

    ``events`` is a boolean array shaped ``[paths]`` or ``[paths, events]``;
    one row is one independently sampled whole path. For a vector, the returned
    ``probability`` and ``mcse`` are floats and ``wilson_interval`` has two bounds.
    For a matrix, these are lists with one entry per event column.

    Intervals describe sampling error conditional on the model, not forecast
    calibration or market uncertainty. They assume independent path rows at a
    fixed sample count. Events may be dependent within a row; intervals are
    marginal, not simultaneous, and are not valid for repeated optional stopping.
    """
    values = np.asarray(events)
    if values.dtype.kind != "b" or values.ndim not in (1, 2) or not values.size:
        raise ValueError("events must be a nonempty boolean array shaped [paths] or [paths, events]")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float, np.floating)):
        raise ValueError("confidence must be a number in (0,1)")
    confidence = float(confidence)
    if not math.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be in (0,1)")
    paths = values.shape[0]
    probability = values.mean(axis=0)
    mcse = np.sqrt(probability * (1 - probability) / paths)
    z = -NormalDist().inv_cdf((1 - confidence) / 2)
    denominator = 1 + z * z / paths
    center = (probability + z * z / (2 * paths)) / denominator
    radius = z * np.sqrt(probability * (1 - probability) / paths + z * z / (4 * paths * paths)) / denominator
    lower = np.maximum(0., center - radius)
    upper = np.minimum(1., center + radius)
    # The score interval's boundary is exact when there are no successes/failures.
    lower = np.where(probability == 0, 0., lower)
    upper = np.where(probability == 1, 1., upper)
    return {"paths": paths, "confidence": confidence,
            "probability": probability.tolist(), "mcse": mcse.tolist(),
            "wilson_interval": np.stack([lower, upper], axis=-1).tolist()}
