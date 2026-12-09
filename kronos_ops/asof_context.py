"""Align completed multi-resolution histories at one decision clock.

Research tensor assembly only; the caller supplies per-instrument scheduled
bar closes, first availability, channel masks and source provenance. Missing
or late observations are masked, not replaced by a different bar.
"""
from __future__ import annotations

import numpy as np


def align_context(origins, close_at, available_at, features, observed, *, lookback):
    """Build one timeframe's context on a declared complete session/bar grid.

    All clocks are signed integer UTC epoch seconds. A feature's row is
    visible only when its bar is closed and delivered. `available_at` is a
    conservative row-level delivery clock (all observed channels available).
    Returns [origin, lookback, channels] values and masks, plus bar clocks.
    Origins without a full scheduled history are rejected, not padded.
    """
    origin, close, ready = (np.asarray(x) for x in (origins, close_at, available_at))
    if any(x.ndim != 1 or x.dtype.kind != "i" or not len(x) for x in (origin, close, ready)):
        raise ValueError("clocks require nonempty signed integer UTC epoch seconds")
    if (close.shape != ready.shape or (close[1:] <= close[:-1]).any()
            or (origin[1:] <= origin[:-1]).any()):
        raise ValueError("bar and decision clocks must be strictly ordered and aligned")
    if type(lookback) is not int or lookback < 1:
        raise ValueError("lookback must be a positive integer")
    x, mask = np.asarray(features), np.asarray(observed)
    if (x.ndim != 2 or x.dtype.kind != "f" or x.shape[0] != len(close)
            or x.shape[1] == 0 or mask.shape != x.shape or mask.dtype.kind != "b"):
        raise ValueError("features and boolean observed mask must align with the grid")
    if (not np.isfinite(x[mask]).all() or (ready[mask.any(axis=1)] < close[mask.any(axis=1)]).any()):
        raise ValueError("observed values must be finite and cannot arrive before close")
    last = np.searchsorted(close, origin, side="right") - 1
    if (last < lookback - 1).any():
        raise ValueError("origin lacks a complete scheduled history")
    if len(origin) * lookback * x.shape[1] > 2_000_000:
        raise ValueError("context exceeds 2,000,000 feature values; chunk origins")
    ix = last[:, None] - np.arange(lookback - 1, -1, -1)
    visible = mask[ix] & (ready[ix] <= origin[:, None])[:, :, None]
    return {"values": np.where(visible, x[ix], 0.0), "observed": visible,
            "close_at": close[ix], "origin": origin.copy()}
