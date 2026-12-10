"""Matched continuous, fixed scalar-quantized and hybrid research inputs.

This is an ablation of numerical representations, not the learned Kronos BSQ
codebook. Fit any standardization using permitted training observations first.
"""
from __future__ import annotations

import numpy as np


MODES = ("continuous", "scalar_quantized", "hybrid")
CLIP = 3.0
STEP = 0.5
MAX_VALUES = 2_000_000


def _quantized(values, observed):
    x, mask = np.asarray(values), np.asarray(observed)
    if (x.ndim != 4 or not all(x.shape) or x.size > MAX_VALUES
            or not 1 <= x.shape[-1] <= 32 or x.dtype.kind != "f"
            or mask.shape != x.shape or mask.dtype.kind != "b"
            or not np.isfinite(x[mask]).all()):
        raise ValueError("require bounded finite observed [rows,streams,history,channels]")
    with np.errstate(over="ignore", invalid="ignore"):
        clean = np.where(mask, x, 0.).astype(np.float32)
    if not np.isfinite(clean).all():
        raise ValueError("observed values exceed float32 range")
    quantized = np.round(np.clip(clean, -CLIP, CLIP) / STEP) * STEP
    return clean, quantized, mask


def representation_views(values, observed, *, mode):
    """Use equal channel counts in every arm; retain explicit missingness.

    Continuous repeats the continuous view, scalar_quantized repeats the
    fixed scalar view, and hybrid uses one of each. Same downstream capacity
    does not mean that the representations carry equal information.
    """
    if mode not in MODES:
        raise ValueError("unknown representation mode")
    clean, quantized, mask = _quantized(values, observed)
    left = quantized if mode == "scalar_quantized" else clean
    right = clean if mode == "continuous" else quantized
    return np.concatenate((left, right), axis=-1), np.concatenate((mask, mask), axis=-1)


def quantization_diagnostics(values, observed):
    """Per-channel diagnostics on a declared cohort in standardized units.

    Missing values do not count as code usage, reconstruction or tail error.
    These are fixed scalar codes, not BSQ token utilization or predictive loss.
    """
    clean, quantized, mask = _quantized(values, observed)
    rows = []
    for i in range(clean.shape[-1]):
        x = clean[..., i][mask[..., i]].astype(np.float64)
        q = quantized[..., i][mask[..., i]].astype(np.float64)
        tail = np.abs(x) > CLIP
        error = np.abs(x - q)
        rows.append({"observed": len(x), "clipped": int(tail.sum()),
                     "codes_used": int(len(np.unique(q))),
                     "mae": float(error.mean()) if len(x) else None,
                     "tail_mae": float(error[tail].mean()) if tail.any() else None})
    return {"clip": CLIP, "step": STEP, "levels": int(2 * CLIP / STEP) + 1, "channels": rows}
