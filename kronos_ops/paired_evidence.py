"""Paired moving-block bootstrap comparisons on chronological forecast origins.

Percentile intervals are exploratory sampling summaries, not multiplicity-
adjusted tests. A content hash does not prove that a holdout was never inspected.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import math

import numpy as np

from .config_hash import hash_mapping
from .data_contract import parse_research_timestamps, require_same_clock


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _seal(payload, field):
    return {**payload, field: hash_mapping(payload)}


def _verify(payload, field):
    if not isinstance(payload, dict) or payload.get(field) != hash_mapping(
            {key: value for key, value in payload.items() if key != field}):
        raise ValueError(f"{field} mismatch")


def _times(origins, label_ends):
    origins, ends = parse_research_timestamps(origins), parse_research_timestamps(label_ends)
    require_same_clock(origins, ends)
    if (not 1 < len(origins) <= 100_000 or len(ends) != len(origins)
            or not origins.is_unique or not origins.is_monotonic_increasing or (ends <= origins).any()):
        raise ValueError("evidence requires 2..100000 ordered unique origins and later label ends")
    return origins, ends


def make_block_bootstrap_plan(origins, label_ends, *, resamples=1000, seed=0, block_length=None):
    """Freeze common moving-block draws for all candidates on one ordered cohort.

    The minimum length spans the largest observed label-overlap neighborhood.
    The default also uses ceil(N**(1/3)); this is a disclosed heuristic, not an
    estimate of the process's full dependence length. Larger blocks should be
    examined as a sensitivity analysis. Two complete blocks must fit.
    """
    origins, ends = _times(origins, label_ends)
    resamples, seed = _integer(resamples, "resamples", 20), _integer(seed, "seed", 0)
    if seed >= 2**63 or resamples * len(origins) > 5_000_000:
        raise ValueError("bootstrap exceeds seed range or 5,000,000 resampled-index budget")
    overlap = int(np.max(np.searchsorted(origins.asi8, ends.asi8, side="right") - np.arange(len(origins))))
    default = max(overlap, math.ceil(len(origins)**(1 / 3)))
    length = default if block_length is None else _integer(block_length, "block_length")
    if length < overlap:
        raise ValueError("block_length is shorter than the observed label-overlap span")
    if 2 * length > len(origins):
        raise ValueError("cohort must contain at least two complete bootstrap blocks")
    blocks = math.ceil(len(origins) / length)
    starts = np.random.default_rng(seed).integers(0, len(origins) - length + 1, size=(resamples, blocks))
    indices = (starts[..., None] + np.arange(length)).reshape(resamples, -1)[:, :len(origins)]
    payload = {"schema_version": 1, "method": "moving_blocks_no_wrap", "rows": len(origins),
               "origins": [stamp.isoformat() for stamp in origins],
               "label_ends": [stamp.isoformat() for stamp in ends],
               "label_overlap_span": overlap, "block_length": length, "resamples": resamples,
               "seed": seed, "generator": "numpy_default_rng_PCG64", "starts": starts.tolist(),
               "indices_hash": hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest(),
               "limitations": ["Block length is a heuristic; dependence can last longer than label overlap.",
                                "Percentile intervals are not adjusted for model selection or multiple comparisons."]}
    return _seal(payload, "plan_hash")


def _indices(plan):
    _verify(plan, "plan_hash")
    if plan.get("schema_version") != 1 or plan.get("method") != "moving_blocks_no_wrap":
        raise ValueError("unsupported bootstrap plan")
    rows, length, resamples = (_integer(plan[key], key) for key in ("rows", "block_length", "resamples"))
    if rows * resamples > 5_000_000 or 2 * length > rows:
        raise ValueError("bootstrap plan exceeds bounds")
    origins, ends = _times(plan["origins"], plan["label_ends"])
    overlap = int(np.max(np.searchsorted(origins.asi8, ends.asi8, side="right") - np.arange(rows)))
    starts = np.asarray(plan["starts"])
    if (len(origins) != rows or length < overlap or starts.dtype.kind not in "iu"
            or starts.shape != (resamples, math.ceil(rows / length))
            or (starts < 0).any() or (starts > rows - length).any()):
        raise ValueError("invalid bootstrap block starts or origin cohort")
    indices = (starts[..., None] + np.arange(length)).reshape(resamples, -1)[:, :rows]
    if hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest() != plan["indices_hash"]:
        raise ValueError("bootstrap index hash mismatch")
    return indices


def paired_bootstrap_compare(losses, plan, *, baseline, interval_level=.95):
    """Compare exact paired loss vectors using the same frozen draws for every candidate."""
    if not isinstance(losses, Mapping) or baseline not in losses or not 2 <= len(losses) <= 64:
        raise ValueError("losses require a named baseline and 1..63 candidates")
    if isinstance(interval_level, bool) or not math.isfinite(interval_level) or not 0 < interval_level < 1:
        raise ValueError("interval_level must be in (0,1)")
    indices = _indices(plan)
    vectors = {}
    for name, values in losses.items():
        vector = np.asarray(values, dtype=float)
        if not isinstance(name, str) or not name or vector.shape != (plan["rows"],) or not np.isfinite(vector).all():
            raise ValueError("loss vectors must be finite and match the plan's ordered origins")
        vectors[name] = vector
    alpha = 1 - interval_level
    reports = {}
    for name, vector in vectors.items():
        difference = vector - vectors[baseline]
        draws = difference[indices].mean(axis=1)
        if not np.isfinite(draws).all():
            raise ValueError("bootstrap loss differences exceeded finite numeric range")
        reports[name] = {"mean_loss": float(vector.mean()), "difference_vs_baseline": float(difference.mean()),
                         "difference_interval": np.quantile(draws, [alpha / 2, 1 - alpha / 2]).tolist(),
                         "draw_means_hash": hash_mapping({"means": draws.tolist()})}
    payload = {"schema_version": 1, "plan_hash": plan["plan_hash"], "baseline": baseline,
               "interval_level": interval_level, "reports": reports, "lower_loss_is_better": True,
               "multiplicity_adjusted": False, "selection_claim": False,
               "loss_hash": hash_mapping({name: vector.tolist() for name, vector in vectors.items()})}
    return _seal(payload, "comparison_hash")
