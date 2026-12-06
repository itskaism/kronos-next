"""Draw more sample paths than one forecast request may hold, in chunks under the request bounds.

``KronosPredictor`` refuses a request whose estimated workspace exceeds 1 GiB
(``model.kronos.FORECAST_WORKSPACE_BOUND``) or whose token slots exceed the allocation bound.  At a
512-bar context that is 42 paths for Kronos-small and 19 for Kronos-base.  ``forecast_in_chunks``
draws any number of paths for one series by calling ``forecast`` several times with fewer paths each
and joining them.  The chunks are independent draws: chunk ``i`` uses a seed derived from the
request seed and ``i``, so the same request seed gives the same paths, and the seeds and sizes are
recorded in the forecast's sampling metadata.  A request that fits one call is exactly ``forecast``.

The idea is from the forks zhizhixia/Kronos-Decision at 3d74c43 (one seed per chunk) and
posbright/Kronos at 4c0a9ef (a sample batch size).
"""
from __future__ import annotations

import copy

import numpy as np

import model.kronos as kronos
from model.forecast import ForecastResult

CHUNK_SEED_RULE = "numpy SeedSequence([request seed, chunk index]), first uint64 shifted right by one"


def _positive_integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def largest_sample_count(predictor, history: int, pred_len: int) -> int:
    """Most paths within both bounds, accounting only for the history the predictor consumes."""
    context = _positive_integer(predictor.max_context, "max_context")
    history = min(_positive_integer(history, "history"), context)
    kronos._validate_request(1, history, pred_len, 1, context, 1.0, 0, 1.0)  # the predictor's own refusal

    def fits(samples: int) -> bool:
        try:
            kronos._validate_request(1, history, pred_len, samples, context, 1.0, 0, 1.0)
        except ValueError:
            return False
        return kronos.forecast_workspace_bytes(
            predictor.model, predictor.tokenizer, batch=1, sample_count=samples,
            max_context=context, history=history) <= kronos.FORECAST_WORKSPACE_BOUND

    if not fits(1):
        raise ValueError("A single sample path already exceeds the estimated workspace bound.")
    low, high = 1, 2
    while fits(high):
        low, high = high, high * 2
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if fits(middle) else (low, middle)
    return low


def chunk_seed(seed: int, index: int) -> int:
    """Seed of chunk ``index``: a pure function of the request seed and the index, in [0, 2**63)."""
    state = np.random.SeedSequence([int(seed), int(index)]).generate_state(1, dtype=np.uint64)
    return int(state[0]) >> 1


def forecast_in_chunks(predictor, df, x_timestamp, y_timestamp, pred_len, *, sample_count, seed=None,
                       chunk_size=None, **options) -> ForecastResult:
    """``predictor.forecast`` for any ``sample_count``; see the module docstring.

    ``chunk_size`` lowers the number of paths per call below what the bounds allow; it never raises it.
    Every other option is passed to ``forecast`` unchanged.
    """
    sample_count = _positive_integer(sample_count, "sample_count")
    limit = largest_sample_count(predictor, len(df), pred_len)
    if chunk_size is not None:
        limit = min(limit, _positive_integer(chunk_size, "chunk_size"))
    request = dict(df=df, x_timestamp=x_timestamp, y_timestamp=y_timestamp, pred_len=pred_len, **options)
    if sample_count <= limit:
        return predictor.forecast(sample_count=sample_count, seed=seed, **request)

    request_seed = kronos._request_seed(seed)  # drawn here when the caller gave none, and recorded
    sizes = [limit] * (sample_count // limit) + ([sample_count % limit] if sample_count % limit else [])
    seeds = [chunk_seed(request_seed, index) for index in range(len(sizes))]
    parts = [predictor.forecast(sample_count=size, seed=part_seed, **request) for size, part_seed in zip(sizes, seeds)]
    first = parts[0].metadata
    for part in parts[1:]:
        if part.metadata["series"] != first["series"] or part.metadata["checkpoints"] != first["checkpoints"]:
            raise RuntimeError("The inputs or the weights changed between chunks of one forecast request.")
    metadata = copy.deepcopy(first)
    metadata["sampling"] = {
        **metadata["sampling"], "seed": request_seed, "sample_count": sample_count,
        "chunks": [{"seed": part_seed, "sample_count": size} for size, part_seed in zip(sizes, seeds)],
        "chunk_seed_rule": CHUNK_SEED_RULE,
    }
    return ForecastResult(
        np.concatenate([part.raw_paths for part in parts], axis=1),
        np.concatenate([part.repaired_paths for part in parts], axis=1),
        parts[0].timestamps, metadata)
