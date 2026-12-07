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
from dataclasses import dataclass

import numpy as np

import model.kronos as kronos
from model.forecast import ForecastResult

CHUNK_SEED_RULE = "numpy SeedSequence([request seed, chunk index]), first uint64 shifted right by one"


@dataclass(frozen=True)
class ForecastChunk:
    """One independently reproducible draw and its location in a larger request."""
    forecast: ForecastResult
    index: int
    sample_offset: int
    request_seed: int
    total_samples: int
    chunk_size: int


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
                       chunk_size=None, max_output_bytes=None, **options) -> ForecastResult:
    """``predictor.forecast`` for any ``sample_count``; see the module docstring.

    Combined raw and repaired arrays are preallocated once. Output is unbounded
    by default, preserving the existing API; opt into a cap with ``max_output_bytes``.
    A supplied cap excludes device workspace, one chunk and validation temporaries.
    """
    return collect_forecast_chunks(iter_forecast_chunks(
        predictor, df, x_timestamp, y_timestamp, pred_len, sample_count=sample_count,
        seed=seed, chunk_size=chunk_size, **options), max_output_bytes=max_output_bytes)


def _draw_chunks(draw, *, sample_count, limit, seed=None, chunk_size=None):
    sample_count = _positive_integer(sample_count, "sample_count")
    if chunk_size is not None:
        limit = min(limit, _positive_integer(chunk_size, "chunk_size"))
    request_seed = kronos._request_seed(seed)
    offset = 0
    for index in range((sample_count + limit - 1) // limit):
        size = min(limit, sample_count - offset)
        part_seed = request_seed if sample_count <= limit else chunk_seed(request_seed, index)
        result = draw(sample_count=size, seed=part_seed)
        yield ForecastChunk(result, index, offset, request_seed, sample_count, limit)
        offset += size
        del result


def iter_forecast_chunks(predictor, df, x_timestamp, y_timestamp, pred_len, *, sample_count,
                         seed=None, chunk_size=None, **options):
    """Yield ``ForecastChunk`` objects without retaining previous path arrays.

Each chunk's forecast receipt contains its own seed. The descriptor also carries
the request seed, total count and position. Stopping iteration stops further draws.
"""
    sample_count = _positive_integer(sample_count, "sample_count")
    limit = largest_sample_count(predictor, len(df), pred_len)

    def draw(**sampling):
        return predictor.forecast(df=df, x_timestamp=x_timestamp, y_timestamp=y_timestamp,
                                  pred_len=pred_len, **options, **sampling)

    yield from _checked_chunks(_draw_chunks(draw, sample_count=sample_count, limit=limit,
                                           seed=seed, chunk_size=chunk_size))


def _chunk_contract(chunk):
    if not isinstance(chunk, ForecastChunk):
        raise ValueError("Expected ForecastChunk objects.")
    result = chunk.forecast
    if not isinstance(result, ForecastResult):
        raise ValueError("A chunk must contain a ForecastResult.")
    _positive_integer(chunk.total_samples, "total_samples")
    _positive_integer(chunk.chunk_size, "chunk_size")
    kronos._request_seed(chunk.request_seed)
    metadata = copy.deepcopy(result.metadata)
    metadata["sampling"].pop("seed")
    metadata["sampling"].pop("sample_count")
    return {"metadata": metadata,
            "request_seed": chunk.request_seed, "total_samples": chunk.total_samples,
            "chunk_size": chunk.chunk_size, "shape": result.raw_paths.shape[::2],
            "raw_dtype": result.raw_paths.dtype, "repaired_dtype": result.repaired_paths.dtype,
            "timestamps": [[stamp.isoformat() for stamp in index] for index in result.timestamps]}


def _checked_chunks(chunks):
    contract = None
    offset = 0
    index = 0
    for chunk in chunks:
        current = _chunk_contract(chunk)
        if contract is None:
            contract = copy.deepcopy(current)
        if current != contract or chunk.index != index or chunk.sample_offset != offset:
            raise RuntimeError("The inputs, weights, sampling or order changed between chunks of one forecast request.")
        size = chunk.forecast.raw_paths.shape[1]
        expected = min(chunk.chunk_size, chunk.total_samples - offset)
        if size != expected or size < 1:
            raise ValueError("Chunk path count does not match the declared request.")
        expected_seed = chunk.request_seed if chunk.total_samples <= chunk.chunk_size else chunk_seed(chunk.request_seed, index)
        if (chunk.forecast.metadata["sampling"]["seed"] != expected_seed
                or chunk.forecast.metadata["sampling"]["sample_count"] != size):
            raise ValueError("Chunk sampling receipt does not match the declared request.")
        offset += size
        yield chunk
        del chunk
        index += 1
    if contract is None:
        raise ValueError("A forecast chunk stream must not be empty.")
    if offset != contract["total_samples"]:
        raise ValueError("Forecast chunk stream ended before all declared paths were received.")


def collect_forecast_chunks(chunks, *, max_output_bytes=None):
    """Collect checked chunks into final arrays, with an optional output-byte cap."""
    maximum = None if max_output_bytes is None else _positive_integer(max_output_bytes, "max_output_bytes")
    checked = iter(_checked_chunks(chunks))
    first = next(checked)
    result = first.forecast
    shape = (result.raw_paths.shape[0], first.total_samples, result.raw_paths.shape[2], 6)
    required = int(np.prod(shape, dtype=object)) * (result.raw_paths.dtype.itemsize + result.repaired_paths.dtype.itemsize)
    if maximum is not None and required > maximum:
        raise ValueError(f"Combined forecast output requires {required} bytes, exceeding max_output_bytes={maximum}; use an iterator or summary.")
    if result.raw_paths.shape == shape:
        # Preserve the ordinary one-call receipt and avoid copying its output.
        next(checked, None)
        return result
    raw, repaired = np.empty(shape, result.raw_paths.dtype), np.empty(shape, result.repaired_paths.dtype)
    metadata = copy.deepcopy(result.metadata)
    timestamps = tuple(index.copy(deep=True) for index in result.timestamps)
    request_seed, total = first.request_seed, first.total_samples
    records = []

    def store(chunk):
        part = chunk.forecast
        size = part.raw_paths.shape[1]
        start = chunk.sample_offset
        raw[:, start:start + size] = part.raw_paths
        repaired[:, start:start + size] = part.repaired_paths
        records.append({"seed": part.metadata["sampling"]["seed"], "sample_count": size})

    store(first)
    del result, first
    for chunk in checked:
        store(chunk)
        del chunk
    metadata["sampling"] = {**metadata["sampling"], "seed": request_seed, "sample_count": total,
                            "chunks": records, "chunk_seed_rule": CHUNK_SEED_RULE}
    return ForecastResult(raw, repaired, timestamps, metadata)


def summarize_forecast_chunks(chunks, *, kind="raw"):
    """Combine float64 population moments while retaining at most one path chunk.

Return a dictionary with mean/variance [B,H,6], sample_count, timestamps and
metadata. Exact quantiles and individual paths are not kept.
"""
    if kind not in ("raw", "repaired"):
        raise ValueError("kind must be 'raw' or 'repaired'.")
    count, mean, m2, metadata, timestamps = 0, None, None, None, None
    for chunk in _checked_chunks(chunks):
        result = chunk.forecast
        paths = (result.raw_paths if kind == "raw" else result.repaired_paths).astype(np.float64)
        size = paths.shape[1]
        part_mean = paths.mean(axis=1)
        part_m2 = np.square(paths - part_mean[:, None]).sum(axis=1)
        if count == 0:
            mean, m2 = part_mean, part_m2
            metadata = copy.deepcopy(result.metadata)
            timestamps = tuple(index.copy(deep=True) for index in result.timestamps)
            metadata["sampling"] = {**metadata["sampling"], "seed": chunk.request_seed,
                                    "sample_count": chunk.total_samples,
                                    "chunk_size": chunk.chunk_size, "chunk_seed_rule": CHUNK_SEED_RULE,
                                    "single_chunk_passthrough": chunk.total_samples <= chunk.chunk_size,
                                    "chunks_count": (chunk.total_samples + chunk.chunk_size - 1) // chunk.chunk_size}
        else:
            delta = part_mean - mean
            mean += delta * (size / (count + size))
            m2 += part_m2 + np.square(delta) * (count * size / (count + size))
        count += size
        del paths, result, chunk
    metadata["summary"] = {"kind": kind, "statistics": "population mean and variance across sample paths",
                           "accumulation_dtype": "float64", "exact_quantiles": False}
    return {"mean": mean, "variance": m2 / count, "sample_count": count,
            "timestamps": timestamps, "metadata": metadata}
