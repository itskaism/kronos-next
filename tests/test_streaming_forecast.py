"""Chunk consumers keep bounded path memory and preserve sampling receipts."""
from dataclasses import replace
import weakref

import numpy as np
import pytest

from kronos_ops.forecast_chunks import (collect_forecast_chunks, forecast_in_chunks,
                                        iter_forecast_chunks, summarize_forecast_chunks)
from tests.test_upstream_chunked_paths import predictor, request_inputs, three_paths_per_call


def test_iterator_is_lazy_and_carries_independent_chunk_receipts(predictor, request_inputs, monkeypatch):
    calls = []
    forecast = predictor.forecast

    def draw(*args, **kwargs):
        calls.append(kwargs["sample_count"])
        return forecast(*args, **kwargs)

    monkeypatch.setattr(predictor, "forecast", draw)
    chunks = iter_forecast_chunks(predictor, sample_count=10, chunk_size=3, seed=7, **request_inputs)
    assert not calls
    first = next(chunks)
    assert calls == [3]
    assert (first.index, first.sample_offset, first.total_samples, first.request_seed) == (0, 0, 10, 7)
    chunks.close()
    assert calls == [3]


@pytest.mark.parametrize("consumer", ["collect", "summary"])
def test_consumer_releases_prior_chunk_before_drawing_next(predictor, request_inputs, monkeypatch, consumer):
    live = []
    forecast = predictor.forecast

    def draw(*args, **kwargs):
        assert all(reference() is None for reference in live)
        result = forecast(*args, **kwargs)
        live.append(weakref.ref(result))
        return result

    monkeypatch.setattr(predictor, "forecast", draw)
    chunks = iter_forecast_chunks(predictor, sample_count=11, chunk_size=2, seed=7, **request_inputs)
    result = collect_forecast_chunks(chunks) if consumer == "collect" else summarize_forecast_chunks(chunks)
    assert all(reference() is None for reference in live)
    assert len(live) == 6
    assert (result.raw_paths.shape[1] if consumer == "collect" else result["sample_count"]) == 11


def test_output_cap_is_separate_from_per_chunk_workspace(predictor, request_inputs, monkeypatch):
    calls = []
    forecast = predictor.forecast

    def draw(*args, **kwargs):
        calls.append(1)
        return forecast(*args, **kwargs)

    monkeypatch.setattr(predictor, "forecast", draw)
    required = 10 * request_inputs["pred_len"] * 6 * 4 * 2
    with pytest.raises(ValueError, match="Combined forecast output requires"):
        forecast_in_chunks(predictor, sample_count=10, chunk_size=2, seed=7,
                           max_output_bytes=required - 1, **request_inputs)
    assert len(calls) == 1
    result = forecast_in_chunks(predictor, sample_count=10, chunk_size=2, seed=7,
                                max_output_bytes=required, **request_inputs)
    assert result.raw_paths.nbytes + result.repaired_paths.nbytes == required


def test_collection_default_does_not_impose_a_gibibyte_cap(predictor, request_inputs, monkeypatch):
    first = next(iter_forecast_chunks(predictor, sample_count=2, chunk_size=1, seed=7, **request_inputs))
    bytes_per_path = first.forecast.raw_paths.nbytes + first.forecast.repaired_paths.nbytes
    first = replace(first, total_samples=2**30 // bytes_per_path + 1)
    class AllocationReached(Exception):
        pass
    def refuse_large_allocation(shape, *args, **kwargs):
        assert shape[1] * bytes_per_path > 2**30
        raise AllocationReached
    monkeypatch.setattr(np, "empty", refuse_large_allocation)
    with pytest.raises(AllocationReached):
        collect_forecast_chunks([first])
    with pytest.raises(ValueError, match="exceeding max_output_bytes"):
        collect_forecast_chunks([first], max_output_bytes=2**30)


@pytest.mark.parametrize("kind", ["raw", "repaired"])
def test_streaming_moments_match_retained_paths(predictor, request_inputs, kind):
    options = dict(sample_count=11, chunk_size=3, seed=9, **request_inputs)
    retained = forecast_in_chunks(predictor, **options)
    summary = summarize_forecast_chunks(iter_forecast_chunks(predictor, **options), kind=kind)
    paths = (retained.raw_paths if kind == "raw" else retained.repaired_paths).astype(np.float64)
    np.testing.assert_allclose(summary["mean"], paths.mean(axis=1), rtol=1e-14, atol=1e-12)
    np.testing.assert_allclose(summary["variance"], paths.var(axis=1), rtol=1e-12, atol=1e-12)
    assert summary["sample_count"] == 11
    assert summary["metadata"]["summary"]["exact_quantiles"] is False
    assert summary["metadata"]["sampling"]["chunks_count"] == 4
    assert "chunks" not in summary["metadata"]["sampling"]


@pytest.mark.parametrize("bad", ["reorder", "truncate", "provenance", "seed"])
def test_collection_refuses_mixed_or_incomplete_stream(predictor, request_inputs, bad):
    chunks = list(iter_forecast_chunks(predictor, sample_count=5, chunk_size=2, seed=7, **request_inputs))
    if bad == "reorder":
        chunks[1], chunks[2] = chunks[2], chunks[1]
    elif bad == "truncate":
        chunks.pop()
    elif bad == "provenance":
        chunks[1].forecast.metadata["declared_provenance"]["source"] = "changed"
    else:
        chunks[1] = replace(chunks[1], request_seed=123)
    with pytest.raises((ValueError, RuntimeError)):
        collect_forecast_chunks(chunks)

