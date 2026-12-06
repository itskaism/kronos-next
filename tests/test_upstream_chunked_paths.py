"""Sample paths beyond one request's bounds are drawn in chunks (kronos_ops/forecast_chunks.py).

Tiny randomly initialised models and made-up bars.  The workspace bound is lowered for the tiny model
so that the chunking is exercised; the last test checks the real bound against the published sizes.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import model.kronos as kronos
from kronos_ops.forecast_chunks import CHUNK_SEED_RULE, chunk_seed, largest_sample_count, forecast_in_chunks
from kronos_ops.forecast_receipt import build_forecast_receipt
from model import KronosPredictor
from tests.test_core_numerics import tiny_pair

HISTORY, HORIZON, CONTEXT = 12, 4, 16


@pytest.fixture()
def predictor():
    model, tokenizer = tiny_pair()
    return KronosPredictor(model.eval(), tokenizer.eval(), device="cpu", max_context=CONTEXT)


@pytest.fixture()
def request_inputs():
    rng = np.random.default_rng(5)
    close = 100 + np.cumsum(rng.standard_normal(HISTORY))
    frame = pd.DataFrame({"open": close + 0.1, "high": close + 0.6, "low": close - 0.6, "close": close,
                          "volume": rng.uniform(1_000, 2_000, HISTORY), "amount": rng.uniform(1e5, 2e5, HISTORY)})
    index = pd.date_range("2021-03-01", periods=HISTORY + HORIZON, freq="h")
    return dict(df=frame, x_timestamp=pd.Series(index[:HISTORY]), y_timestamp=pd.Series(index[HISTORY:]),
                pred_len=HORIZON, verbose=False)


def workspace(predictor, samples, history=HISTORY):
    return kronos.forecast_workspace_bytes(predictor.model, predictor.tokenizer, batch=1, sample_count=samples,
                                           max_context=CONTEXT, history=history)


@pytest.fixture()
def long_request_inputs(request_inputs):
    frame = pd.concat([request_inputs["df"]] * 4, ignore_index=True)
    index = pd.date_range("2021-03-01", periods=len(frame) + HORIZON, freq="h")
    return dict(request_inputs, df=frame, x_timestamp=pd.Series(index[:len(frame)]),
                y_timestamp=pd.Series(index[len(frame):]))


@pytest.fixture()
def three_paths_per_call(predictor, monkeypatch):
    monkeypatch.setattr(kronos, "FORECAST_WORKSPACE_BOUND", workspace(predictor, 3))
    return 3


def test_the_limit_is_the_last_sample_count_the_predictor_itself_accepts(predictor, request_inputs, three_paths_per_call):
    assert largest_sample_count(predictor, HISTORY, HORIZON) == three_paths_per_call
    assert predictor.forecast(sample_count=3, seed=1, **request_inputs).raw_paths.shape == (1, 3, HORIZON, 6)
    with pytest.raises(ValueError, match="workspace bound"):
        predictor.forecast(sample_count=4, seed=1, **request_inputs)  # what a caller hits without chunks


def test_more_paths_than_one_call_holds_are_drawn_in_chunks_and_recorded(predictor, request_inputs, three_paths_per_call):
    result = forecast_in_chunks(predictor, sample_count=7, seed=11, **request_inputs)
    assert result.raw_paths.shape == result.repaired_paths.shape == (1, 7, HORIZON, 6)
    sampling = result.metadata["sampling"]
    seeds = [chunk_seed(11, index) for index in range(3)]
    assert sampling["seed"] == 11 and sampling["sample_count"] == 7
    assert sampling["chunks"] == [{"seed": seeds[0], "sample_count": 3}, {"seed": seeds[1], "sample_count": 3},
                                  {"seed": seeds[2], "sample_count": 1}]
    assert sampling["chunk_seed_rule"] == CHUNK_SEED_RULE
    first = 0
    for size, seed in zip((3, 3, 1), seeds):  # each chunk is exactly the predictor's own draw with that seed
        direct = predictor.forecast(sample_count=size, seed=seed, **request_inputs)
        assert np.array_equal(result.raw_paths[:, first:first + size], direct.raw_paths)
        assert np.array_equal(result.repaired_paths[:, first:first + size], direct.repaired_paths)
        first += size
    assert len({seed for seed in seeds}) == 3 and all(0 <= seed < 2**63 for seed in seeds)


def test_the_same_request_seed_reproduces_the_paths_and_another_does_not(predictor, request_inputs, three_paths_per_call):
    a = forecast_in_chunks(predictor, sample_count=7, seed=11, **request_inputs)
    b = forecast_in_chunks(predictor, sample_count=7, seed=11, **request_inputs)
    c = forecast_in_chunks(predictor, sample_count=7, seed=12, **request_inputs)
    assert np.array_equal(a.raw_paths, b.raw_paths)
    assert not np.array_equal(a.raw_paths, c.raw_paths)


def test_without_a_seed_the_drawn_request_seed_is_recorded_and_reproduces(predictor, request_inputs, three_paths_per_call):
    drawn = forecast_in_chunks(predictor, sample_count=5, **request_inputs)
    seed = drawn.metadata["sampling"]["seed"]
    assert isinstance(seed, int) and 0 <= seed < 2**63
    again = forecast_in_chunks(predictor, sample_count=5, seed=seed, **request_inputs)
    assert np.array_equal(drawn.raw_paths, again.raw_paths)


def test_a_request_that_fits_one_call_is_exactly_forecast(predictor, request_inputs, three_paths_per_call):
    chunked = forecast_in_chunks(predictor, sample_count=3, seed=4, **request_inputs)
    direct = predictor.forecast(sample_count=3, seed=4, **request_inputs)
    assert np.array_equal(chunked.raw_paths, direct.raw_paths)
    assert chunked.metadata == direct.metadata
    assert "chunks" not in chunked.metadata["sampling"]


@pytest.mark.parametrize("samples", [3, 7])
def test_long_history_uses_the_same_chunks_as_its_consumed_context(predictor, long_request_inputs, monkeypatch, samples):
    monkeypatch.setattr(kronos, "FORECAST_WORKSPACE_BOUND", workspace(predictor, 3, history=CONTEXT))
    actual = forecast_in_chunks(predictor, sample_count=samples, seed=4, **long_request_inputs)
    tail_inputs = dict(long_request_inputs, df=long_request_inputs["df"].iloc[-CONTEXT:],
                       x_timestamp=long_request_inputs["x_timestamp"].iloc[-CONTEXT:])
    expected = forecast_in_chunks(predictor, sample_count=samples, seed=4, **tail_inputs)
    assert np.array_equal(actual.raw_paths, expected.raw_paths)
    assert np.array_equal(actual.repaired_paths, expected.repaired_paths)
    assert actual.metadata == expected.metadata
    if samples == 3:
        direct = predictor.forecast(sample_count=samples, seed=4, **long_request_inputs)
        assert np.array_equal(actual.raw_paths, direct.raw_paths)
        assert actual.metadata == direct.metadata
        assert "chunks" not in actual.metadata["sampling"]
    else:
        assert [chunk["sample_count"] for chunk in actual.metadata["sampling"]["chunks"]] == [3, 3, 1]


def test_chunking_still_validates_timestamps_outside_the_consumed_context(predictor, long_request_inputs):
    long_request_inputs["x_timestamp"].iloc[0] = long_request_inputs["x_timestamp"].iloc[1]
    with pytest.raises(ValueError, match="Timestamps must be finite, unique and increasing"):
        forecast_in_chunks(predictor, sample_count=3, seed=4, **long_request_inputs)


@pytest.mark.parametrize("history", [0, -1, True, 2.5, 100.5, "100"])
def test_history_is_validated_before_limiting_it_to_context(predictor, history):
    with pytest.raises(ValueError, match="history must be a positive integer"):
        largest_sample_count(predictor, history, HORIZON)


def test_a_truly_oversized_horizon_is_still_refused(predictor):
    with pytest.raises(ValueError, match="token-slot allocation bound"):
        largest_sample_count(predictor, history=2_000_001, pred_len=2_000_000)


def test_chunk_size_lowers_the_paths_per_call_and_never_raises_them(predictor, request_inputs, three_paths_per_call):
    smaller = forecast_in_chunks(predictor, sample_count=4, seed=2, chunk_size=2, **request_inputs)
    assert [chunk["sample_count"] for chunk in smaller.metadata["sampling"]["chunks"]] == [2, 2]
    larger = forecast_in_chunks(predictor, sample_count=4, seed=2, chunk_size=50, **request_inputs)
    assert [chunk["sample_count"] for chunk in larger.metadata["sampling"]["chunks"]] == [3, 1]


@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "3"])
def test_a_sample_count_that_is_not_a_positive_integer_is_refused(predictor, request_inputs, bad):
    with pytest.raises(ValueError, match="sample_count must be a positive integer"):
        forecast_in_chunks(predictor, sample_count=bad, seed=1, **request_inputs)


def test_the_joined_forecast_is_accepted_by_the_receipt_builder(predictor, request_inputs, three_paths_per_call):
    result = forecast_in_chunks(predictor, sample_count=7, seed=11, **request_inputs)
    receipt = build_forecast_receipt(result, provenance={"source_file_id": "made-up"})
    assert np.asarray(receipt["forecast"]["raw_paths"]).shape == (1, 7, HORIZON, 6)
    assert receipt["forecast"]["metadata"]["sampling"]["sample_count"] == 7


@pytest.mark.parametrize("name,width,layers,expected", [("Kronos-small", 512, 8, 42), ("Kronos-base", 832, 12, 19)])
@pytest.mark.parametrize("history", [512, 100_000, 200_000, 2_000_001])
def test_the_real_bound_gives_the_published_models_these_paths_per_call(name, width, layers, expected, history):
    """Sizes from the pinned checkpoints' config.json; Kronos-Tokenizer-base has d_model 256."""
    shaped = SimpleNamespace(model=SimpleNamespace(d_model=width, n_layers=layers),
                             tokenizer=SimpleNamespace(d_model=256), max_context=512)
    assert largest_sample_count(shaped, history=history, pred_len=120) == expected, name
