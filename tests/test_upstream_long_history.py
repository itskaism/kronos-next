"""A history longer than max_context: only the rows the predictor attends to are consumed.

The normalisation statistics and the tokenizer used to read every row passed while the predictor
attended to the last max_context tokens, so rows it could not see moved the forecast (upstream
issue #229).  Tiny randomly initialised models, made-up bars.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from model import Kronos, KronosPredictor, KronosTokenizer

CONTEXT, HORIZON = 16, 5


@pytest.fixture()
def predictor():
    torch.manual_seed(0)
    tokenizer = KronosTokenizer(6, 32, 2, 64, 2, 2, 0.0, 0.0, 0.0, 4, 4, 1.0, 1.0, 1.0, 1.0, 4)
    model = Kronos(4, 4, 2, 32, 2, 64, 0.0, 0.0, 0.0, 0.0, True)
    return KronosPredictor(model, tokenizer, device="cpu", max_context=CONTEXT)


def bars(rows, seed=3):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.standard_normal(rows))
    return pd.DataFrame({"open": close + 0.1, "high": close + 0.5, "low": close - 0.5, "close": close,
                         "volume": rng.uniform(1_000, 2_000, rows), "amount": rng.uniform(1e5, 2e5, rows)})


def forecast(predictor, frame, **kwargs):
    index = pd.date_range("2021-03-01", periods=len(frame) + HORIZON, freq="h")
    return predictor.forecast(frame, pd.Series(index[:len(frame)]), pd.Series(index[len(frame):]), HORIZON,
                              sample_count=3, verbose=False, seed=1, **kwargs)


def test_rows_older_than_max_context_do_not_change_the_forecast(predictor):
    recent = bars(48)
    other_past = recent.copy()
    other_past.iloc[:48 - CONTEXT, :4] += 40.0  # only rows the predictor never attends to
    a, b = forecast(predictor, recent), forecast(predictor, other_past)
    assert np.array_equal(a.raw_paths, b.raw_paths)


@pytest.mark.parametrize("use_cache", [False, True])
def test_a_long_history_gives_the_forecast_of_its_last_max_context_rows(predictor, use_cache):
    frame = bars(48)
    index = pd.date_range("2021-03-01", periods=48 + HORIZON, freq="h")
    long_history = forecast(predictor, frame, use_cache=use_cache)
    visible = predictor.forecast(frame.iloc[-CONTEXT:], pd.Series(index[48 - CONTEXT:48]), pd.Series(index[48:]),
                                 HORIZON, sample_count=3, verbose=False, seed=1, use_cache=use_cache)
    assert np.array_equal(long_history.raw_paths, visible.raw_paths)
    series = long_history.metadata["series"][0]
    assert len(series["context_timestamps"]) == CONTEXT
    assert series["context_timestamps"] == visible.metadata["series"][0]["context_timestamps"]
    assert series["normalization"] == visible.metadata["series"][0]["normalization"]
    assert long_history.metadata["cache"] == visible.metadata["cache"]


def test_a_history_within_max_context_keeps_every_row(predictor):
    frame = bars(CONTEXT - 4)
    result = forecast(predictor, frame)
    series = result.metadata["series"][0]
    assert len(series["context_timestamps"]) == CONTEXT - 4
    values = frame[["open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float32)
    assert series["normalization"]["mean"] == values.mean(axis=0).tolist()


def test_mismatched_timestamps_are_still_refused_before_any_row_is_dropped(predictor):
    frame = bars(48)
    index = pd.date_range("2021-03-01", periods=47 + HORIZON, freq="h")
    with pytest.raises(ValueError, match="same number of rows"):
        predictor.predict(frame, pd.Series(index[:47]), pd.Series(index[47:]), HORIZON, verbose=False, seed=1)
