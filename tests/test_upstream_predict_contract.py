"""predict and predict_batch keep upstream's return shape; forecast and forecast_batch return the paths.

The call is the one in upstream's README, run on a tiny randomly initialised model without network.
"""
import numpy as np
import pandas as pd
import torch

from model import KronosPredictor
from model.forecast import ForecastResult
from tests.test_core_numerics import tiny_pair

COLUMNS = ["open", "high", "low", "close", "volume", "amount"]
LOOKBACK, PRED_LEN = 12, 4


def bars(seed):
    rng = np.random.default_rng(seed)
    close = 50 + np.cumsum(rng.standard_normal(LOOKBACK + PRED_LEN))
    return pd.DataFrame({"timestamps": pd.date_range("2025-03-03 09:30", periods=len(close), freq="5min"),
                         "open": close + 0.1, "high": close + 0.6, "low": close - 0.6, "close": close,
                         "volume": rng.uniform(100, 200, len(close)), "amount": rng.uniform(1e4, 2e4, len(close))})


def predictor():
    torch.manual_seed(5)
    model, tokenizer = tiny_pair()
    return KronosPredictor(model, tokenizer, device="cpu", max_context=32)


def test_the_upstream_readme_call_returns_a_dataframe():
    df = bars(1)
    x_df = df.loc[:LOOKBACK - 1, COLUMNS]
    x_timestamp = df.loc[:LOOKBACK - 1, "timestamps"]
    y_timestamp = df.loc[LOOKBACK:LOOKBACK + PRED_LEN - 1, "timestamps"]
    pred_df = predictor().predict(df=x_df, x_timestamp=x_timestamp, y_timestamp=y_timestamp, pred_len=PRED_LEN,
                                  T=1.0, top_p=0.9, sample_count=1)
    assert isinstance(pred_df, pd.DataFrame)
    assert list(pred_df.columns) == COLUMNS
    assert list(pred_df.index) == list(y_timestamp)
    assert len(pred_df["close"]) == PRED_LEN and np.isfinite(pred_df.to_numpy()).all()


def test_predict_equals_the_mean_of_the_repaired_forecast_paths():
    df = bars(2)
    args = (df.loc[:LOOKBACK - 1, COLUMNS], df.loc[:LOOKBACK - 1, "timestamps"],
            df.loc[LOOKBACK:, "timestamps"], PRED_LEN)
    kronos = predictor()
    result = kronos.forecast(*args, sample_count=3, verbose=False, seed=7)
    assert isinstance(result, ForecastResult) and result.raw_paths.shape == (1, 3, PRED_LEN, 6)
    pd.testing.assert_frame_equal(kronos.predict(*args, sample_count=3, verbose=False, seed=7), result.mean_frame())


def test_predict_batch_returns_one_dataframe_per_series():
    frames = [bars(3), bars(4)]
    histories = [frame.loc[:LOOKBACK - 1, COLUMNS] for frame in frames]
    x_timestamps = [frame.loc[:LOOKBACK - 1, "timestamps"] for frame in frames]
    y_timestamps = [frame.loc[LOOKBACK:, "timestamps"] for frame in frames]
    kronos = predictor()
    pred_dfs = kronos.predict_batch(df_list=histories, x_timestamp_list=x_timestamps, y_timestamp_list=y_timestamps,
                                    pred_len=PRED_LEN, T=1.0, top_p=0.9, sample_count=2, verbose=False, seed=11)
    result = kronos.forecast_batch(histories, x_timestamps, y_timestamps, PRED_LEN, T=1.0, top_p=0.9,
                                   sample_count=2, verbose=False, seed=11)
    assert isinstance(pred_dfs, list) and len(pred_dfs) == 2
    for i, pred_df in enumerate(pred_dfs):
        assert isinstance(pred_df, pd.DataFrame) and list(pred_df.columns) == COLUMNS
        assert list(pred_df.index) == list(y_timestamps[i])
        pd.testing.assert_frame_equal(pred_df, result.mean_frame(i))
