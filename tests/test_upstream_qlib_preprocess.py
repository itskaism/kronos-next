"""Qlib preprocessing without a dense copy of the whole universe.

Upstream issue #161: preprocessing stalls in ``data_df.stack().unstack(level=1)``; upstream pull request
#361 proposed reading one instrument at a time.  Qlib itself is not needed: its loader is replaced by one
that returns made-up bars, and the old algorithm is kept here as the reference the new output must equal.
"""
import importlib.util
import sys
import tracemalloc
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["open", "close", "high", "low", "volume", "vwap"]
FEATURES = ["open", "high", "low", "close", "vol", "amt"]
LOOKBACK, PREDICT = 6, 2


def made_up_bars(instruments, dates_of, seed=0, dtype=np.float32):
    rng = np.random.default_rng(seed)
    frames = []
    for name in instruments:
        dates = dates_of(name)
        values = rng.uniform(10, 20, (len(dates), len(FIELDS))).astype(dtype)
        frame = pd.DataFrame(values, columns=[f"${field}" for field in FIELDS],
                             index=pd.MultiIndex.from_product([dates, [name]], names=["datetime", "instrument"]))
        frames.append(frame)
    return pd.concat(frames).sort_index()


def old_algorithm(data_df, minimum_rows):
    """The loop this change replaces (finetune/qlib_data_preprocess.py before it), kept as the reference."""
    data = {}
    data_df = data_df.stack().unstack(level=1)
    for symbol in list(data_df.columns):
        symbol_df = data_df[symbol].reset_index().rename(columns={"level_1": "field"})
        symbol_df = pd.pivot(symbol_df, index="datetime", columns="field", values=symbol)
        symbol_df = symbol_df.rename(columns={f"${field}": field for field in FIELDS})
        symbol_df["vol"] = symbol_df["volume"]
        symbol_df["amt"] = (symbol_df["open"] + symbol_df["high"] + symbol_df["low"] + symbol_df["close"]) / 4 * symbol_df["vol"]
        symbol_df = symbol_df[FEATURES].dropna()
        if len(symbol_df) >= minimum_rows:
            data[symbol] = symbol_df
    return data


@pytest.fixture()
def preprocess(monkeypatch):
    """Run the real load_qlib_data on a frame served by a stand-in for Qlib's loader."""
    def run(frame):
        # Qlib's calendar is an object array of timestamps.
        calendar = np.array(sorted(frame.index.get_level_values("datetime").unique()), dtype=object)
        config = types.SimpleNamespace(
            instrument="made-up", qlib_data_path="unused", feature_list=list(FEATURES),
            lookback_window=LOOKBACK, predict_window=PREDICT,
            dataset_begin_time=str(calendar[0]), dataset_end_time=str(calendar[-1]))

        class Loader:
            def __init__(self, config):
                assert config == [f"${field}" for field in FIELDS]

            def load(self, instrument, start, end):
                return frame

        stand_ins = {
            "qlib": types.SimpleNamespace(init=lambda **_: None),
            "qlib.config": types.SimpleNamespace(REG_CN="cn"),
            "qlib.data": types.SimpleNamespace(D=types.SimpleNamespace(calendar=lambda: calendar)),
            "qlib.data.dataset": types.SimpleNamespace(),
            "qlib.data.dataset.loader": types.SimpleNamespace(QlibDataLoader=Loader),
            "config": types.SimpleNamespace(Config=lambda: config),
        }
        for name, module in stand_ins.items():
            monkeypatch.setitem(sys.modules, name, module)
        spec = importlib.util.spec_from_file_location("upstream_qlib_data_preprocess", ROOT / "finetune" / "qlib_data_preprocess.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        preprocessor = module.QlibDataPreprocessor()
        preprocessor.load_qlib_data()
        return preprocessor.data
    return run


def sparse_frame(dtype=np.float32):
    days = pd.bdate_range("2021-01-04", periods=40)
    spans = {"AAA": days[:30], "BBB": days[5:40], "CCC": days[10:14], "DDD": days[::2]}  # CCC is too short
    frame = made_up_bars(["DDD", "BBB", "AAA", "CCC"], spans.__getitem__, dtype=dtype)
    frame.iloc[7, 0] = np.nan      # one missing open
    frame.iloc[40, 4] = np.nan     # one missing volume
    frame.iloc[55, 5] = np.nan     # a missing vwap does not remove a row: vwap is not a feature
    return frame


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_output_equals_the_old_algorithm(preprocess, dtype):
    frame = sparse_frame(dtype)
    expected = old_algorithm(frame, LOOKBACK + PREDICT + 1)
    result = preprocess(frame)
    assert list(result) == list(expected) == ["AAA", "BBB", "DDD"]
    for symbol in expected:
        pd.testing.assert_frame_equal(result[symbol], expected[symbol], check_exact=True)
        assert result[symbol].index.name == "datetime" and result[symbol].columns.name == "field"


def test_index_order_does_not_matter(preprocess):
    frame = sparse_frame()
    expected = old_algorithm(frame, LOOKBACK + PREDICT + 1)
    result = preprocess(frame.swaplevel().sort_index())
    assert list(result) == list(expected)
    for symbol in expected:
        pd.testing.assert_frame_equal(result[symbol], expected[symbol], check_exact=True)


def test_the_loaded_frame_is_never_stacked(preprocess, monkeypatch):
    def refuse(self, *args, **kwargs):
        raise AssertionError("DataFrame.stack() builds the dense copy this change removes")

    frame = sparse_frame()
    monkeypatch.setattr(pd.DataFrame, "stack", refuse)
    assert sorted(preprocess(frame)) == ["AAA", "BBB", "DDD"]


def test_duplicate_rows_are_refused(preprocess):
    frame = sparse_frame()
    with pytest.raises(ValueError, match="duplicate"):
        preprocess(pd.concat([frame, frame.iloc[:1]]))


def test_peak_memory_stays_near_the_size_of_the_data(preprocess):
    """150 instruments on disjoint dates: the old dense intermediate is 150 times the data."""
    count, rows = 150, 20
    days = pd.bdate_range("2015-01-01", periods=count * rows)
    names = [f"S{i:03d}" for i in range(count)]
    frame = made_up_bars(names, lambda name: days[int(name[1:]) * rows:(int(name[1:]) + 1) * rows])

    def peak(function):
        tracemalloc.start()
        try:
            result = function()
            return tracemalloc.get_traced_memory()[1], result
        finally:
            tracemalloc.stop()

    old_peak, expected = peak(lambda: old_algorithm(frame, LOOKBACK + PREDICT + 1))
    new_peak, result = peak(lambda: preprocess(frame))
    assert list(result) == list(expected) and len(result) == count
    assert new_peak * 5 < old_peak, (new_peak, old_peak)
