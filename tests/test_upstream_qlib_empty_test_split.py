"""An empty Qlib test split is reported where it arises.

Upstream issues #107 and #158: with test frames that hold no complete window the backtest script ran
zero inference batches and failed much later, in plotting, with "no numeric data to plot".  Qlib is replaced by stand-ins; the bars are made up.
"""
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = types.SimpleNamespace(lookback_window=6, predict_window=2, clip=5.0,
                               feature_list=["open", "high", "low", "close", "vol", "amt"],
                               time_feature_list=["minute", "hour", "weekday", "day", "month"])


@pytest.fixture()
def qlib_test(monkeypatch):
    anything = types.SimpleNamespace
    stand_ins = {
        "qlib": anything(init=lambda **_: None),
        "qlib.config": anything(REG_CN="cn"),
        "qlib.backtest": anything(backtest=None, executor=None, CommonInfrastructure=None),
        "qlib.contrib": anything(),
        "qlib.contrib.evaluate": anything(risk_analysis=None),
        "qlib.contrib.strategy": anything(TopkDropoutStrategy=None),
        "qlib.utils": anything(flatten_dict=None),
        "qlib.utils.time": anything(Freq=None),
        "config": anything(Config=lambda: CONFIG),
    }
    for name, module in stand_ins.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "path", list(sys.path))  # the script appends "../"; keep that out of the session
    spec = importlib.util.spec_from_file_location("upstream_qlib_test", ROOT / "finetune" / "qlib_test.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frame(rows: int) -> pd.DataFrame:
    rng = np.random.default_rng(rows)
    index = pd.DatetimeIndex(pd.bdate_range("2021-01-04", periods=rows), name="datetime")
    return pd.DataFrame(rng.uniform(10, 20, (rows, 6)).astype(np.float32), index=index, columns=CONFIG.feature_list)


def test_a_split_without_any_complete_window_is_refused_with_the_cause(qlib_test):
    with pytest.raises(ValueError, match="no complete window") as error:
        qlib_test.QlibTestDataset(data={"AAA": frame(0), "BBB": frame(7)}, config=CONFIG)
    message = str(error.value)
    assert "2 instrument(s)" in message and "7 rows" in message and "= 8 rows" in message
    assert "test_time_range" in message


def test_no_instruments_at_all_is_refused_too(qlib_test):
    with pytest.raises(ValueError, match="no complete window"):
        qlib_test.QlibTestDataset(data={}, config=CONFIG)


def test_one_complete_window_is_enough(qlib_test):
    dataset = qlib_test.QlibTestDataset(data={"AAA": frame(3), "BBB": frame(9)}, config=CONFIG)
    assert len(dataset) == 2  # 9 rows hold two windows of 8
    x, x_stamp, y_stamp, mean, std, last_close, symbol, timestamp = dataset[0]
    assert x.shape == (6, 6) and x_stamp.shape == (6, 5) and y_stamp.shape == (2, 5) and symbol == "BBB"
