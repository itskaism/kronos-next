"""CPU-only prediction examples with local synthetic bars and stub weights."""

import importlib
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from examples import local_inputs
from model.forecast import ForecastResult


@pytest.fixture
def local_example(tmp_path, monkeypatch):
    frame = pd.DataFrame({
        "timestamps": pd.date_range("2024-01-01", periods=16, freq="h"),
        "open": [10.0] * 16, "high": [12.0] * 16,
        "low": [9.0] * 16, "close": [11.0] * 16,
    })
    csv = tmp_path / "bars.csv"
    frame.to_csv(csv, index=False)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    data = {
        "data_path": str(csv), "split_mode": "time",
        "train_end_time": "2024-01-01 03:00:00",
        "val_end_time": "2024-01-01 11:00:00",
        "test_end_time": "2024-01-01 15:00:00",
        "contract": {
            "instrument": "XAUUSD", "market_type": "otc_spot", "feed": "synthetic",
            "quote_convention": "bid", "price_unit": "USD per troy ounce",
            "timezone": "UTC", "bar_timestamp": "close", "bar_interval": "1h",
            "volume": "absent", "amount": "absent", "missing_feature_encoding": "zero_sentinel",
        },
    }
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"data": data}))
    calls = []
    model = SimpleNamespace(timeframes=("H1",), s1_bits=2, s2_bits=2)  # the pairing check reads the token widths

    def record(name, result):
        def call(**kwargs):
            calls.append((name, kwargs))
            return result(kwargs)
        return call

    def paths(kwargs):
        shape = (1, kwargs["sample_count"], kwargs["pred_len"], 6)
        raw = np.broadcast_to(np.array([10., 12., 9., 11., 0., 0.], dtype=np.float32), shape).copy()
        return ForecastResult(raw, raw.copy(), (pd.DatetimeIndex(kwargs["y_timestamp"]),),
                              {"sampling": {"seed": kwargs["seed"], "sample_count": kwargs["sample_count"]}})

    predictor = SimpleNamespace(
        predict=record("predict", lambda kwargs: object()),
        predict_batch=record("predict_batch", lambda kwargs: [object() for _ in kwargs["df_list"]]),
        forecast=record("forecast", paths),
        model=model, tokenizer=SimpleNamespace(), max_context=512,  # what the request bounds read
    )
    monkeypatch.setattr(local_inputs.KronosTokenizer, "from_pretrained",
                        lambda _, **__: SimpleNamespace(s1_bits=2, s2_bits=2))
    monkeypatch.setattr(local_inputs.Kronos, "from_pretrained", lambda _, **__: model)
    monkeypatch.setattr(local_inputs, "KronosPredictor", lambda *args, **kwargs: predictor)
    argv = ["example", "--config", str(config), "--tokenizer", str(checkpoint),
            "--model", str(checkpoint), "--lookback", "2", "--horizon", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    return SimpleNamespace(calls=calls, model=model, argv=argv, config=config, data=data)


@pytest.mark.parametrize("module_name,batches,methods", [
    ("prediction_example", 1, ["predict", "forecast"]), ("prediction_batch_example", 2, ["predict_batch"]),
    ("prediction_wo_vol_example", 1, ["predict"]),
])
@pytest.mark.parametrize("conditioned", [True, False])
def test_examples_forward_timeframe_and_use_validation_windows(local_example, monkeypatch, capsys, module_name, batches,
                                                               methods, conditioned):
    fixture = local_example
    if conditioned:
        fixture.argv.extend(["--timeframe", "H1"])
    else:
        fixture.model.timeframes = ()
    module = importlib.import_module("examples." + module_name)
    shown = []
    monkeypatch.setattr(module, "show_prediction", lambda frame, *args, **kwargs: shown.append(frame))
    module.main()
    assert [name for name, _ in fixture.calls] == methods
    assert len(shown) == batches
    for _, call in fixture.calls:
        if batches == 1:
            assert call.get("timeframe") == ("H1" if conditioned else None)
            histories, futures = [call["x_timestamp"]], [call["y_timestamp"]]
        else:
            assert call.get("timeframes") == (["H1", "H1"] if conditioned else None)
            histories, futures = call["x_timestamp_list"], call["y_timestamp_list"]
        for index, (history, future) in enumerate(zip(histories, futures)):
            expected = pd.date_range("2024-01-01 04:00:00", periods=8, freq="h", tz="UTC")[index * 4:(index + 1) * 4]
            assert pd.DatetimeIndex(history).equals(expected[:2])
            assert pd.DatetimeIndex(future).equals(expected[2:])
            assert pd.DatetimeIndex(shown[index]["timestamps"]).equals(expected)
        assert call["provenance"]["partition"] == "validation"
    output = capsys.readouterr().out.lower()
    assert "validation partition" in output
    assert "held-out" not in output


def test_conditioned_example_requires_timeframe(local_example, capsys):
    with pytest.raises(SystemExit) as error:
        local_inputs.prediction_inputs("fixture")
    assert error.value.code == 2
    assert "--timeframe is required" in capsys.readouterr().err
    assert not local_example.calls


def test_example_cannot_borrow_rows_outside_validation(local_example, capsys):
    local_example.model.timeframes = ()
    local_example.data["val_end_time"] = "2024-01-01 05:00:00"
    local_example.config.write_text(yaml.safe_dump({"data": local_example.data}))
    with pytest.raises(SystemExit) as error:
        local_inputs.prediction_inputs("fixture")
    assert error.value.code == 2
    assert "validation" in capsys.readouterr().err.lower()
    assert not local_example.calls


def test_prediction_example_keeps_the_requested_number_of_paths(local_example, monkeypatch):
    local_example.model.timeframes = ()
    local_example.argv.extend(["--samples", "3"])
    module = importlib.import_module("examples.prediction_example")
    monkeypatch.setattr(module, "show_prediction", lambda *args, **kwargs: None)
    module.main()
    assert [(name, call["sample_count"]) for name, call in local_example.calls] == [("predict", 1), ("forecast", 3)]


def test_examples_refuse_a_sample_count_that_is_not_positive(local_example, capsys):
    local_example.model.timeframes = ()
    local_example.argv.extend(["--samples", "0"])
    with pytest.raises(SystemExit) as error:
        local_inputs.prediction_inputs("fixture")
    assert error.value.code == 2
    assert "--samples" in capsys.readouterr().err


def test_examples_refuse_a_released_predictor_with_the_other_released_tokenizer(local_example, tmp_path, capsys):
    local_example.model.timeframes = ()
    tokenizer = tmp_path / "models--NeoQuasar--Kronos-Tokenizer-2k" / "snapshots" / "a"
    predictor = tmp_path / "models--NeoQuasar--Kronos-small" / "snapshots" / "b"
    for directory in (tokenizer, predictor):
        directory.mkdir(parents=True)
    argv = local_example.argv
    argv[argv.index("--tokenizer") + 1], argv[argv.index("--model") + 1] = str(tokenizer), str(predictor)
    with pytest.raises(SystemExit) as error:
        local_inputs.prediction_inputs("fixture")
    assert error.value.code == 2
    assert "Kronos-small was released with Kronos-Tokenizer-base, not with Kronos-Tokenizer-2k" in capsys.readouterr().err
