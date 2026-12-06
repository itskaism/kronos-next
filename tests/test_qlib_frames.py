"""Qlib dataset files are data-only: written and read without pickle.

Upstream reports shiyu-coder/Kronos issues 216 and 377. The old-format files
are refused with a conversion command, which is opt-in.
"""
import importlib.util
import os
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from finetune.convert_legacy_dataset import main as convert_main
from finetune.qlib_frames import LegacyFormatError, frames_path, load_frames, save_frames

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["open", "high", "low", "close", "vol", "amt"]
COMMAND = "python -m finetune.convert_legacy_dataset --i-created-this-file"


class Payload:
    """Unpickling this object creates a marker file: evidence that the file's code ran."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return os.mkdir, (self.marker,)


def bars(rows, dtype=np.float32, seed=0, freq=None):
    rng = np.random.default_rng(seed)
    index = pd.DatetimeIndex(pd.bdate_range("2021-01-04", periods=rows), freq=freq, name="datetime")
    frame = pd.DataFrame(rng.uniform(10, 20, (rows, len(FEATURES))).astype(dtype), index=index, columns=FEATURES)
    frame.columns.name = "field"
    return frame


def mixed_frame():
    index = pd.Index(np.arange(5, dtype=np.int64) * 3, name="step")
    return pd.DataFrame({
        "price": np.linspace(1, 2, 5, dtype=np.float64),
        "count": np.arange(5, dtype=np.int64),
        "flag": np.array([True, False, True, True, False]),
        "small": np.arange(5, dtype=np.float32) / 7,
        "when": pd.date_range("2024-01-01", periods=5, freq="h").to_numpy(),
    }, index=index)


def predictions():
    # The shape qlib_test.generate_predictions builds with pivot_table.
    records = pd.DataFrame({
        "datetime": pd.to_datetime(["2024-07-01", "2024-07-01", "2024-07-02", "2024-07-03"]),
        "instrument": ["SH600000", "SZ000001", "SH600000", "SZ000001"],
        "score": [0.1, -0.2, 0.3, 0.05],
    })
    return records.pivot_table(index="datetime", columns="instrument", values="score").sort_index()


def assert_same(loaded, frames):
    assert list(loaded) == list(frames)
    for name, frame in frames.items():
        result = loaded[name]
        pd.testing.assert_frame_equal(result, frame, check_exact=True, check_freq=True)
        assert list(result.dtypes) == list(frame.dtypes)
        assert list(result.columns) == list(frame.columns)
        assert result.columns.name == frame.columns.name
        assert result.index.name == frame.index.name
        assert type(result.index) is type(frame.index)


def test_frames_round_trip_values_dtypes_index_and_order(tmp_path):
    frames = {
        "SZ000002": bars(30, np.float32, seed=1),
        "SH600000": bars(12, np.float64, seed=2, freq="B"),
        "EMPTY": bars(0, np.float32),
        "SH600001": bars(7, np.float32, seed=3)[["close", "open", "amt", "vol", "high", "low"]],
        "MIXED": mixed_frame(),
        "SZ000001": bars(30, np.float32, seed=4),
    }
    path = tmp_path / "train_data.npz"
    save_frames(path, frames)
    assert_same(load_frames(path), frames)
    with np.load(path, allow_pickle=False) as archive:
        assert all(archive[key].dtype != object for key in archive.files)


def test_predictions_round_trip(tmp_path):
    frames = {"mean": predictions(), "last": predictions() * 2}
    save_frames(tmp_path / "predictions.npz", frames)
    assert_same(load_frames(tmp_path / "predictions.npz"), frames)


@pytest.mark.parametrize("frame,match", [
    (pd.DataFrame({"name": ["a", "b"]}), "unsupported dtype"),
    (pd.DataFrame({1: [1.0, 2.0]}), "column labels must be strings"),
    (pd.DataFrame({"x": [1.0]}, index=pd.Index(["a"])), "index dtype"),
    (pd.DataFrame({"x": [1.0]}, index=pd.DatetimeIndex(["2024-01-01"], tz="UTC")), "timezone"),
])
def test_object_data_is_refused_rather_than_stored(tmp_path, frame, match):
    with pytest.raises(ValueError, match=match):
        save_frames(tmp_path / "bad.npz", {"bad": frame})
    assert not (tmp_path / "bad.npz").exists()


def write_legacy(path, marker):
    with open(path, "wb") as stream:
        pickle.dump({"AAA": bars(3), "payload": Payload(marker)}, stream)


def test_old_split_file_is_refused_without_running_it(tmp_path, monkeypatch):
    from finetune import dataset as module

    marker = tmp_path / "code-ran"
    legacy = tmp_path / "train_data.pkl"
    write_legacy(legacy, marker)
    config = types.SimpleNamespace(dataset_path=str(tmp_path), n_train_iter=10)
    monkeypatch.setattr(module, "Config", lambda: config)
    with pytest.raises(LegacyFormatError) as error:
        module.QlibDataset("train")
    assert f"{COMMAND} {legacy}" in str(error.value)
    with pytest.raises(LegacyFormatError, match="convert_legacy_dataset"):
        load_frames(legacy)
    # The same bytes under the new name are refused as well.
    renamed = tmp_path / "val_data.npz"
    renamed.write_bytes(legacy.read_bytes())
    with pytest.raises(LegacyFormatError, match="convert_legacy_dataset"):
        load_frames(renamed)
    assert not marker.exists()


def test_an_archive_with_an_object_entry_is_refused_without_running_it(tmp_path):
    path = tmp_path / "train_data.npz"
    save_frames(path, {"AAA": bars(3)})
    with np.load(path) as archive:
        arrays = {key: archive[key] for key in archive.files}
    marker = tmp_path / "code-ran"
    arrays["s0_index"] = np.array([Payload(marker)] * 3, dtype=object)
    with open(path, "wb") as stream:
        np.savez(stream, **arrays)
    with pytest.raises(ValueError, match="allow_pickle"):
        load_frames(path)
    assert not marker.exists()


def test_new_file_wins_over_a_leftover_old_file(tmp_path):
    write_legacy(tmp_path / "test_data.pkl", tmp_path / "code-ran")
    save_frames(tmp_path / "test_data.npz", {"AAA": bars(4)})
    assert frames_path(tmp_path, "test_data") == tmp_path / "test_data.npz"
    assert list(load_frames(frames_path(tmp_path, "test_data"))) == ["AAA"]


def test_converter_is_opt_in_and_says_it_runs_the_pickle(tmp_path, capsys):
    with pytest.raises(SystemExit) as stopped:
        convert_main(["--help"])
    assert stopped.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "this runs the pickle" in help_text
    assert "only on files you created yourself" in help_text

    marker = tmp_path / "code-ran"
    legacy = tmp_path / "val_data.pkl"
    write_legacy(legacy, marker)
    with pytest.raises(SystemExit) as stopped:
        convert_main([str(legacy)])
    assert stopped.value.code == 2
    assert "--i-created-this-file" in capsys.readouterr().err
    assert not marker.exists()
    assert not legacy.with_suffix(".npz").exists()


def test_converter_turns_an_old_file_into_the_new_format(tmp_path):
    frames = {"SZ000001": bars(9, seed=5), "SH600000": bars(11, np.float64, seed=6, freq="B")}
    legacy = tmp_path / "train_data.pkl"
    with open(legacy, "wb") as stream:
        pickle.dump(frames, stream)
    assert convert_main(["--i-created-this-file", str(legacy)]) == 0
    assert_same(load_frames(frames_path(tmp_path, "train_data")), frames)
    with pytest.raises(FileExistsError):
        convert_main(["--i-created-this-file", str(legacy)])


def test_preprocess_writes_the_new_format(tmp_path, monkeypatch):
    config = types.SimpleNamespace(
        dataset_path=str(tmp_path / "processed"),
        train_time_range=["2021-01-04", "2021-01-22"],
        val_time_range=["2021-01-18", "2021-02-05"],
        test_time_range=["2021-02-01", "2021-02-26"],
    )
    stand_ins = {
        "qlib": types.SimpleNamespace(init=lambda **_: None),
        "qlib.config": types.SimpleNamespace(REG_CN="cn"),
        "qlib.data": types.SimpleNamespace(D=None),
        "qlib.data.dataset": types.SimpleNamespace(),
        "qlib.data.dataset.loader": types.SimpleNamespace(QlibDataLoader=None),
        "config": types.SimpleNamespace(Config=lambda: config),
    }
    for name, module in stand_ins.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("qlib_preprocess_format", ROOT / "finetune" / "qlib_data_preprocess.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    preprocessor = module.QlibDataPreprocessor()
    preprocessor.data = {"SZ000001": bars(40, seed=7), "SH600000": bars(40, np.float64, seed=8)}
    preprocessor.prepare_dataset()

    written = sorted(path.name for path in Path(config.dataset_path).iterdir())
    assert written == ["test_data.npz", "train_data.npz", "val_data.npz"]
    for split, (start, end) in [("train", config.train_time_range), ("val", config.val_time_range),
                                ("test", config.test_time_range)]:
        expected = {symbol: frame[(frame.index >= start) & (frame.index <= end)]
                    for symbol, frame in preprocessor.data.items()}
        assert_same(load_frames(frames_path(config.dataset_path, f"{split}_data")), expected)


def load_backtest_script(monkeypatch, config):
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
        "config": anything(Config=lambda: config),
    }
    for name, module in stand_ins.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "path", list(sys.path))  # the script appends "../"
    spec = importlib.util.spec_from_file_location("qlib_backtest_format", ROOT / "finetune" / "qlib_test.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def backtest_config(tmp_path):
    return types.SimpleNamespace(
        dataset_path=str(tmp_path / "processed"), backtest_result_path=str(tmp_path / "results"),
        backtest_save_folder_name="run", finetuned_tokenizer_path="unused", finetuned_predictor_path="unused",
        max_context=8, predict_window=2, clip=5.0, inference_T=1.0, inference_top_k=0, inference_top_p=0.9,
        inference_sample_count=1, backtest_batch_size=1)


def test_backtest_reads_the_test_split_and_keeps_predictions_in_the_new_format(tmp_path, monkeypatch):
    config = backtest_config(tmp_path)
    script = load_backtest_script(monkeypatch, config)
    test_data = {"SZ000001": bars(10, seed=9), "SH600000": bars(10, seed=10)}
    Path(config.dataset_path).mkdir()
    save_frames(Path(config.dataset_path) / "test_data.npz", test_data)
    signals = {"mean": predictions(), "last": predictions() - 1}
    seen = {}

    def generate(run_config, data):
        seen["test_data"] = data
        return signals

    class Backtest:
        def __init__(self, _config):
            pass

        def run_and_plot_results(self, received):
            seen["signals"] = received

    monkeypatch.setattr(script, "generate_predictions", generate)
    monkeypatch.setattr(script, "QlibBacktest", Backtest)
    monkeypatch.setattr(sys, "argv", ["qlib_test.py", "--device", "cpu"])
    script.main()
    assert_same(seen["test_data"], test_data)
    assert_same(seen["signals"], signals)
    assert sorted(path.name for path in (tmp_path / "results" / "run").iterdir()) == ["predictions.npz"]


def test_backtest_refuses_an_old_test_split(tmp_path, monkeypatch):
    config = backtest_config(tmp_path)
    script = load_backtest_script(monkeypatch, config)
    marker = tmp_path / "code-ran"
    Path(config.dataset_path).mkdir()
    legacy = Path(config.dataset_path) / "test_data.pkl"
    write_legacy(legacy, marker)
    monkeypatch.setattr(sys, "argv", ["qlib_test.py", "--device", "cpu"])
    with pytest.raises(LegacyFormatError) as error:
        script.main()
    assert f"{COMMAND} {legacy}" in str(error.value)
    assert not marker.exists()
