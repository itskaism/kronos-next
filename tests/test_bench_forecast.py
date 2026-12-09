"""The forecast benchmark runs on random weights without a checkpoint or network."""
import json

import numpy as np
import pytest

from scripts import bench_forecast
from scripts.bench_forecast import main, request
from model import KronosPredictor
from tests.test_core_numerics import tiny_pair


def test_random_init_benchmark_reports_timings(capsys):
    report = main(["--random-init", "--device", "cpu", "--context", "6", "--horizon", "2",
                   "--samples", "2", "--repeats", "2", "--warmup", "1", "--cache", "on", "--json"])
    assert json.loads(capsys.readouterr().out) == report
    assert report["weights"] == "random-init" and report["repeats"] == 2
    assert 0 < report["min_s"] <= report["median_s"]
    assert report["spread_s"] >= 0


def test_request_splits_the_synthetic_series_at_the_context():
    frame, x_timestamp, y_timestamp = request(5, 3)
    assert list(frame.columns) == ["open", "high", "low", "close", "volume", "amount"]
    assert len(frame) == len(x_timestamp) == 5 and len(y_timestamp) == 3
    assert x_timestamp.iloc[-1] < y_timestamp.iloc[0]


@pytest.mark.parametrize("cache", ["on", "off"])
def test_profile_is_an_additional_ordinary_call(monkeypatch, capsys, cache):
    monkeypatch.setattr(bench_forecast, "load_models", lambda args: tiny_pair())
    report = main(["--device", "cpu", "--context", "3", "--horizon", "3",
                   "--max-context", "8", "--samples", "2", "--batch", "2", "--repeats", "3",
                   "--warmup", "1", "--cache", cache, "--profile", "--json"])
    assert json.loads(capsys.readouterr().out) == report
    assert report["mode"] == "ordinary"
    assert len(report["seconds"]) == report["p95_sample_count"] == 3
    stages = report["profile"]["stages"]
    assert stages["tokenize"]["calls"] == stages["detokenize"]["calls"] == 1
    assert stages["prefill"]["calls"] == 1
    assert stages["decode"]["calls"] == 2
    assert all(stage["total_s"] >= 0 for stage in stages.values())
    assert set(report["setup"]) == {"model_load_s"}


def test_stage_instrumentation_preserves_paths_and_restores_methods():
    model, tokenizer = tiny_pair()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=8)
    args = request(3, 2)
    options = dict(pred_len=2, sample_count=2, seed=81, use_cache=True, verbose=False)
    expected = predictor.forecast(*args, **options)
    original = tokenizer.encode
    with bench_forecast.stage_profile(predictor, "cpu"):
        actual = predictor.forecast(*args, **options)
    np.testing.assert_array_equal(actual.raw_paths, expected.raw_paths)
    assert actual.metadata == expected.metadata
    assert tokenizer.encode == original
    with pytest.raises(RuntimeError, match="stop diagnostic"):
        with bench_forecast.stage_profile(predictor, "cpu"):
            raise RuntimeError("stop diagnostic")
    assert tokenizer.encode == original


def test_json_report_keeps_checkpoint_loader_messages_on_stderr(monkeypatch, capsys):
    def load(args):
        print("Loading weights from local directory")
        return tiny_pair()
    monkeypatch.setattr(bench_forecast, "load_models", load)
    result = main(["--device", "cpu", "--context", "3", "--horizon", "1", "--samples", "1",
                   "--warmup", "0", "--repeats", "1", "--json"])
    captured = capsys.readouterr()
    assert json.loads(captured.out) == result
    assert "Loading weights" in captured.err
