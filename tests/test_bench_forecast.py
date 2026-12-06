"""The forecast benchmark runs on random weights without a checkpoint or network."""
import json

from scripts.bench_forecast import main, request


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
