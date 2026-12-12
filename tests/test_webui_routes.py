"""Offline Web UI boundary regressions with real Flask, charting and file I/O."""

import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from webui import persistence, safe_files, windowing
from model.forecast import ForecastResult
from kronos_ops.forecast_receipt import ForecastReceiptStore

web_app = importlib.import_module("webui.app")


class RecordingPredictor:
    """Isolate HTTP/window/persistence behavior from model weights and inference."""

    max_context = 4
    device = "cpu"

    def __init__(self):
        self.calls = []

    def forecast(self, **kwargs):
        self.calls.append(kwargs)
        paths = np.tile([12.0, 14.0, 1.0, 13.0, 0.0, 0.0], (1, kwargs["sample_count"], kwargs["pred_len"], 1))
        return ForecastResult(
            raw_paths=paths, repaired_paths=paths.copy(),
            timestamps=[pd.DatetimeIndex(kwargs["y_timestamp"])],
            metadata={"fixture": "HTTP boundary only"},
        )


@pytest.fixture
def web(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    frame = pd.DataFrame(
        {
            "timestamps": pd.date_range("2024-01-01", periods=12, freq="h"),
            "open": [10.0 + i for i in range(12)],
            "high": [12.0 + i for i in range(12)],
            "low": [2.0] * 12,
            "close": [11.0 + i for i in range(12)],
        }
    )
    source = data_dir / "prices.csv"
    frame.to_csv(source, index=False)
    results_dir = tmp_path / "results"
    predictor = RecordingPredictor()
    monkeypatch.setattr(web_app, "MODEL_AVAILABLE", True)
    monkeypatch.setattr(web_app, "predictor", predictor)
    monkeypatch.setattr(web_app, "model", None)
    monkeypatch.setattr(web_app, "_loaded_model_identity", None)
    monkeypatch.setattr(web_app, "_loaded_model_key", "kronos-small")
    monkeypatch.setattr(web_app, "_model_load_sequence", 0)
    monkeypatch.setitem(web_app.app.config, "KRONOS_DATA_DIR", str(data_dir))
    monkeypatch.setitem(web_app.app.config, "KRONOS_TRAINING_STATE_DIR", str(tmp_path / "training-state"))
    monkeypatch.setattr(persistence, "_default_results_dir", lambda: results_dir)
    monkeypatch.delenv("KRONOS_FORECAST_RECEIPTS_DIR", raising=False)
    monkeypatch.setenv("KRONOS_SAVE_PREDICTIONS", "true")
    monkeypatch.setenv("KRONOS_PREDICTION_RESULTS_MAX_FILES", "100")
    monkeypatch.setitem(web_app.app.config, "TESTING", True)
    with web_app.app.test_client() as client:
        yield SimpleNamespace(
            client=client,
            data_dir=data_dir,
            source=source,
            frame=frame,
            results_dir=results_dir,
            predictor=predictor,
            request={
                "file_path": "prices.csv",
                "lookback": 4,
                "pred_len": 3,
                "sample_count": 1,
                "start_date": "2024-01-01T00:00:00",
            },
        )


@pytest.mark.skipif(not os.environ.get('KRONOS_TEST_NATIVE_WEB'), reason='requires released weights and native wheel')
def test_native_registered_web_load_predict_and_receipt(web, monkeypatch):
    from webui import native_forecast
    from kronos_ops.native_engine import NativeForecastEngine
    monkeypatch.setenv('KRONOS_WEB_FORECAST_BACKEND', 'native')
    key = os.environ.get('KRONOS_NATIVE_WEB_KEY', 'kronos-small')
    device = os.environ.get('KRONOS_TEST_NATIVE_DEVICE', 'cpu')
    if root := os.environ.get('KRONOS_WEB_TEST_SNAPSHOT'):
        def verified_snapshot(*, repo_id, revision, allow_patterns):
            assert revision == web_app.PINNED_HUB_REVISIONS[repo_id]
            return Path(root) / ('tokenizer' if 'Tokenizer' in repo_id else 'checkpoint')
        monkeypatch.setattr(native_forecast, 'snapshot_download', verified_snapshot)
    body = {'model_key': key, 'device': device}
    loaded = web.client.post('/api/load-model', json=body)
    assert loaded.status_code == 200, loaded.json
    status = web.client.get('/api/model-status').json
    assert status['current_model'] == {'name': 'NativeForecastEngine', 'device': device}
    assert status['checkpoint_identity']['model']['repo_id'] == web_app.AVAILABLE_MODELS[key]['model_id']
    pred = web.client.post('/api/predict', json={**web.request, 'model_key': key})
    assert pred.status_code == 200, pred.json
    saved = ForecastReceiptStore(web.results_dir).load(pred.json['receipt_id'])
    meta = saved['forecast']['metadata']
    assert meta['backend'] == 'native_libtorch' and meta['sampling']['generator'] == 'native_splitmix64_inverse_cdf'
    assert saved['actual_data'] == pred.json['actual_data'] and saved['forecast'] == pred.json['forecast']
    monkeypatch.setattr(NativeForecastEngine, 'loaded_files', property(lambda self: {}))
    denied = web.client.post('/api/load-model', json=body)
    assert denied.status_code == 500 and web.client.get('/api/model-status').json == status


def _reject_nonfinite(value):
    raise AssertionError(f"Non-finite JSON constant: {value}")


def _strict_json(text):
    return json.loads(text, parse_constant=_reject_nonfinite)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_flask_json_provider_rejects_nonfinite_numbers(web, value):
    with pytest.raises(ValueError):
        web_app.app.json.dumps({"value": value})


@pytest.mark.parametrize("actual_low", [0.0, 2.0])
def test_prediction_saves_canonical_paths_and_exact_actuals(web, actual_low):
    web.frame["low"] = actual_low
    web.frame.to_csv(web.source, index=False)

    response = web.client.post("/api/predict", json=web.request)

    assert response.status_code == 200
    body = _strict_json(response.get_data(as_text=True))
    assert body["success"] is True
    assert body["has_comparison"] is True
    paths = list(web.results_dir.glob("*.json"))
    assert len(paths) == 1
    saved = ForecastReceiptStore(web.results_dir).load(body["receipt_id"])
    assert saved["forecast"] == body["forecast"]
    assert saved["summary"] == body["summary"]
    assert saved["forecast"]["raw_paths"][0][0][0][2] == 1.0
    assert saved["actual_data"][0]["low"] == actual_low
    continuity = saved["analysis"]["continuity"]
    assert continuity["gap_percentages"]["low_gap_pct"] == (None if actual_low == 0 else 50.0)
    assert continuity["gaps"]["low_gap"] == abs(1.0 - actual_low)
    assert saved["actual_data"] == body["actual_data"]


def test_tiny_actual_is_preserved_without_percentage_overflow(web):
    web.frame["low"] = 1e-308
    web.frame.to_csv(web.source, index=False)

    response = web.client.post("/api/predict", json=web.request)

    assert response.status_code == 200
    paths = list(web.results_dir.glob("*.json"))
    assert len(paths) == 1
    saved = ForecastReceiptStore(web.results_dir).load(response.get_json()["receipt_id"])
    assert saved["analysis"]["continuity"]["gap_percentages"]["low_gap_pct"] is None
    assert saved["actual_data"][0]["low"] == 1e-308


def test_context_rows_beyond_the_models_context_are_not_passed_to_the_predictor(web):
    """The predictor attends to max_context bars; the record says the older ones were not used."""
    assert web.predictor.max_context == 4
    response = web.client.post("/api/predict", json={**web.request, "lookback": 8})

    assert response.status_code == 200
    call = web.predictor.calls[-1]
    assert len(call["df"]) == len(call["x_timestamp"]) == 4
    assert list(call["x_timestamp"]) == list(web.frame["timestamps"].iloc[4:8])  # the last four of the eight
    assert call["df"]["close"].tolist() == web.frame["close"].iloc[4:8].tolist()
    assert list(call["y_timestamp"]) == list(web.frame["timestamps"].iloc[8:11])
    saved = next(web.results_dir.glob("*.json")).read_text(encoding="utf-8")
    assert "the model's context holds 4 of the 8 context bars requested" in saved


def test_context_rows_within_the_models_context_are_passed_unchanged(web):
    response = web.client.post("/api/predict", json=web.request)

    assert response.status_code == 200
    call = web.predictor.calls[-1]
    assert list(call["x_timestamp"]) == list(web.frame["timestamps"].iloc[0:4])
    saved = next(web.results_dir.glob("*.json")).read_text(encoding="utf-8")
    assert "context bars requested" not in saved


def test_prediction_write_failure_is_an_http_error_not_success(web, monkeypatch):
    # A regular file where the store directory is required is a real I/O failure.
    blocked = web.results_dir.parent / "blocked"
    blocked.write_text("not a directory")
    monkeypatch.setattr(persistence, "_default_results_dir", lambda: blocked)

    response = web.client.post("/api/predict", json=web.request)

    assert response.status_code == 500
    body = response.get_json()
    assert not body.get("success", False)
    assert "Failed to save prediction results" in body["error"]
    assert "directory" in body["error"].lower()
    assert len(web.predictor.calls) == 1
    assert list(web.results_dir.glob("*.json")) == []


def test_invalid_save_configuration_is_an_http_error(web, monkeypatch):
    monkeypatch.setenv("KRONOS_PREDICTION_RESULTS_MAX_FILES", "invalid")

    response = web.client.post("/api/predict", json=web.request)

    assert response.status_code == 500
    assert "Failed to save prediction results" in response.get_json()["error"]
    assert not response.get_json().get("success", False)
    assert not web.results_dir.exists()


def test_persistence_remains_opt_in(web, monkeypatch):
    monkeypatch.delenv("KRONOS_SAVE_PREDICTIONS")

    response = web.client.post("/api/predict", json=web.request)

    assert response.status_code == 200
    assert response.get_json()["success"] is True
    assert not web.results_dir.exists()


@pytest.mark.parametrize(
    "updates",
    [
        {"lookback": windowing.MAX_LOOKBACK + 1},
        {"pred_len": windowing.MAX_PRED_LEN + 1},
        {"sample_count": windowing.MAX_SAMPLE_COUNT + 1},
        {"pred_len": 10_000_000},
        {"sample_count": 2_147_483_647},
        {"lookback": 2048, "pred_len": 2048, "sample_count": 5},
    ],
)
@pytest.mark.parametrize("loaded", [True, False])
def test_oversize_requests_are_rejected_before_every_allocation_sink(web, monkeypatch, updates, loaded):
    reached = []

    def blocked_sink(*args, **kwargs):
        reached.append(True)
        raise AssertionError("oversized request reached an allocation or persistence sink")

    monkeypatch.setattr(web_app, "load_data_file", blocked_sink)
    monkeypatch.setattr(web_app.pd, "date_range", blocked_sink)
    monkeypatch.setattr(web.predictor, "forecast", blocked_sink)
    monkeypatch.setattr(web_app, "save_prediction_results", blocked_sink)
    if not loaded:
        monkeypatch.setattr(web_app, "predictor", None)
    payload = {**web.request, "start_date": None, **updates}

    response = web.client.post("/api/predict", json=payload)

    assert response.status_code == 400
    assert "error" in response.get_json()
    assert "not loaded" not in response.get_json()["error"]
    assert reached == []
    assert not web.results_dir.exists()


@pytest.mark.parametrize("field", ["lookback", "pred_len", "sample_count"])
@pytest.mark.parametrize("value", [True, False, 0, -1, 1.5, 2.0, "2", None, [], {}])
def test_sizes_require_positive_json_integers(web, field, value):
    response = web.client.post("/api/predict", json={**web.request, field: value})

    assert response.status_code == 400
    assert field in response.get_json()["error"]
    assert web.predictor.calls == []
    assert not web.results_dir.exists()


@pytest.mark.parametrize("payload", [None, [], "prediction", 12])
def test_prediction_requires_an_object_body(web, payload):
    response = web.client.post("/api/predict", data=json.dumps(payload), content_type="application/json")

    assert response.status_code == 400
    assert "JSON object" in response.get_json()["error"]
    assert web.predictor.calls == []


@pytest.mark.parametrize("sizes", [(2048, 1, 1), (1, 4096, 1), (1, 1, 5), (2048, 2048, 4)])
def test_size_limits_are_inclusive(sizes):
    windowing.validate_prediction_size(*sizes)


@pytest.mark.parametrize("file_kind", ["relative", "absolute", "inside_symlink"])
def test_load_data_accepts_files_contained_in_data_directory(web, file_kind):
    file_id = "prices.csv"
    if file_kind == "absolute":
        file_id = str(web.source)
    elif file_kind == "inside_symlink":
        (web.data_dir / "inside.csv").symlink_to(web.source)
        file_id = "inside.csv"

    response = web.client.post("/api/load-data", json={"file_path": file_id})

    assert response.status_code == 200
    assert response.get_json()["success"] is True
    assert response.get_json()["data_info"]["rows"] == len(web.frame)


@pytest.mark.parametrize("file_kind", ["traversal", "absolute", "outside_symlink"])
@pytest.mark.parametrize("endpoint", ["/api/load-data", "/api/predict"])
def test_data_routes_reject_every_escape(web, file_kind, endpoint):
    outside = web.data_dir.parent / "outside.csv"
    outside.write_text(web.source.read_text(encoding="utf-8"), encoding="utf-8")
    file_id = "../outside.csv"
    if file_kind == "absolute":
        file_id = str(outside)
    elif file_kind == "outside_symlink":
        (web.data_dir / "escape.csv").symlink_to(outside)
        file_id = "escape.csv"

    response = web.client.post(endpoint, json={**web.request, "file_path": file_id})

    assert response.status_code == 400
    assert "inside the configured data directory" in response.get_json()["error"]
    assert web.predictor.calls == []
    assert not web.results_dir.exists()


def test_listing_skips_outside_and_broken_symlinks_but_keeps_valid_files(web):
    nested = web.data_dir / "nested"
    nested.mkdir()
    web.frame.to_csv(nested / "second.csv", index=False)
    outside = web.data_dir.parent / "outside.csv"
    web.frame.to_csv(outside, index=False)
    (web.data_dir / "escape.csv").symlink_to(outside)
    (web.data_dir / "broken.csv").symlink_to(web.data_dir.parent / "absent.csv")
    (web.data_dir / "loop.csv").symlink_to("loop.csv")

    response = web.client.get("/api/data-files")

    assert response.status_code == 200
    files = response.get_json()
    assert {entry["id"] for entry in files} == {"prices.csv", "nested/second.csv"}
    assert all(entry["path"] == entry["id"] for entry in files)
    assert all(not Path(entry["path"]).is_absolute() for entry in files)


@pytest.mark.parametrize("missing_rows", [[], [1, 4, 7]])
def test_historical_chart_tracks_model_window_after_dropna(web, missing_rows):
    web.frame.loc[missing_rows, "close"] = float("nan")
    web.frame.to_csv(web.source, index=False)
    payload = {**web.request, "lookback": 3, "pred_len": 3, "start_date": "2024-01-01T03:00:00"}
    cleaned = web.frame.dropna()
    eligible = cleaned[cleaned["timestamps"] >= pd.Timestamp(payload["start_date"])]
    expected_context = eligible.iloc[:3]
    expected_actual = eligible.iloc[3:6]

    response = web.client.post("/api/predict", json=payload)

    assert response.status_code == 200
    body = response.get_json()
    chart = _strict_json(body["chart"])
    call = web.predictor.calls[0]
    assert list(call["df"]["open"]) == list(expected_context["open"])
    assert list(call["x_timestamp"]) == list(expected_context["timestamps"])
    assert list(call["y_timestamp"]) == list(expected_actual["timestamps"])
    assert list(pd.to_datetime(chart["data"][0]["x"])) == list(expected_context["timestamps"])
    assert list(pd.to_datetime(chart["data"][1]["x"])) == list(expected_actual["timestamps"])
    assert list(pd.to_datetime(chart["data"][2]["x"])) == list(expected_actual["timestamps"])
    assert [row["timestamp"] for row in body["prediction_results"]] == [
        timestamp.isoformat() for timestamp in expected_actual["timestamps"]
    ]
    assert [row["timestamp"] for row in body["actual_data"]] == [
        timestamp.isoformat() for timestamp in expected_actual["timestamps"]
    ]
    window = windowing.select_prediction_window(cleaned, 3, 3, payload["start_date"])
    expected_position = list(cleaned.index).index(expected_context.index[0])
    assert window.historical_start_idx == expected_position


def test_custom_date_window_uses_positions_after_cleanup_dropped_rows(web):
    """After dropna the row labels skip numbers; window, chart and model input must follow positions.

    Upstream pull request #414 found a chart sliced by position from an index label; here the label of
    the first context row (2) differs from its position (1).
    """
    web.frame.loc[[1, 4, 7], "close"] = float("nan")
    web.frame.to_csv(web.source, index=False)
    cleaned = web.frame.dropna()
    payload = {**web.request, "lookback": 5, "pred_len": 3, "start_date": "2024-01-01T02:00:00"}
    context, actual = cleaned.loc[[2, 3, 5, 6, 8]], cleaned.loc[[9, 10, 11]]

    response = web.client.post("/api/predict", json=payload)

    assert response.status_code == 200
    chart = _strict_json(response.get_json()["chart"])
    call = web.predictor.calls[-1]
    consumed = context.iloc[-web.predictor.max_context:]
    assert list(call["x_timestamp"]) == list(consumed["timestamps"])
    assert call["df"]["close"].tolist() == consumed["close"].tolist()
    assert list(call["y_timestamp"]) == list(actual["timestamps"])
    assert list(pd.to_datetime(chart["data"][0]["x"])) == list(context["timestamps"])
    assert chart["data"][0]["close"] == context["close"].tolist()
    assert list(pd.to_datetime(chart["data"][2]["x"])) == list(actual["timestamps"])
    window = windowing.select_prediction_window(cleaned, 5, 3, payload["start_date"])
    assert window.historical_start_idx == 1


@pytest.mark.parametrize("missing_rows", [[], [1, 4, 7]])
def test_latest_forecast_keeps_tail_and_future_horizon_beyond_context(web, missing_rows):
    web.frame.loc[missing_rows, "close"] = float("nan")
    web.frame.to_csv(web.source, index=False)
    cleaned = web.frame.dropna()
    expected_context = cleaned.iloc[-3:]
    delta = cleaned["timestamps"].iloc[-1] - cleaned["timestamps"].iloc[-2]
    expected_future = pd.date_range(cleaned["timestamps"].iloc[-1] + delta, periods=12, freq=delta)

    response = web.client.post(
        "/api/predict", json={**web.request, "lookback": 3, "pred_len": 12, "sample_count": 5, "start_date": None}
    )

    assert response.status_code == 200
    body = response.get_json()
    chart = _strict_json(body["chart"])
    call = web.predictor.calls[0]
    assert call["pred_len"] > web.predictor.max_context
    assert call["sample_count"] == 5
    assert list(call["df"]["open"]) == list(expected_context["open"])
    assert list(call["x_timestamp"]) == list(expected_context["timestamps"])
    assert list(call["y_timestamp"]) == list(expected_future)
    assert len(chart["data"]) == 2
    assert list(pd.to_datetime(chart["data"][0]["x"])) == list(expected_context["timestamps"])
    assert list(pd.to_datetime(chart["data"][1]["x"])) == list(expected_future)
    assert [row["timestamp"] for row in body["prediction_results"]] == [ts.isoformat() for ts in expected_future]
    assert body["has_comparison"] is False
    assert body["actual_data"] == []


def test_missing_timestamps_are_not_fabricated(web):
    web.frame.drop(columns=["timestamps"]).to_csv(web.source, index=False)
    response = web.client.post("/api/predict", json=web.request)
    assert response.status_code == 400
    assert "Missing timestamp column" in response.json["error"]
    assert web.predictor.calls == []


def test_dropped_rows_are_disclosed_in_receipt_quality(web):
    web.frame.loc[0, "close"] = float("nan")
    web.frame.to_csv(web.source, index=False)
    response = web.client.post("/api/predict", json=web.request)
    assert response.status_code == 200
    detail = web.client.get("/api/forecast-receipts/" + response.json["receipt_id"])
    assert any("Dropped 1 rows" in issue for issue in detail.json["quality_issues"])


@pytest.mark.parametrize("persist", [False, True])
def test_live_response_uses_same_authoritative_receipt_view_as_replay(web, monkeypatch, persist):
    monkeypatch.setenv("KRONOS_SAVE_PREDICTIONS", str(persist).lower())
    web.frame.loc[0, "close"] = float("nan")
    web.frame.to_csv(web.source, index=False)
    response = web.client.post("/api/predict", json=web.request)
    assert response.status_code == 200
    live = response.json
    assert live["persisted"] is persist
    assert live["lifecycle"] == "live"
    assert len(live["forecast_sha256"]) == 64
    assert live["created_at"]
    assert any("Dropped 1 rows" in issue for issue in live["quality_issues"])
    assert any("single sample" in issue for issue in live["quality_issues"])
    assert any("checkpoint identity unknown" in issue for issue in live["quality_issues"])
    if persist:
        replay = web.client.get("/api/forecast-receipts/" + live["receipt_id"]).json
        for key in ("forecast_sha256", "receipt_id", "created_at", "quality_issues", "metadata", "forecast", "summary"):
            assert live[key] == replay[key]
        assert replay["lifecycle"] == "replay"
        assert live["states"][1:] == replay["states"][1:]
    else:
        assert web.client.get("/api/forecast-receipts/" + live["receipt_id"]).status_code == 404
        assert not web.results_dir.exists()


def test_missing_actual_volume_amount_differ_from_observed_zero(web):
    missing_response = web.client.post("/api/predict", json=web.request)
    assert missing_response.status_code == 200
    missing = missing_response.json
    for key in ("volume", "amount"):
        assert all(row[key] is None for row in missing["actual_data"])
        web.frame[key] = 0.0
    web.frame.to_csv(web.source, index=False)
    zero_response = web.client.post("/api/predict", json=web.request)
    assert zero_response.status_code == 200
    observed = zero_response.json
    for key in ("volume", "amount"):
        assert all(row[key] == 0.0 for row in observed["actual_data"])
    for body in (missing, observed):
        replay = web.client.get("/api/forecast-receipts/" + body["receipt_id"]).json
        assert replay["actual_data"] == body["actual_data"]


def test_managed_metadata_and_forecast_use_indexed_data_root(web, monkeypatch):
    from kronos_ops.qdm_dataset import publish_qdm_csv

    source = web.data_dir.parent / "qdm-export.csv"
    source.write_text(
        "Date,Time,Open,High,Low,Close,Volume\n"
        + "".join(f"2025.01.01,00:{i:02d},{10+i},{12+i},{9+i},{11+i},100\n" for i in range(20))
    )
    summary = publish_qdm_csv(source, web.data_dir)

    def forbid_full_csv(*args, **kwargs):
        raise AssertionError("managed HTTP access attempted full CSV loading")

    monkeypatch.setattr(web_app.pd, "read_csv", forbid_full_csv)
    listed = web.client.get("/api/data-files").get_json()
    assert {row["id"] for row in listed} == {"prices.csv", summary["file_id"]}
    response = web.client.post("/api/load-data", json={"file_path": summary["file_id"]})
    assert response.status_code == 200
    info = response.get_json()["data_info"]
    assert info["rows"] == 20
    assert info["instrument"] == "XAUUSD"
    assert info["prediction_columns"] == ["open", "high", "low", "close"]
    assert info["dataset_sha256"] == summary["sha256"]
    payload = {**web.request, "file_path": summary["file_id"], "start_date": "2025-01-01T09:05:00+09:00"}
    response = web.client.post("/api/predict", json=payload)
    assert response.status_code == 200
    receipt = response.get_json()
    assert receipt["provenance"]["instrument"] == "XAUUSD"
    assert receipt["provenance"]["dataset_sha256"] == summary["sha256"]
    assert receipt["provenance"]["quality_issues"] == summary["quality_issues"]
    assert [row["open"] for row in receipt["actual_data"]] == [19, 20, 21]
    assert all(row["volume"] is None for row in receipt["actual_data"])
    call = web.predictor.calls[-1]
    assert call["df"]["open"].tolist() == [15, 16, 17, 18]
    assert list(call["df"].columns) == ["open", "high", "low", "close"]
    assert call["provenance"]["source_file_id"] == summary["file_id"]


def test_managed_latest_forecast_steps_one_minute_after_the_last_bar(web):
    from kronos_ops.qdm_dataset import publish_qdm_csv

    source = web.data_dir.parent / "qdm-export.csv"
    source.write_text(
        "Date,Time,Open,High,Low,Close,Volume\n"
        + "".join(f"2025.01.01,00:{i:02d},{10+i},{12+i},{9+i},{11+i},100\n" for i in range(20))
    )
    summary = publish_qdm_csv(source, web.data_dir)
    request = {key: value for key, value in web.request.items() if key != "start_date"}
    response = web.client.post("/api/predict", json={**request, "file_path": summary["file_id"]})
    assert response.status_code == 200, response.get_json()
    receipt = response.get_json()
    timestamps = [pd.Timestamp(row["timestamp"]) for row in receipt["prediction_results"]]
    assert timestamps[0] == pd.Timestamp("2025-01-01T00:20:00Z")
    assert {later - earlier for earlier, later in zip(timestamps, timestamps[1:])} == {pd.Timedelta(minutes=1)}
    assert receipt["has_comparison"] is False



def test_changed_managed_file_is_rejected_by_both_http_read_paths(web):
    from kronos_ops.qdm_dataset import publish_qdm_csv

    source = web.data_dir.parent / "qdm-export.csv"
    source.write_text(
        "Date,Time,Open,High,Low,Close,Volume\n"
        + "".join(f"2025.01.01,00:{i:02d},10,12,9,11,100\n" for i in range(20))
    )
    summary = publish_qdm_csv(source, web.data_dir)
    with (web.data_dir / summary["file_id"]).open("a") as stream:
        stream.write("2025-01-01T01:00:00+00:00,1,2,1,2\n")
    for route, payload in (
        ("/api/load-data", {"file_path": summary["file_id"]}),
        ("/api/predict", {**web.request, "file_path": summary["file_id"]}),
    ):
        response = web.client.post(route, json=payload)
        assert response.status_code == 400
        assert "changed" in response.get_json()["error"]
    assert web.predictor.calls == []


def test_failed_model_replacement_keeps_loaded_predictor_and_hides_private_error(web, monkeypatch):
    private_error = "/private/checkpoints/credential-bearing-path"

    def unavailable_checkpoint(*args, **kwargs):
        raise OSError(private_error)

    monkeypatch.setattr(web_app.KronosTokenizer, "from_pretrained", unavailable_checkpoint)
    response = web.client.post("/api/load-model", json={"model_key": "kronos-small", "device": "cpu"})

    assert response.status_code == 500
    assert private_error not in response.get_data(as_text=True)
    assert web_app.predictor is web.predictor
    prediction = web.client.post("/api/predict", json=web.request)
    assert prediction.status_code == 200
    assert prediction.get_json()["has_comparison"] is True


@pytest.mark.parametrize("model_key", ["trained-../../outside", "trained-" + "0" * 32, {"path": "/private/model"}])
def test_unregistered_model_identifier_cannot_select_server_paths(web, model_key):
    response = web.client.post("/api/load-model", json={"model_key": model_key, "device": "cpu"})

    assert response.status_code == 400
    assert web_app.predictor is web.predictor
    assert "/private/model" not in response.get_data(as_text=True)


def test_gpu_training_lease_blocks_cuda_but_not_explicit_cpu_inference(web):
    import fcntl

    state = web.data_dir.parent / "training-state"
    state.mkdir()
    with (state / ".gpu.lock").open("w") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        web.predictor.device = "cuda:0"
        blocked = web.client.post("/api/predict", json=web.request)
        assert blocked.status_code == 409
        assert blocked.get_json()["error_code"] == "busy"
        assert web.predictor.calls == []
        web.predictor.device = "cpu"
        allowed = web.client.post("/api/predict", json=web.request)
        assert allowed.status_code == 200
        assert len(web.predictor.calls) == 1
    web.predictor.device = "cuda:0"
    released = web.client.post("/api/predict", json=web.request)
    assert released.status_code == 200
    assert len(web.predictor.calls) == 2


def test_curated_bars_require_published_identity_and_reject_changed_bytes(web, monkeypatch):
    from finetune.utils.exact_resume import file_digest, json_digest

    file_id = "training/" + "a" * 32 + "/bars.csv"
    bars = web.data_dir / file_id
    bars.parent.mkdir(parents=True)
    web.frame.to_csv(bars, index=False)
    request = {**web.request, "file_path": file_id}
    assert web.client.post("/api/load-data", json=request).status_code == 400
    assert web.client.post("/api/predict", json=request).status_code == 400
    manifest = {
        "schema_version": 1, "file_id": file_id, "sha256": file_digest(bars),
        "source_sha256": "b" * 64, "rows": len(web.frame),
        "contract": {"instrument": "XAUUSD", "bar_timestamp": "close", "bar_interval": "1h"},
        "window_policy": "Observed bars only; no gap filling",
    }
    manifest["aggregation"] = {
        "dropped_bin_start_times": pd.date_range("2003-01-01", periods=200000, freq="h", tz="UTC").astype(str).tolist()
    }
    manifest["identity"] = json_digest(manifest)
    bars.with_name("provenance.json").write_text(json.dumps(manifest))
    metadata = web.client.post("/api/load-data", json=request)
    assert metadata.status_code == 200
    assert metadata.get_json()["data_info"]["dataset_sha256"] == manifest["sha256"]
    assert metadata.get_json()["data_info"]["timeframe"] == "1h"
    assert web.client.post("/api/predict", json=request).status_code == 200
    changed = web.frame.copy()
    changed.loc[0, "close"] += 0.25
    changed.to_csv(bars, index=False)
    for route in ("/api/load-data", "/api/predict"):
        response = web.client.post(route, json=request)
        assert response.status_code == 400
        assert "changed" in response.get_json()["error"]
    original = web_app.training_provenance

    def replace_after_validation(*args):
        provenance = original(*args)
        changed.to_csv(bars, index=False)
        return provenance

    monkeypatch.setattr(web_app, "training_provenance", replace_after_validation)
    for route in ("/api/load-data", "/api/predict"):
        web.frame.to_csv(bars, index=False)
        response = web.client.post(route, json=request)
        assert response.status_code == 400
        assert "changed during loading" in response.get_json()["error"]
    assert len(web.predictor.calls) == 1


def test_raw_tick_namespace_never_falls_back_to_bar_csv_loader(web):
    ticks = web.data_dir / "qdm-ticks" / ("c" * 32) / "ticks.csv"
    ticks.parent.mkdir(parents=True)
    web.frame.to_csv(ticks, index=False)
    payload = {**web.request, "file_path": ticks.relative_to(web.data_dir).as_posix()}
    for route in ("/api/load-data", "/api/predict"):
        response = web.client.post(route, json=payload)
        assert response.status_code == 400
        assert "aggregated" in response.get_json()["error"]
    assert web.predictor.calls == []


def test_loaded_cpu_forecast_does_not_require_training_storage(web, monkeypatch):
    unavailable = web.data_dir.parent / "not-a-directory"
    unavailable.write_text("occupied")
    monkeypatch.setitem(web_app.app.config, "KRONOS_TRAINING_STATE_DIR", str(unavailable / "state"))
    assert web.client.post("/api/predict", json=web.request).status_code == 200
    web.predictor.device = "cuda:0"
    blocked = web.client.post("/api/predict", json=web.request)
    assert blocked.status_code == 503
    assert len(web.predictor.calls) == 1


def test_registered_checkpoint_rechecked_after_loading_before_replacement(web, monkeypatch, tmp_path):
    from tests.test_core_numerics import tiny_pair
    from kronos_ops.research_training import inspect_research_checkpoints

    model, tokenizer = tiny_pair()
    paths = {"tokenizer": str(tmp_path / "tokenizer"), "predictor": str(tmp_path / "predictor")}
    tokenizer.save_pretrained(paths["tokenizer"])
    model.save_pretrained(paths["predictor"])
    identity = inspect_research_checkpoints(paths)
    manager = SimpleNamespace(resolve_model=lambda _id: {**paths, "checkpoint_identity": identity})
    monkeypatch.setattr(web_app, "training_manager", lambda: manager)
    monkeypatch.setattr(web_app, "_available_model_catalog", lambda: {
        "trained-fixture": {"training_job_id": "f" * 32, "context_length": 16,
                            "name": "Synthetic checkpoint", "params": "fixture", "description": "Test-only weights"},
    })
    payload = {"model_key": "trained-fixture", "device": "cpu"}
    assert web.client.post("/api/load-model", json=payload).status_code == 200
    loaded = web_app.predictor
    original = web_app.Kronos.from_pretrained

    def change_after_weight_read(*args, **kwargs):
        result = original(*args, **kwargs)
        config = Path(paths["predictor"]) / "config.json"
        config.write_text(config.read_text() + "\n")
        return result

    monkeypatch.setattr(web_app.Kronos, "from_pretrained", change_after_weight_read)
    rejected = web.client.post("/api/load-model", json=payload)
    assert rejected.status_code == 409
    assert rejected.get_json()["error_code"] == "integrity"
    assert web_app.predictor is loaded
    assert web_app._loaded_model_identity == identity


def _publish_timeframe_fixture(web, name="H1", schema=2):
    from finetune.utils.exact_resume import json_digest
    from kronos_ops.training_data import scan_public_csv
    from model.timeframes import TIMEFRAME_IDS

    file_id = f"training/{'b' * 32}/{name}/bars.csv"
    bars = web.data_dir / file_id
    bars.parent.mkdir(parents=True)
    frame = web.frame.copy()
    frame["timestamps"] = pd.to_datetime(frame["timestamps"], utc=True)
    if name == "MN1":
        frame["timestamps"] = pd.date_range("2023-01-01", periods=len(frame), freq="MS", tz="UTC")
    frame.to_csv(bars, index=False)
    entry = {"timeframe": name, "timeframe_id": TIMEFRAME_IDS[name], "file_id": file_id,
             **scan_public_csv(bars), "rows": len(frame), "lookback": 4, "horizon": 3,
             "fit_file": f"fit/{name}.csv", "fit_sha256": "f" * 64,
             "contract": {"instrument": "XAUUSD", "bar_timestamp": "close",
                          "bar_interval": "calendar_month" if name == "MN1" else "1h"},
             "window_policy": "Observed closed bars only; no gap filling"}
    parent = {"schema_version": schema, "timeframes": [name], "frames": {name: entry},
              "source_sha256": "a" * 64, "quote_basis": "bid"}
    parent["identity"] = json_digest(parent)
    (bars.parent.parent / "provenance.json").write_text(json.dumps(parent))
    manifest = {"schema_version": schema, **entry, "source_sha256": parent["source_sha256"],
                "quote_basis": parent["quote_basis"], "parent_identity": parent["identity"],
                "test_labels_used_for_training": False, "automatic_promotion": False}
    manifest["identity"] = json_digest(manifest)
    bars.with_name("provenance.json").write_text(json.dumps(manifest))
    return bars, manifest


@pytest.mark.skipif(not os.environ.get('KRONOS_TEST_NATIVE_WEB'), reason='requires the native wheel')
def test_native_registered_web_conditioned_local_checkpoint(web, monkeypatch, tmp_path):
    from contextlib import nullcontext
    from tests.test_core_numerics import tiny_pair
    from kronos_ops.native_engine import NativeForecastEngine
    from kronos_ops.research_training import inspect_research_checkpoints
    from model import KronosPredictor
    from model.forecast import ForecastResult
    from kronos_ops.forecast_chunks import forecast_in_chunks

    device = os.environ.get('KRONOS_TEST_NATIVE_DEVICE', 'cpu')
    _, manifest = _publish_timeframe_fixture(web)
    model, tokenizer = tiny_pair(dropout=0.)
    model.configure_timeframes(["H1", "MN1"])
    paths = {k: str(tmp_path/k) for k in ('predictor','tokenizer')}
    model.save_pretrained(paths['predictor']); tokenizer.save_pretrained(paths['tokenizer'])
    identity = inspect_research_checkpoints(paths)
    local = dict(**paths, checkpoint_identity=identity, timeframes=['H1','MN1'])
    monkeypatch.setattr(web_app,'training_manager',lambda: SimpleNamespace(resolve_model=lambda _:local,
                                                                          inference_guard=lambda _:nullcontext()))
    monkeypatch.setattr(web_app,'_available_model_catalog',lambda:{'trained-test':dict(training_job_id='fixture',
                       name='conditioned',description='fixture',params='fixture',context_length=16)})
    monkeypatch.setenv('KRONOS_WEB_FORECAST_BACKEND','native')
    payload = dict(model_key='trained-test', device=device)
    assert web.client.post('/api/load-model',json=payload).status_code == 200
    query = dict(file_path=manifest['file_id'],start_date='2024-01-01',model_key='trained-test')
    response = web.client.post('/api/predict',json=query)
    assert response.status_code == 200, response.json
    saved = ForecastReceiptStore(web.results_dir).load(response.json['receipt_id'])
    result = ForecastResult.from_dict(saved['forecast'])
    assert result.metadata['conditioning']['timeframes'] == ['H1']
    assert result.metadata['conditioning']['supported_timeframes'] == local['timeframes']
    assert result.metadata['declared_provenance']['training_checkpoint'] == identity
    assert web.client.post('/api/predict',json=dict(query,timeframe='MN1')).status_code == 400
    assert web.client.post('/api/predict',json=web.request).status_code == 400
    engine = web_app.predictor.model
    spec = dict(id='s', values=web.frame.iloc[:4][['open','high','low','close']].to_numpy().tolist(),
                timestamps=[pd.Timestamp(v).isoformat() for v in web.frame.timestamps[:4]],
                future_timestamps=[pd.Timestamp(v).isoformat() for v in web.frame.timestamps[4:7]],sample_count=3,seed=29,
                chunk_size=2,sampling={'generator':'torch_multinomial','top_k':4})
    req = dict(schema_version=1,request_id='conditioned',series=[spec],use_cache=True)
    for name in (None,'M5'):
        if name: spec['timeframe']=name
        with pytest.raises(ValueError,match='timeframe'): engine.forecast_results(req)
    ref = KronosPredictor(model,tokenizer,device=device,max_context=16)
    for name in local['timeframes']:
        spec['timeframe']=name
        actual=engine.forecast_results(req)['s']
        oracle=forecast_in_chunks(ref,web.frame.iloc[:4],web.frame.timestamps[:4],web.frame.timestamps[4:7],3,
                                  chunk_size=2,sample_count=3,seed=29,use_cache=True,top_k=4,timeframe=name,verbose=False)
        np.testing.assert_allclose(actual.raw_paths,oracle.raw_paths,rtol=3e-6,atol=3e-5)
    monkeypatch.setattr(NativeForecastEngine,'loaded_files',property(lambda self:{}))
    assert web.client.post('/api/load-model',json=payload).status_code == 409
    assert web_app.predictor.model is engine


@pytest.mark.parametrize("schema", [2, 3])
def test_unified_forecast_uses_verified_conditioning_and_effective_sizes(web, monkeypatch, schema):
    import torch
    from model import KronosPredictor
    from tests.test_core_numerics import tiny_pair

    bars, manifest = _publish_timeframe_fixture(web, schema=schema)
    request = {"file_path": manifest["file_id"], "start_date": "2024-01-01"}
    metadata = web.client.post("/api/load-data", json=request)
    assert metadata.status_code == 200
    info = metadata.get_json()["data_info"]
    assert (info["training_schema_version"], info["timeframe"], info["lookback"], info["horizon"]) == (schema, "H1", 4, 3)
    assert "fit_file" not in info and str(web.data_dir) not in metadata.get_data(as_text=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model, tokenizer = tiny_pair()
        model.configure_timeframes(["H1", "MN1"])
        monkeypatch.setattr(web_app, "model", model)
        monkeypatch.setattr(web_app, "predictor", KronosPredictor(model, tokenizer, device="cpu", max_context=16))
        response = web.client.post("/api/predict", json=request)
    assert response.status_code == 200
    result = response.get_json()
    assert result["metadata"]["conditioning"]["timeframes"] == ["H1"]
    series = result["metadata"]["series"][0]
    assert pd.DatetimeIndex(series["context_timestamps"]).equals(
        pd.DatetimeIndex(pd.to_datetime(web.frame.timestamps.iloc[:4], utc=True)))
    assert pd.DatetimeIndex(series["forecast_timestamps"]).equals(
        pd.DatetimeIndex(pd.to_datetime(web.frame.timestamps.iloc[4:7], utc=True)))
    assert all(np.isfinite(row[column]) for row in result["prediction_results"] for column in ("open", "high", "low", "close"))
    assert result["metadata"]["declared_provenance"]["curated_identity"] == manifest["identity"]
    assert safe_files.resolve_data_file_id(manifest["file_id"], web.data_dir) == bars


@pytest.mark.parametrize("requested,supported", [("MN1", ("H1", "MN1")), (None, ("MN1",))])
def test_unified_forecast_rejects_mismatched_conditioning_before_inference(web, monkeypatch, requested, supported):
    _, manifest = _publish_timeframe_fixture(web)
    monkeypatch.setattr(web_app, "model", SimpleNamespace(timeframes=supported))
    request = {**web.request, "file_path": manifest["file_id"]}
    if requested is not None:
        request["timeframe"] = requested
    response = web.client.post("/api/predict", json=request)
    assert response.status_code == 400
    assert "timeframe" in response.json["error"]
    assert not web.predictor.calls


def test_conditioned_forecast_rejects_unverified_csv_even_with_requested_name(web, monkeypatch):
    monkeypatch.setattr(web_app, "model", SimpleNamespace(timeframes=("H1",)))
    for additions in ({}, {"timeframe": "H1"}):
        response = web.client.post("/api/predict", json={**web.request, **additions})
        assert response.status_code == 400
    assert not web.predictor.calls


def test_monthly_future_forecast_uses_calendar_boundaries(web, monkeypatch):
    _, manifest = _publish_timeframe_fixture(web, "MN1")
    monkeypatch.setattr(web_app, "model", SimpleNamespace(timeframes=("MN1",)))
    response = web.client.post("/api/predict", json={"file_path": manifest["file_id"]})
    assert response.status_code == 200
    call = web.predictor.calls[-1]
    assert call["timeframe"] == "MN1"
    assert list(call["y_timestamp"]) == list(pd.date_range("2024-01-01", periods=3, freq="MS", tz="UTC"))


@pytest.mark.parametrize("schema", [2, 3])
@pytest.mark.parametrize("mutation", ["parent_hash", "parent_binding", "frame_binding", "bytes", "extra_depth", "symlink_frame", "symlink_parent", "symlink_metadata"])
def test_nested_curated_provenance_fails_closed(web, mutation, tmp_path, schema):
    from finetune.utils.exact_resume import json_digest

    bars, manifest = _publish_timeframe_fixture(web, schema=schema)
    file_id = manifest["file_id"]
    parent_path = bars.parent.parent / "provenance.json"
    if mutation in {"parent_hash", "frame_binding"}:
        parent = json.loads(parent_path.read_text())
        parent["frames"]["H1"]["horizon"] = 2
        if mutation == "frame_binding":
            parent.pop("identity")
            parent["identity"] = json_digest(parent)
            manifest["parent_identity"] = parent["identity"]
            manifest.pop("identity")
            manifest["identity"] = json_digest(manifest)
            bars.with_name("provenance.json").write_text(json.dumps(manifest))
        parent_path.write_text(json.dumps(parent))
    elif mutation == "parent_binding":
        manifest["parent_identity"] = "0" * 64
        manifest.pop("identity")
        manifest["identity"] = json_digest(manifest)
        bars.with_name("provenance.json").write_text(json.dumps(manifest))
    elif mutation == "bytes":
        bars.write_text(bars.read_text() + "\n")
    elif mutation == "extra_depth":
        file_id = file_id.replace("/H1/", "/H1/extra/")
    elif mutation == "symlink_frame":
        target = tmp_path / "frame"
        bars.parent.rename(target)
        bars.parent.symlink_to(target, target_is_directory=True)
    elif mutation == "symlink_parent":
        target = tmp_path / "parent"
        bars.parent.parent.rename(target)
        bars.parent.parent.symlink_to(target, target_is_directory=True)
    else:
        target = tmp_path / "provenance.json"
        bars.with_name("provenance.json").rename(target)
        bars.with_name("provenance.json").symlink_to(target)
    for route in ("/api/load-data", "/api/predict"):
        response = web.client.post(route, json={**web.request, "file_path": file_id})
        assert response.status_code == 400
        assert "unpublished or changed" in response.json["error"]
        assert str(tmp_path) not in response.get_data(as_text=True)
    assert not web.predictor.calls


def test_legacy_model_keeps_unconditioned_behavior_on_verified_timeframe_data(web):
    _, manifest = _publish_timeframe_fixture(web)
    request = {**web.request, "file_path": manifest["file_id"]}
    response = web.client.post("/api/predict", json=request)
    assert response.status_code == 200
    assert "timeframe" not in web.predictor.calls[-1]
    rejected = web.client.post("/api/predict", json={**request, "timeframe": "H1"})
    assert rejected.status_code == 400
    assert "does not support timeframe conditioning" in rejected.json["error"]
    assert len(web.predictor.calls) == 1


def _large_timeframe_fixture(web):
    count = 20000
    prices = np.arange(count, dtype=float) + 10
    stamps = pd.Series(pd.date_range("2020-01-01", periods=count, freq="h", tz="UTC"))
    stamps.iloc[4096:] += pd.Timedelta(days=3)
    web.frame = pd.DataFrame({"timestamps": stamps, "open": prices, "high": prices + 2,
                              "low": prices - 2, "close": prices + 1})
    return _publish_timeframe_fixture(web)


@pytest.mark.parametrize("start_index", [0, 4094, 4095, 4096, 8191, 19990, None])
def test_indexed_curated_windows_preserve_observed_rows_across_sparse_blocks(web, monkeypatch, start_index):
    from io import BytesIO

    _, manifest = _large_timeframe_fixture(web)
    monkeypatch.setattr(web_app, "model", SimpleNamespace(timeframes=("H1",)))
    start = web.frame.timestamps.iloc[start_index].isoformat() if start_index is not None else None
    request = {"file_path": manifest["file_id"], "lookback": 4, "pred_len": 3, "start_date": start}
    _, payload, offset, effective = safe_files.read_training_frame(
        manifest["file_id"], web.data_dir, window=request,
    )
    retained = pd.read_csv(BytesIO(payload))
    assert len(retained) <= 8192 + 7 and len(retained) < len(web.frame)
    assert effective == (4, 3)
    expected_start = start_index if start_index is not None else len(web.frame) - 4
    assert offset <= expected_start
    response = web.client.post("/api/predict", json=request)
    assert response.status_code == 200
    call = web.predictor.calls[-1]
    expected = web.frame.iloc[expected_start:expected_start + 4]
    assert call["df"].open.tolist() == expected.open.tolist()
    assert list(call["x_timestamp"]) == list(expected.timestamps)
    if start_index is not None:
        actual = web.frame.iloc[expected_start + 4:expected_start + 7]
        assert list(call["y_timestamp"]) == list(actual.timestamps)
        assert [item["open"] for item in response.json["actual_data"]] == actual.open.tolist()
    else:
        assert response.json["actual_data"] == []


def test_curated_summary_describes_entire_dataset_without_returning_index(web):
    _, manifest = _large_timeframe_fixture(web)
    response = web.client.post("/api/load-data", json={"file_path": manifest["file_id"]})
    assert response.status_code == 200
    info = response.json["data_info"]
    assert info["rows"] == len(web.frame)
    assert info["price_range"] == {"min": 8.0, "max": 20011.0}
    assert pd.Timestamp(info["start_date"]) == web.frame.timestamps.iloc[0]
    assert pd.Timestamp(info["end_date"]) == web.frame.timestamps.iloc[-1]
    assert info["indexed"] is True
    assert "byte_index" not in info and "fit_file" not in info


def test_curated_unselected_tail_tamper_blocks_load_and_predict_not_metadata_listing(web):
    bars, manifest = _large_timeframe_fixture(web)
    payload = bytearray(bars.read_bytes())
    payload[-3] = ord("9") if payload[-3] != ord("9") else ord("8")
    bars.write_bytes(payload)
    request = {**web.request, "file_path": manifest["file_id"],
               "start_date": web.frame.timestamps.iloc[0].isoformat()}
    for route in ("/api/load-data", "/api/predict"):
        response = web.client.post(route, json=request)
        assert response.status_code == 400
    # Listing advertises declared metadata; selecting it still verifies all bytes.
    assert manifest["file_id"] in [item["id"] for item in web.client.get("/api/data-files").json]
    assert not web.predictor.calls


def test_selected_model_mismatch_rejected_before_inference(web):
    response = web.client.post("/api/predict", json={**web.request, "model_key": "kronos-base"})
    assert response.status_code == 409
    assert response.json["model_key"] == "kronos-small"
    assert "Load the selected model" in response.json["error"]
    assert not web.predictor.calls
    accepted = web.client.post("/api/predict", json={**web.request, "model_key": "kronos-small"})
    assert accepted.status_code == 200


def test_model_load_and_status_share_key_and_monotonic_sequence(web, monkeypatch):
    from tests.test_core_numerics import tiny_pair

    tiny_model, tiny_tokenizer = tiny_pair()
    monkeypatch.setattr(web_app.KronosTokenizer, "from_pretrained", lambda *_, **__: tiny_tokenizer)
    monkeypatch.setattr(web_app.Kronos, "from_pretrained", lambda *_, **__: tiny_model)
    for sequence, key in enumerate(("kronos-small", "kronos-base"), start=1):
        loaded = web.client.post("/api/load-model", json={"model_key": key, "device": "cpu"})
        assert loaded.status_code == 200
        status = web.client.get("/api/model-status")
        assert status.status_code == 200
        for result in (loaded.json, status.json):
            assert result["model_key"] == key
            assert result["load_sequence"] == sequence
            assert "checkpoint_identity" in result
    web_app.predictor.pin_checkpoint_identity()
    assert web.client.get("/api/model-status").json["checkpoint_identity"] == web_app.predictor._pinned_checkpoints


def test_latest_needs_only_context_and_charts_targets_after_last_observation(web):
    web.frame.iloc[:4].to_csv(web.source, index=False)
    request = {key: value for key, value in web.request.items() if key != "start_date"}
    response = web.client.post("/api/predict", json=request)
    assert response.status_code == 200
    assert not response.json["has_comparison"]
    assert response.json["actual_data"] == []
    chart = json.loads(response.json["chart"])
    assert len(chart["data"]) == 2
    assert pd.Timestamp(chart["data"][1]["x"][0]) > pd.Timestamp(chart["data"][0]["x"][-1])
    assert web.client.post("/api/predict", json=web.request).status_code == 400


@pytest.mark.parametrize("timeframe,frequency", [
    ("M1", "1min"), ("M5", "5min"), ("M15", "15min"), ("M30", "30min"),
    ("H1", "1h"), ("H4", "4h"), ("D1", "1D"), ("W1", "7D"),
])
def test_latest_verified_cadence_ignores_final_gap(web, timeframe, frequency):
    web.frame.loc[11, "timestamps"] += pd.Timedelta(days=3)
    _, manifest = _publish_timeframe_fixture(web, timeframe)
    response = web.client.post("/api/predict", json={"file_path": manifest["file_id"]})
    assert response.status_code == 200
    expected = web.frame.timestamps.iloc[-1].tz_localize("UTC") + pd.Timedelta(frequency)
    assert pd.Timestamp(response.json["prediction_results"][0]["timestamp"]) == expected


def test_unverified_latest_keeps_last_gap_fallback(web):
    web.frame.loc[11, "timestamps"] += pd.Timedelta(days=3)
    web.frame.to_csv(web.source, index=False)
    request = {key: value for key, value in web.request.items() if key != "start_date"}
    response = web.client.post("/api/predict", json=request)
    assert response.status_code == 200
    expected = web.frame.timestamps.iloc[-1] + (web.frame.timestamps.iloc[-1] - web.frame.timestamps.iloc[-2])
    assert pd.Timestamp(response.json["prediction_results"][0]["timestamp"]) == expected


def test_curated_committed_wrong_byte_offset_cannot_change_selected_rows(web):
    from finetune.utils.exact_resume import json_digest

    bars, manifest = _large_timeframe_fixture(web)
    manifest["byte_index"]["records"][1]["offset"] += 1
    parent_path = bars.parent.parent / "provenance.json"
    parent = json.loads(parent_path.read_text())
    parent["frames"]["H1"]["byte_index"] = manifest["byte_index"]
    parent.pop("identity")
    parent["identity"] = json_digest(parent)
    parent_path.write_text(json.dumps(parent))
    manifest["parent_identity"] = parent["identity"]
    manifest.pop("identity")
    manifest["identity"] = json_digest(manifest)
    bars.with_name("provenance.json").write_text(json.dumps(manifest))
    request = {"file_path": manifest["file_id"], "lookback": 4, "pred_len": 3,
               "start_date": web.frame.timestamps.iloc[4096].isoformat()}
    response = web.client.post("/api/predict", json=request)
    assert response.status_code == 400
    assert not web.predictor.calls


def test_curated_stream_change_never_publishes_retained_window(web, monkeypatch):
    bars, manifest = _large_timeframe_fixture(web)
    real_scan = safe_files.scan_regular_file_nofollow

    def mutate_scan(path, consume=None, **kwargs):
        changed = False

        def collect(offset, chunk):
            nonlocal changed
            if consume is not None:
                consume(offset, chunk)
            if not changed:
                changed = True
                with bars.open("r+b") as stream:
                    stream.seek(-3, 2)
                    stream.write(b"9")

        return real_scan(path, collect, chunk_size=128, **kwargs)

    monkeypatch.setattr(safe_files, "scan_regular_file_nofollow", mutate_scan)
    response = web.client.post("/api/predict", json={
        "file_path": manifest["file_id"], "lookback": 4, "pred_len": 3,
        "start_date": web.frame.timestamps.iloc[0].isoformat(),
    })
    assert response.status_code == 400
    assert not web.predictor.calls and not web.results_dir.exists()


@pytest.mark.parametrize("schema", [1, 2, 3])
def test_curated_listing_does_not_hash_but_data_routes_verify(web, monkeypatch, schema):
    from finetune.utils.exact_resume import file_digest, json_digest

    if schema == 1:
        file_id = f"training/{'a' * 32}/bars.csv"
        bars = web.data_dir / file_id
        bars.parent.mkdir(parents=True)
        web.frame.to_csv(bars, index=False)
        manifest = {
            "schema_version": 1, "file_id": file_id, "sha256": file_digest(bars),
            "source_sha256": "b" * 64, "rows": len(web.frame),
            "contract": {"instrument": "XAUUSD", "bar_timestamp": "close", "bar_interval": "1h"},
        }
        manifest["identity"] = json_digest(manifest)
        bars.with_name("provenance.json").write_text(json.dumps(manifest))
    else:
        bars, manifest = _publish_timeframe_fixture(web, schema=schema)
    scans = []
    original = safe_files.scan_regular_file_nofollow

    def counted(path, *args, **kwargs):
        scans.append(Path(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(safe_files, "scan_regular_file_nofollow", counted)
    listed = web.client.get("/api/data-files")
    assert listed.status_code == 200
    assert {item["id"] for item in listed.get_json()} == {"prices.csv", manifest["file_id"]}
    listing_scans = len(scans)
    scans.clear()
    request = {**web.request, "file_path": manifest["file_id"]}
    for endpoint in ("/api/load-data", "/api/predict"):
        assert web.client.post(endpoint, json=request).status_code == 200
        assert bars in scans
        scans.clear()
    changed = web.frame.copy()
    changed.loc[0, "close"] += 0.25
    changed.to_csv(bars, index=False)
    for endpoint in ("/api/load-data", "/api/predict"):
        response = web.client.post(endpoint, json=request)
        assert response.status_code == 400
        assert "changed" in response.get_json()["error"]
        assert bars in scans
        scans.clear()
    assert len(web.predictor.calls) == 1
    assert listing_scans == 0, f"listing computed {listing_scans} curated dataset hashes"


@pytest.mark.parametrize("extension", ["csv", pytest.param("feather", marks=pytest.mark.skipif(
    importlib.util.find_spec("pyarrow") is None, reason="Feather needs pyarrow, which the locked runtime omits"))])
@pytest.mark.parametrize("endpoint", ["/api/load-data", "/api/predict"])
@pytest.mark.parametrize("replacement", ["file", "ancestor"])
def test_generic_data_open_rejects_symlink_swap(web, monkeypatch, extension, endpoint, replacement):
    directory = web.data_dir / "nested"
    directory.mkdir()
    source = directory / f"prices.{extension}"
    if extension == "csv":
        web.frame.to_csv(source, index=False)
    else:
        web.frame.to_feather(source)
    request = {**web.request, "file_path": f"nested/prices.{extension}"}
    assert web.client.post(endpoint, json=request).status_code == 200
    calls_before = len(web.predictor.calls)
    original = web_app.training_provenance

    def swapped(*args, **kwargs):
        provenance = original(*args, **kwargs)
        if replacement == "file":
            outside = web.data_dir.parent / f"outside.{extension}"
            source.rename(outside)
            source.symlink_to(outside)
        else:
            outside = web.data_dir.parent / "outside"
            directory.rename(outside)
            directory.symlink_to(outside, target_is_directory=True)
        return provenance

    monkeypatch.setattr(web_app, "training_provenance", swapped)
    response = web.client.post(endpoint, json=request)
    assert response.status_code == 400
    assert "Failed to load file" in response.get_json()["error"]
    assert len(web.predictor.calls) == calls_before


def test_hub_checkpoints_load_at_the_revisions_of_the_checkpoint_manifest(web, monkeypatch):
    from tests.test_core_numerics import tiny_pair

    pinned = {}
    for filename in ("checkpoint-manifest.json", "checkpoint-manifest-mini.json", "checkpoint-manifest-base.json"):
        manifest = json.loads((ROOT / "evidence" / filename).read_text())
        for artifact in manifest["artifacts"]:
            assert pinned.setdefault(artifact["repo_id"], artifact["revision"]) == artifact["revision"]
    assert web_app.PINNED_HUB_REVISIONS == pinned
    tiny_model, tiny_tokenizer = tiny_pair()
    loads = []

    def record(result):
        def load(repo_id, **kwargs):
            loads.append((repo_id, kwargs.get("revision")))
            return result
        return load

    monkeypatch.setattr(web_app.KronosTokenizer, "from_pretrained", record(tiny_tokenizer))
    monkeypatch.setattr(web_app.Kronos, "from_pretrained", record(tiny_model))
    for key in ("kronos-mini", "kronos-small", "kronos-base"):
        assert web.client.post("/api/load-model", json={"model_key": key, "device": "cpu"}).status_code == 200
    assert loads == [
        ("NeoQuasar/Kronos-Tokenizer-2k", pinned["NeoQuasar/Kronos-Tokenizer-2k"]),
        ("NeoQuasar/Kronos-mini", pinned["NeoQuasar/Kronos-mini"]),
        ("NeoQuasar/Kronos-Tokenizer-base", pinned["NeoQuasar/Kronos-Tokenizer-base"]),
        ("NeoQuasar/Kronos-small", pinned["NeoQuasar/Kronos-small"]),
        ("NeoQuasar/Kronos-Tokenizer-base", pinned["NeoQuasar/Kronos-Tokenizer-base"]),
        ("NeoQuasar/Kronos-base", pinned["NeoQuasar/Kronos-base"]),
    ]


def test_a_forecast_record_says_how_many_sampled_bars_were_not_valid_candles(web, monkeypatch):
    from model.kronos import enforce_ohlc_invariants

    def two_paths_one_broken(**kwargs):
        raw = np.tile([12.0, 14.0, 1.0, 13.0, 0.0, 0.0], (1, 2, kwargs["pred_len"], 1))
        raw[0, 1, 0, 1] = 12.5  # a high under its own close
        return ForecastResult(raw_paths=raw, repaired_paths=enforce_ohlc_invariants(raw),
                              timestamps=[pd.DatetimeIndex(kwargs["y_timestamp"])], metadata={"fixture": "one invalid bar"})

    monkeypatch.setattr(web.predictor, "forecast", two_paths_one_broken)
    response = web.client.post("/api/predict", json={**web.request, "sample_count": 2})

    assert response.status_code == 200
    saved = ForecastReceiptStore(web.results_dir).load(response.json["receipt_id"])
    repair = saved["provenance"]["forecast_checks"]["repair"]
    assert repair["paths"] == 2 and repair["bars"] == 6
    assert repair["invalid_bars"] == 1 and repair["path_share_with_an_invalid_bar"] == 0.5
    assert repair["invalid_bars_by_reason"]["high_below_open_or_close"] == 1


def test_a_forecast_of_valid_candles_records_nothing_to_repair(web):
    response = web.client.post("/api/predict", json=web.request)

    assert response.status_code == 200
    saved = ForecastReceiptStore(web.results_dir).load(response.json["receipt_id"])
    assert saved["provenance"]["forecast_checks"]["repair"]["invalid_bars"] == 0


def test_a_forecast_record_says_whether_the_sampled_paths_agree(web):
    # The fixture's paths all close at 13 while the four context closes are 11, 12, 13, 14.
    response = web.client.post("/api/predict", json={**web.request, "sample_count": 5})

    assert response.status_code == 200
    saved = ForecastReceiptStore(web.results_dir).load(response.json["receipt_id"])
    (agreement,) = saved["provenance"]["forecast_checks"]["agreement"]
    assert agreement["paths"] == 5
    assert agreement["share_of_paths_below_last_close_at_horizon"] == 1.0
    assert agreement["median_move_in_window_sd"] == pytest.approx(-1.0 / np.std([11.0, 12.0, 13.0, 14.0]))
    assert agreement["triggers"] == ["paths_same_side_at_horizon", "first_bar_band_excludes_last_close"]
    assert agreement["degenerate"] is True


def test_agreement_is_measured_against_the_context_rows_the_model_consumed(web):
    # Eight bars requested, four consumed: closes 15, 16, 17, 18 against paths closing at 13.
    response = web.client.post("/api/predict", json={**web.request, "lookback": 8, "sample_count": 5})

    assert response.status_code == 200
    saved = ForecastReceiptStore(web.results_dir).load(response.json["receipt_id"])
    (agreement,) = saved["provenance"]["forecast_checks"]["agreement"]
    assert agreement["median_move_in_window_sd"] == pytest.approx(-5.0 / np.std([15.0, 16.0, 17.0, 18.0]))


def test_one_sampled_path_is_recorded_without_judging_agreement(web):
    response = web.client.post("/api/predict", json=web.request)

    assert response.status_code == 200
    saved = ForecastReceiptStore(web.results_dir).load(response.json["receipt_id"])
    (agreement,) = saved["provenance"]["forecast_checks"]["agreement"]
    assert agreement["paths"] == 1 and agreement["paths_same_side_at_horizon"] is None
    assert agreement["degenerate"] is False


@pytest.mark.parametrize("damage", ["missing key", "unexpected key"])
def test_a_checkpoint_that_does_not_fit_the_class_is_refused_and_the_loaded_model_kept(web, monkeypatch, tmp_path, damage):
    import torch
    from safetensors.torch import load_file, save_file
    from tests.test_core_numerics import tiny_pair

    tiny_model, tiny_tokenizer = tiny_pair()
    tiny_model.save_pretrained(tmp_path / "model")
    tiny_tokenizer.save_pretrained(tmp_path / "tokenizer")
    entry = {**web_app.AVAILABLE_MODELS["kronos-small"], "model_id": str(tmp_path / "model"),
             "tokenizer_id": str(tmp_path / "tokenizer"), "context_length": 16}
    monkeypatch.setitem(web_app.AVAILABLE_MODELS, "kronos-small", entry)
    payload = {"model_key": "kronos-small", "device": "cpu"}
    assert web.client.post("/api/load-model", json=payload).status_code == 200  # the intact pair loads
    loaded = web_app.predictor

    weights = tmp_path / "model" / "model.safetensors"
    state = load_file(weights)
    if damage == "missing key":
        state.pop(sorted(state)[0])
    else:
        state["block_the_class_does_not_have.weight"] = torch.zeros(2)
    save_file(state, weights)
    refused = web.client.post("/api/load-model", json=payload)

    assert refused.status_code == 500
    assert web_app.predictor is loaded


@pytest.mark.parametrize("change", [
    {"tokenizer_id": "NeoQuasar/Kronos-Tokenizer-2k"},  # Kronos-small was released with Tokenizer-base
    {"model_id": "NeoQuasar/Kronos-mini"},
])
def test_a_registry_entry_that_is_not_a_released_pair_is_not_loaded(web, monkeypatch, change):
    from tests.test_core_numerics import tiny_pair

    tiny_model, tiny_tokenizer = tiny_pair()
    monkeypatch.setattr(web_app.KronosTokenizer, "from_pretrained", lambda *_, **__: tiny_tokenizer)
    monkeypatch.setattr(web_app.Kronos, "from_pretrained", lambda *_, **__: tiny_model)
    monkeypatch.setitem(web_app.AVAILABLE_MODELS, "kronos-small", {**web_app.AVAILABLE_MODELS["kronos-small"], **change})
    before = web_app.predictor
    response = web.client.post("/api/load-model", json={"model_key": "kronos-small", "device": "cpu"})

    assert response.status_code == 500
    assert web_app.predictor is before


def test_a_predictor_and_tokenizer_of_different_token_widths_are_not_loaded(web, monkeypatch):
    from model import KronosTokenizer
    from tests.test_core_numerics import tiny_pair

    tiny_model, _ = tiny_pair()
    wider = KronosTokenizer(d_in=6, d_model=16, n_heads=4, ff_dim=32, n_enc_layers=2, n_dec_layers=2,
                            ffn_dropout_p=0.0, attn_dropout_p=0.0, resid_dropout_p=0.0, s1_bits=3, s2_bits=2,
                            beta=0.25, gamma0=1.0, gamma=1.0, zeta=1.0, group_size=1)
    monkeypatch.setattr(web_app.KronosTokenizer, "from_pretrained", lambda *_, **__: wider)
    monkeypatch.setattr(web_app.Kronos, "from_pretrained", lambda *_, **__: tiny_model)
    before = web_app.predictor
    response = web.client.post("/api/load-model", json={"model_key": "kronos-small", "device": "cpu"})

    assert response.status_code == 500
    assert web_app.predictor is before


@pytest.mark.parametrize("cuda,mps,expected", [
    (True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu"),
])
def test_the_device_selector_preselects_the_accelerator_the_machine_has(web, monkeypatch, cuda, mps, expected):
    import re
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    page = web.client.get("/").get_data(as_text=True)

    selector = re.search(r'<select id="device-select">(.*?)</select>', page, re.S).group(1)
    assert re.findall(r'<option value="(\w+)"[^>]*\bselected\b', selector) == [expected]
    assert re.findall(r'<option value="(\w+)"', selector) == ["cpu", "cuda", "mps"]


def test_an_explicit_device_choice_is_what_the_model_loads_on(web, monkeypatch):
    import torch
    from tests.test_core_numerics import tiny_pair

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    tiny_model, tiny_tokenizer = tiny_pair()
    monkeypatch.setattr(web_app.KronosTokenizer, "from_pretrained", lambda *_, **__: tiny_tokenizer)
    monkeypatch.setattr(web_app.Kronos, "from_pretrained", lambda *_, **__: tiny_model)
    response = web.client.post("/api/load-model", json={"model_key": "kronos-small", "device": "cpu"})

    assert response.status_code == 200
    assert str(web_app.predictor.device) == "cpu"


def test_native_web_predictor_forwards_sampling_cache_seed_and_generator():
    from webui.native_forecast import NativeWebPredictor

    calls = []

    class StubEngine:
        def forecast_results(self, request, *, provenance=None):
            calls.append((request, provenance))
            return {"web": {"ok": True}}

    df = pd.DataFrame({
        "open": [10.0, 11.0],
        "high": [12.0, 13.0],
        "low": [9.0, 10.0],
        "close": [11.0, 12.0],
        "volume": [100.0, 110.0],
    })
    x_ts = pd.Series(pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC"))
    y_ts = pd.Series(pd.date_range("2024-01-01 02:00", periods=1, freq="h", tz="UTC"))
    predictor = NativeWebPredictor(StubEngine(), "cpu", 512, {})

    out = predictor.forecast(
        df=df, x_timestamp=x_ts, y_timestamp=y_ts, pred_len=1,
        T=1.0, top_p=0.9, sample_count=2, provenance={"source": "unit"},
    )
    assert out == {"ok": True}
    req, prov = calls[-1]
    assert prov == {"source": "unit"}
    assert req["schema_version"] == 1 and req["request_id"] == "web" and req["use_cache"] is False
    spec = req["series"][0]
    assert spec["sampling"] == {"temperature": 1.0, "top_k": 0, "top_p": 0.9}
    assert isinstance(spec["seed"], int) and 0 <= spec["seed"] < 2**63

    predictor.forecast(
        df=df, x_timestamp=x_ts, y_timestamp=y_ts, pred_len=1,
        T=0.8, top_p=0.95, sample_count=3, provenance={"source": "explicit"},
        timeframe="H1", top_k=5, seed=42, use_cache=True, generator="torch_multinomial",
    )
    req2, _ = calls[-1]
    assert req2["use_cache"] is True
    spec2 = req2["series"][0]
    assert spec2["seed"] == 42 and spec2["timeframe"] == "H1"
    assert spec2["sampling"] == {
        "temperature": 0.8, "top_k": 5, "top_p": 0.95, "generator": "torch_multinomial",
    }

    predictor.forecast(
        df=df, x_timestamp=x_ts, y_timestamp=y_ts, pred_len=1,
        T=1.0, top_p=1.0, sample_count=1, provenance={},
        seed=0, generator="native_splitmix64_inverse_cdf",
    )
    assert calls[-1][0]["series"][0]["seed"] == 0
    assert calls[-1][0]["series"][0]["sampling"]["generator"] == "native_splitmix64_inverse_cdf"


@pytest.mark.parametrize(("kwargs", "match"), [
    ({"top_k": -1}, "top_k"),
    ({"top_k": True}, "top_k"),
    ({"top_k": 1.5}, "top_k"),
    ({"use_cache": 1}, "use_cache"),
    ({"use_cache": "true"}, "use_cache"),
    ({"seed": -1}, "seed"),
    ({"seed": 2**63}, "seed"),
    ({"seed": False}, "seed"),
    ({"seed": 1.0}, "seed"),
    ({"generator": "splitmix64"}, "generator"),
    ({"generator": "unknown"}, "generator"),
    ({"generator": 123}, "generator"),
])
def test_native_web_predictor_rejects_invalid_forecast_options(kwargs, match):
    from webui.native_forecast import NativeWebPredictor

    class NeverCalledEngine:
        def forecast_results(self, request, *, provenance=None):
            raise AssertionError("engine should not be called on invalid options")

    df = pd.DataFrame({"open": [1.0], "high": [2.0], "low": [0.5], "close": [1.5]})
    x_ts = pd.Series(pd.date_range("2024-01-01", periods=1, freq="h", tz="UTC"))
    y_ts = pd.Series(pd.date_range("2024-01-01 01:00", periods=1, freq="h", tz="UTC"))
    predictor = NativeWebPredictor(NeverCalledEngine(), "cpu", 512, {})
    with pytest.raises(ValueError, match=match):
        predictor.forecast(
            df=df, x_timestamp=x_ts, y_timestamp=y_ts, pred_len=1,
            T=1.0, top_p=0.9, sample_count=1, provenance={}, **kwargs,
        )
