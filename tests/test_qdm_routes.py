"""Real Flask HTTP boundaries with private filesystem state, no forecast imports."""
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time

from flask import Flask
import pytest

from kronos_ops import qdm
from webui.qdm_routes import bp
from kronos_ops.qdm_dataset import publish_qdm_csv

pytestmark = pytest.mark.allow_hosts(["127.0.0.1"])


@pytest.fixture
def web(tmp_path, monkeypatch):
    for key in ("KRONOS_QDM_RUNTIME", "KRONOS_QDM_STATE_DIR", "KRONOS_QDM_PARALLELISM", "KRONOS_QDM_TICK_RUNTIME"):
        monkeypatch.delenv(key, raising=False)
    app = Flask(__name__, template_folder=str(Path(__file__).resolve().parents[1] / "webui" / "templates"))
    app.config.update(TESTING=True, KRONOS_DATA_DIR=str(tmp_path / "data"))
    app.register_blueprint(bp)
    return app, app.test_client()


def post(client, path="/api/qdm/jobs", payload=None, **kwargs):
    return client.post(path, json=payload if payload is not None else {"action": "publish", "symbol": "XAUUSD"},
                       headers={"Origin": "http://localhost"}, **kwargs)


def configure(app, tmp_path):
    runtime = tmp_path / "runtime"
    (runtime / "internal").mkdir(parents=True)
    (runtime / "user" / "settings").mkdir(parents=True)
    # Not a symlink: multi-call coreutils (Ubuntu 26.04) dispatch on argv[0] and reject "qdmcli".
    (runtime / "qdmcli").write_text(f'#!/bin/sh\nexec {shutil.which("true")} "$@"\n')
    (runtime / "qdmcli").chmod(0o755)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    (runtime / "internal" / "AppSettings.txt").write_text(f"<Settings><AppWebServerPortQDM>{port}</AppWebServerPortQDM></Settings>")
    # Invalid native settings intentionally produce a safe asynchronous failure.
    (runtime / "user" / "settings" / "settings.xml").write_text("<Settings/>")
    app.config.update(KRONOS_QDM_RUNTIME=str(runtime), KRONOS_QDM_STATE_DIR=str(tmp_path / "state"))
    return runtime


def test_nonconfigured_status_and_page_are_useful(web):
    _, client = web
    response = client.get("/api/qdm/status")
    assert response.status_code == 200
    body = response.get_json()
    assert body["configured"] is False
    assert body["runtime_available"] is False
    assert body["dataset"] is None
    assert body["active_job"] is None
    limits = body["parallelism"]
    assert limits["minimum"] == 1
    assert limits["maximum"] == 10
    assert type(limits["default"]) is int
    assert limits["minimum"] <= limits["default"] <= limits["maximum"]
    assert client.get("/data").status_code == 200
    rejected = post(client)
    assert rejected.status_code == 503
    assert rejected.get_json()["error"]["code"] == "not_configured"


@pytest.mark.parametrize("headers", [
    {}, {"Origin": "null"}, {"Origin": "https://attacker.invalid"},
    {"Origin": "http://localhost:9999"}, {"Origin": "http://user@localhost"},
    {"Origin": "http://localhost", "Sec-Fetch-Site": "cross-site"},
    {"Sec-Fetch-Site": "same-site"}, {"Origin": "http://localhost/path"},
])
def test_mutations_require_same_origin(web, headers):
    _, client = web
    response = client.post("/api/qdm/jobs", json={"action": "publish", "symbol": "XAUUSD"}, headers=headers)
    assert response.status_code == 403
    assert response.get_json()["error"]["code"] == "same_origin_required"
    cancelled = client.post("/api/qdm/jobs/" + "a" * 32 + "/cancel", json={}, headers=headers)
    assert cancelled.status_code == 403


def test_fetch_metadata_and_explicit_default_port_are_same_origin(web):
    _, client = web
    for headers in ({"Sec-Fetch-Site": "same-origin"}, {"Origin": "http://localhost:80"}):
        response = client.post("/api/qdm/jobs", json={"action": "publish", "symbol": "XAUUSD"}, headers=headers)
        assert response.status_code == 503
        assert response.get_json()["error"]["code"] == "not_configured"


@pytest.mark.parametrize("body", [
    'null', '[]', '{"action":"publish","action":"download"}',
    '{"parallelism":NaN}', '{"parallelism":Infinity}', '{', '{"parallelism":-Infinity}',
])
def test_strict_json_rejects_ambiguous_or_nonfinite_body(web, body):
    _, client = web
    response = client.post("/api/qdm/jobs", data=body, content_type="application/json", headers={"Origin": "http://localhost"})
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_json"


def test_json_type_and_size_are_bounded(web):
    _, client = web
    response = client.post("/api/qdm/jobs", data="{}", headers={"Origin": "http://localhost"})
    assert response.status_code == 415
    response = client.post("/api/qdm/jobs", data='{"x":"' + "a" * 4097 + '"}', content_type="application/json", headers={"Origin": "http://localhost"})
    assert response.status_code == 413


@pytest.mark.parametrize("payload", [
    {"action": "shell", "symbol": "XAUUSD"}, {"action": [], "symbol": "XAUUSD"},
    {"action": "publish", "symbol": "EURUSD"}, {"action": "publish"},
    {"action": "publish", "symbol": "XAUUSD", "path": "/private/input.csv"},
    {"action": "publish", "symbol": "XAUUSD", "command": "anything"},
    {"action": "publish", "symbol": "XAUUSD", "parallelism": True},
    {"action": "publish", "symbol": "XAUUSD", "parallelism": 32},
    {"action": "publish", "symbol": "XAUUSD", "datefrom": "2000.01.01"},
])
def test_api_never_accepts_commands_paths_symbols_or_coerced_limits(web, payload):
    _, client = web
    response = post(client, payload=payload)
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_request"
    assert "/private/" not in response.get_data(as_text=True)


def test_unknown_job_and_cancel_validation(web):
    _, client = web
    assert client.get("/api/qdm/jobs/not-an-id").status_code == 404
    path = "/api/qdm/jobs/" + "a" * 32 + "/cancel"
    assert post(client, path, payload={}).status_code == 404
    assert post(client, path, payload={"pid": os.getpid()}).status_code == 400


def test_changed_dataset_remains_recoverable_through_status(web, tmp_path):
    app, client = web
    configure(app, tmp_path)
    source = tmp_path / "source.csv"
    source.write_text(
        "Date,Time,Open,High,Low,Close,Volume\n"
        "2025.01.02,12:00,2640,2642,2639,2641,10\n"
        "2025.01.02,12:01,2641,2643,2640,2642,11\n"
    )
    data = Path(app.config["KRONOS_DATA_DIR"])
    published = publish_qdm_csv(source, data)
    valid = client.get("/api/qdm/status").get_json()
    assert valid["dataset"]["rows"] == 2
    assert valid["dataset_error"] is None
    with (data / published["file_id"]).open("ab") as artifact:
        artifact.write(b"\n")
    changed = client.get("/api/qdm/status")
    assert changed.status_code == 200
    body = changed.get_json()
    assert body["configured"] and body["runtime_available"]
    assert body["dataset"] is None
    assert body["dataset_error"]["code"] == "dataset_unavailable"
    assert str(tmp_path) not in changed.get_data(as_text=True)
    replacement = publish_qdm_csv(source, data)
    recovered = client.get("/api/qdm/status").get_json()
    assert recovered["dataset"]["file_id"] == replacement["file_id"]
    assert recovered["dataset_error"] is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Native worker requires Linux")
def test_real_detached_job_api_and_terminal_cancel_are_durable(web, tmp_path):
    app, client = web
    configure(app, tmp_path)
    response = post(client)
    assert response.status_code == 202
    identifier = response.get_json()["job"]["id"]
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        result = client.get("/api/qdm/jobs/" + identifier)
        assert result.status_code == 200
        job = result.get_json()["job"]
        if job["status"] in qdm.TERMINAL:
            break
        time.sleep(0.05)
    assert job["status"] == "failed"
    assert job["error"]["code"] == "invalid_settings"
    assert str(tmp_path) not in json.dumps(job)
    before = client.get("/api/qdm/status").get_json()
    assert before["active_job"] is None
    assert before["last_job"] == job
    cancelled = post(client, "/api/qdm/jobs/" + identifier + "/cancel", payload={})
    assert cancelled.status_code == 202
    assert cancelled.get_json()["job"] == job


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Native worker requires Linux")
def test_cross_process_busy_is_http_conflict(web, tmp_path):
    app, client = web
    runtime = configure(app, tmp_path)
    fd = qdm._lock(runtime)
    try:
        response = post(client)
        assert response.status_code == 409
        assert response.get_json()["error"]["code"] == "busy"
        assert client.get("/api/qdm/status").get_json()["external_busy"] is True
    finally:
        os.close(fd)


def test_tick_preview_is_bounded_and_separate_from_m1(web, tmp_path):
    from kronos_ops.qdm_ticks import publish_qdm_ticks
    app, client = web
    source = tmp_path / "ticks.csv"
    source.write_text("timestamps,bid,ask\n2025-01-02T12:00:00.123+00:00,2640,2641\n2025-01-02T12:00:00.123+00:00,2640.1,2641.1\n")
    summary = publish_qdm_ticks(source, app.config["KRONOS_DATA_DIR"])
    body = client.get("/api/qdm/status").get_json()
    assert body["dataset"] is None
    assert body["tick_dataset"] == summary
    assert body["capabilities"]["timeframes"] == ["M1", "tick"]
    response = client.get("/api/qdm/ticks?limit=1")
    assert response.status_code == 200
    assert len(response.get_json()["rows"]) == 1
    assert response.get_json()["rows"][0]["bid_volume"] is None
    assert str(tmp_path) not in response.get_data(as_text=True)


@pytest.mark.parametrize("query", ["limit=0", "limit=101", "limit=-1", "limit=1.2", "limit=true",
                                   "limit=1&limit=2", "path=/private", "limit="])
def test_tick_preview_rejects_unbounded_or_ambiguous_parameters(web, query):
    _, client = web
    assert client.get("/api/qdm/ticks?" + query).status_code == 400


def test_tick_preview_empty_and_corrupt_states(web, tmp_path):
    from kronos_ops.qdm_ticks import publish_qdm_ticks
    app, client = web
    assert client.get("/api/qdm/ticks").get_json() == {"dataset": None, "rows": []}
    source = tmp_path / "ticks.csv"
    source.write_text("timestamps,bid,ask\n2025-01-02T12:00:00.123+00:00,2640,2641\n")
    summary = publish_qdm_ticks(source, app.config["KRONOS_DATA_DIR"])
    (Path(app.config["KRONOS_DATA_DIR"]) / summary["file_id"]).write_text("changed")
    response = client.get("/api/qdm/ticks")
    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "dataset_unavailable"
    status = client.get("/api/qdm/status").get_json()
    assert status["tick_dataset"] is None
    assert status["tick_dataset_error"]["code"] == "dataset_unavailable"


def test_tick_job_requires_explicit_isolated_runtime(web, tmp_path):
    app, client = web
    runtime = configure(app, tmp_path)
    app.config["KRONOS_QDM_TICK_RUNTIME"] = str(runtime)
    response = post(client, payload={"action": "download", "symbol": "XAUUSD", "timeframe": "tick"})
    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "tick_runtime_required"
