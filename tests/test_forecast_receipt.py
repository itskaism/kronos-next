"""Behavioral receipt integrity, storage and read-only HTTP boundaries."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import importlib
import json
import multiprocessing

import numpy as np
import pandas as pd
import pytest

from model.forecast import ForecastResult
from kronos_ops.forecast_receipt import (
    ForecastReceiptStore, build_forecast_receipt, compare_receipts, content_hash,
    receipt_view, validate_receipt,
)


def make_receipt(*, shift=0.0, origin="2026-10-23T00:00:00", horizon=3, created_at=None, calendar="24/7"):
    raw = np.tile([10., 12., 8., 11., 100., 1100.], (1, 2, horizon, 1))
    raw[0, 1, :, :4] += shift
    targets = pd.date_range("2026-10-24", periods=horizon, freq="h")
    result = ForecastResult(raw_paths=raw, repaired_paths=raw.copy(),
                            timestamps=[targets],
                            metadata={
                                "checkpoints": {key: {"kind": "current_state_dict_sha256", "sha256": "a" * 64}
                                                for key in ("model", "tokenizer")},
                                "series": [{"data_sha256": "b" * 64, "context_timestamps": [origin],
                                            "forecast_timestamps": [value.isoformat() for value in targets],
                                            "timezone": "None"}],
                            })
    return build_forecast_receipt(result, provenance={
        "origin": origin, "data_sha256": "b" * 64, "calendar": calendar, "instrument": "TEST",
    }, created_at=created_at)


def test_receipt_roundtrip_preserves_full_paths_and_hashes(tmp_path):
    store = ForecastReceiptStore(tmp_path / "receipts")
    receipt = make_receipt(shift=2)
    receipt_id = store.save(receipt)
    assert store.load(receipt_id) == receipt
    assert receipt["forecast_sha256"] == content_hash(receipt["forecast"])
    assert receipt["summary"]["raw"]["mean"][0][0][3] == 12
    assert receipt["summary"]["raw"]["quantiles"]["0.1"][0][0][3] == pytest.approx(11.2)
    assert receipt["summary"]["quantile_calibration"] == "uncalibrated"
    before = (store.root / f"{receipt_id}.json").stat().st_mtime_ns
    assert store.save(receipt) == receipt_id
    assert (store.root / f"{receipt_id}.json").stat().st_mtime_ns == before


@pytest.mark.parametrize("field", ["forecast", "provenance", "summary"])
def test_content_tampering_fails_closed(tmp_path, field):
    store = ForecastReceiptStore(tmp_path)
    receipt = make_receipt()
    receipt_id = store.save(receipt)
    tampered = deepcopy(receipt)
    tampered[field]["tampered"] = True
    (tmp_path / f"{receipt_id}.json").write_text(json.dumps(tampered))
    assert store.detail(receipt_id)["state"] == "invalid"
    assert store.list()["items"][0]["state"] == "invalid"
    with pytest.raises(ValueError):
        store.save(receipt)


def test_recomputed_outer_hash_does_not_allow_wrong_summary():
    receipt = make_receipt()
    receipt["summary"]["changed_values"] = 17
    receipt["receipt_id"] = content_hash({k: v for k, v in receipt.items() if k != "receipt_id"})
    with pytest.raises(ValueError, match="summary mismatch"):
        validate_receipt(receipt)


def test_missing_and_stale_partial_replay_are_distinct(tmp_path):
    store = ForecastReceiptStore(tmp_path)
    assert store.list()["state"] == "missing"
    assert store.detail("0" * 64)["state"] == "missing"
    old = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    view = receipt_view(make_receipt(created_at=old, calendar="unknown"))
    assert view["states"] == ["replay", "partial", "stale"]
    assert view["state"] == "stale"
    assert any("calendar" in issue for issue in view["quality_issues"])


def test_oversized_artifact_rejected_on_read_and_write(tmp_path):
    receipt = make_receipt()
    store = ForecastReceiptStore(tmp_path, max_bytes=1024)
    with pytest.raises(ValueError, match="byte limit"):
        store.save(receipt)
    (tmp_path / (receipt["receipt_id"] + ".json")).write_bytes(b" " * 1025)
    assert store.detail(receipt["receipt_id"])["state"] == "invalid"


def test_store_cap_never_evicts_receipts(tmp_path):
    store = ForecastReceiptStore(tmp_path, max_files=1)
    first, second = make_receipt(), make_receipt(shift=2)
    store.save(first)
    with pytest.raises(OSError, match="full"):
        store.save(second)
    assert store.load(first["receipt_id"]) == first
    assert store.save(first) == first["receipt_id"]


def test_concurrent_writes_respect_cap(tmp_path):
    def save(receipt):
        try:
            ForecastReceiptStore(tmp_path, max_files=1).save(receipt)
            return True
        except OSError:
            return False
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(save, [make_receipt(), make_receipt(shift=2)])) == [False, True]
    assert len(list(tmp_path.glob("*.json"))) == 1


@pytest.mark.parametrize("ancestor", [False, True])
def test_symlink_containment(tmp_path, ancestor):
    outside = tmp_path / "outside"
    outside.mkdir()
    receipt = make_receipt()
    if ancestor:
        root = tmp_path / "link"
        root.symlink_to(outside, target_is_directory=True)
        with pytest.raises(OSError):
            ForecastReceiptStore(root).save(receipt)
        assert not list(outside.iterdir())
    else:
        root = tmp_path / "receipts"
        root.mkdir()
        target = outside / "result.json"
        target.write_text(json.dumps(receipt))
        (root / (receipt["receipt_id"] + ".json")).symlink_to(target)
        assert ForecastReceiptStore(root).detail(receipt["receipt_id"])["state"] == "invalid"


@pytest.mark.parametrize("kwargs, reason", [
    ({"origin": "2026-10-22T00:00:00"}, "computed series 0 context_timestamps differs"),
    ({"horizon": 2}, "target timestamps differ"),
    ({"calendar": "unknown"}, "calendar identity unknown"),
])
def test_incompatible_comparison_does_not_truncate(kwargs, reason):
    comparison = compare_receipts(make_receipt(), make_receipt(**kwargs))
    assert not comparison["compatible"]
    assert reason in comparison["reasons"]
    assert "mean_delta_right_minus_left" not in comparison


def test_exact_cohorts_can_compare_different_sample_values():
    comparison = compare_receipts(make_receipt(), make_receipt(shift=2))
    assert comparison["compatible"]
    assert comparison["mean_delta_right_minus_left"]["raw"][0] == [[1, 1, 1, 1, 0, 0]] * 3


def test_nonpositive_close_volatility_is_unavailable():
    receipt = make_receipt()
    payload = receipt["forecast"]
    payload["raw_paths"][0][0][0][3] = 0
    payload["repaired_paths"][0][0][0][3] = 0
    payload["repaired_paths"][0][0][0][2] = 0
    result = ForecastResult.from_dict(payload)
    rebuilt = build_forecast_receipt(result, provenance=receipt["provenance"])
    assert rebuilt["summary"]["analytics"]["raw"]["volatility"] is None


@pytest.fixture
def routes(tmp_path, monkeypatch):
    module = importlib.import_module("webui.app")
    monkeypatch.setenv("KRONOS_FORECAST_RECEIPTS_DIR", str(tmp_path))
    monkeypatch.setenv("KRONOS_PREDICTION_RESULTS_MAX_FILES", "100")
    monkeypatch.setitem(module.app.config, "TESTING", True)
    with module.app.test_client() as client:
        yield client, ForecastReceiptStore(tmp_path)


def test_read_only_routes_load_real_saved_receipts(routes):
    client, store = routes
    first, second = make_receipt(), make_receipt(shift=2)
    for receipt in (first, second):
        store.save(receipt)
    listing = client.get("/api/forecast-receipts")
    assert listing.status_code == 200
    assert len(listing.json["items"]) == 2
    response = client.get("/api/forecast-receipts/" + first["receipt_id"], headers={"Origin": "https://untrusted.example"})
    assert response.status_code == 200
    assert response.json["forecast"] == first["forecast"]
    assert "replay" in response.json["states"]
    compared = client.get("/api/forecast-receipts/compare", query_string={"left": first["receipt_id"], "right": second["receipt_id"]})
    assert compared.status_code == 200
    assert compared.json["compatible"]
    assert client.post("/api/forecast-receipts").status_code == 405
    assert client.delete("/api/forecast-receipts/" + first["receipt_id"]).status_code == 405
    assert response.headers.get("Access-Control-Allow-Origin") is None


def test_routes_report_missing_invalid_and_incompatible(routes):
    client, store = routes
    assert client.get("/api/forecast-receipts").json["state"] == "missing"
    assert client.get("/api/forecast-receipts/" + "0" * 64).status_code == 404
    assert client.get("/api/forecast-receipts/not-an-id").status_code == 422
    first, second = make_receipt(), make_receipt(horizon=2)
    for receipt in (first, second):
        store.save(receipt)
    comparison = client.get("/api/forecast-receipts/compare", query_string={"left": first["receipt_id"], "right": second["receipt_id"]})
    assert comparison.status_code == 409
    assert comparison.json["state"] == "incompatible"
    path = store.root / (first["receipt_id"] + ".json")
    path.write_text('{"tampered":true}')
    response = client.get("/api/forecast-receipts/" + first["receipt_id"])
    assert response.status_code == 422
    assert response.json["state"] == "invalid"


def test_route_rejects_oversized_saved_artifact(routes):
    from kronos_ops.forecast_receipt import MAX_ARTIFACT_BYTES
    client, store = routes
    path = store.root / ("a" * 64 + ".json")
    with path.open("wb") as stream:
        stream.truncate(MAX_ARTIFACT_BYTES + 1)
    assert client.get("/api/forecast-receipts/" + "a" * 64).status_code == 422


def _rebuild_metadata(receipt, metadata):
    payload = deepcopy(receipt["forecast"])
    payload["metadata"] = metadata
    return build_forecast_receipt(ForecastResult.from_dict(payload), provenance=receipt["provenance"])


@pytest.mark.parametrize("key, value", [
    ("data_sha256", "c" * 64),
    ("context_timestamps", ["2026-10-22T00:00:00"]),
])
def test_equal_declared_labels_cannot_hide_changed_computed_cohort(key, value):
    left = make_receipt()
    metadata = deepcopy(left["forecast"]["metadata"])
    metadata["series"][0][key] = value
    right = _rebuild_metadata(left, metadata)
    assert left["provenance"] == right["provenance"]
    comparison = compare_receipts(left, right)
    assert comparison["state"] == "incompatible"
    assert f"computed series 0 {key} differs" in comparison["reasons"]


def test_batch_series_reordering_is_not_a_compatible_cohort():
    source = make_receipt()
    payload = deepcopy(source["forecast"])
    for key in ("raw_paths", "repaired_paths", "timestamps"):
        payload[key] *= 2
    payload["metadata"].pop("forecast_timestamp_timezones", None)
    payload["metadata"]["series"] *= 2
    payload["metadata"]["series"][1] = {**payload["metadata"]["series"][1], "data_sha256": "c" * 64}
    result = ForecastResult(
        raw_paths=np.asarray(payload["raw_paths"]), repaired_paths=np.asarray(payload["repaired_paths"]),
        timestamps=payload["timestamps"], metadata=payload["metadata"],
    )
    left = build_forecast_receipt(result, provenance=source["provenance"])
    metadata = deepcopy(left["forecast"]["metadata"])
    metadata["series"].reverse()
    right = _rebuild_metadata(left, metadata)
    assert compare_receipts(left, right)["state"] == "incompatible"


def test_unknown_checkpoints_are_partial_not_complete():
    receipt = make_receipt()
    metadata = deepcopy(receipt["forecast"]["metadata"])
    metadata["checkpoints"] = {"model": "unknown", "tokenizer": "unknown"}
    view = receipt_view(_rebuild_metadata(receipt, metadata))
    assert view["states"] == ["replay", "partial"]
    assert any("model checkpoint identity unknown" == issue for issue in view["quality_issues"])


@pytest.mark.parametrize("key, value", [
    ("checkpoints", {"model": "unstructured-identity", "tokenizer": "unknown"}),
    ("checkpoints", {"model": {"sha256": "not-a-sha256"}, "tokenizer": "unknown"}),
    ("series", [{"data_sha256": 42}]),
])
def test_malformed_computed_identities_are_invalid(key, value):
    receipt = make_receipt()
    metadata = deepcopy(receipt["forecast"]["metadata"])
    metadata[key] = value
    with pytest.raises(ValueError, match="malformed"):
        _rebuild_metadata(receipt, metadata)


@pytest.mark.parametrize("key, value", [("data_sha256", "invalid"), ("origin", "yesterday"), ("calendar", 42)])
def test_malformed_declared_identities_are_invalid(key, value):
    receipt = make_receipt()
    with pytest.raises(ValueError, match="malformed"):
        build_forecast_receipt(ForecastResult.from_dict(receipt["forecast"]),
                               provenance={**receipt["provenance"], key: value})


def test_live_and_replay_views_share_authoritative_content():
    receipt = make_receipt()
    live = receipt_view(receipt, lifecycle="live", persisted=False)
    replay = receipt_view(receipt)
    for key in ("forecast_sha256", "receipt_id", "created_at", "quality_issues", "metadata", "forecast", "summary"):
        assert live[key] == replay[key]
    assert live["states"] == ["live"]
    assert replay["states"] == ["replay"]
    assert live["persisted"] is False


def test_receipt_mutations_hold_cross_process_directory_lock(tmp_path, monkeypatch):
    import fcntl
    import os

    module = importlib.import_module("kronos_ops.forecast_receipt")
    create = module.atomic_create_text

    def checked_create(path, text):
        probe = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                pytest.fail("Receipt-directory mutation escaped the cross-process lock")
        finally:
            os.close(probe)
        return create(path, text)

    monkeypatch.setattr(module, "atomic_create_text", checked_create)
    store = ForecastReceiptStore(tmp_path, max_files=1)
    receipt = make_receipt()
    identifier = store.save(receipt)
    assert store.load(identifier) == receipt
    with pytest.raises(OSError, match="full"):
        store.save(make_receipt(shift=2))


def _process_save_at_capacity(root, receipt, barrier, output):
    barrier.wait(timeout=30)
    try:
        ForecastReceiptStore(root, max_files=1).save(receipt)
        output.put("saved")
    except OSError as exc:
        output.put("full" if "full" in str(exc) else str(exc))


def test_cross_process_writes_respect_cap(tmp_path):
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    output = context.Queue()
    processes = [
        context.Process(target=_process_save_at_capacity, args=(tmp_path, receipt, barrier, output))
        for receipt in (make_receipt(), make_receipt(shift=2))
    ]
    try:
        for process in processes:
            process.start()
        outcomes = [output.get(timeout=60) for _ in processes]
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        assert sorted(outcomes) == ["full", "saved"]
        assert len(list(tmp_path.glob("*.json"))) == 1
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
        output.close()
        output.join_thread()


def test_explicit_cors_allows_only_configured_origin(routes):
    pytest.importorskip("flask_cors")
    from flask import Flask
    from webui.cors_config import configure_cors
    module = importlib.import_module("webui.app")
    cors_app = Flask("receipt-cors-boundary")
    configure_cors(cors_app, ["https://trusted.example"])
    cors_app.add_url_rule("/api/forecast-receipts", view_func=module.list_forecast_receipts)
    with cors_app.test_client() as client:
        allowed = client.get("/api/forecast-receipts", headers={"Origin": "https://trusted.example"})
        rejected = client.get("/api/forecast-receipts", headers={"Origin": "https://untrusted.example"})
    assert allowed.status_code == rejected.status_code == 200
    assert allowed.headers["Access-Control-Allow-Origin"] == "https://trusted.example"
    assert "Access-Control-Allow-Origin" not in rejected.headers
