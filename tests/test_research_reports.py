"""Synthetic report evidence: no models, market data or network required."""
from copy import deepcopy
import json
import os

import pytest

from kronos_ops.config_hash import canonical_json_dumps, hash_mapping
from kronos_ops.research_reports import (
    list_research_reports, load_research_report, research_report_view,
    validate_research_report, write_research_report,
)


def report_payload():
    trial = {
        "id": "synthetic-trend-seed-7", "timeframe": "M5", "horizon": 3,
        "mode": "pretrained", "seed": 7, "strategy": "trend", "parameters": {},
        "status": "complete", "folds": [{
            "fold": 0, "cohort_hash": "c" * 64, "forecast_metrics": {"mae": 0.2},
            "trading_metrics": {"trade_count": 0, "total_return": 0.0},
            "regime_metrics": {}, "session_metrics": {},
            "decision_counts": {"insufficient_edge": 10}, "calibration": {},
        }], "aggregate": {}, "gpu": {"peak_allocated_bytes": None}, "errors": [],
    }
    return {
        "schema_version": 1, "report_type": "xauusd_research", "study_id": "synthetic-unit-fixture",
        "created_at": "2026-10-24T01:00:00Z", "study_hash": "a" * 64,
        "status": "complete", "data_manifest": {"rights": "synthetic fixture only"},
        "trials": [trial],
        "selection": {"method": "validation_only", "validation_only": True,
                      "selected_trial_ids": [], "reasons": ["minimum trades not met"], "selection_hash": "b" * 64},
        "holdout": {"status": "unavailable", "results": [], "reasons": ["no eligible winner"]},
        "limitations": ["Synthetic fixture, not market performance. GPU memory not measured."],
    }


def test_canonical_immutable_roundtrip_and_metadata(tmp_path):
    payload = report_payload()
    report = write_research_report(payload, tmp_path / "reports")
    path = tmp_path / "reports" / (report["report_hash"] + ".json")
    assert "report_hash" not in payload
    assert path.read_text() == canonical_json_dumps(report)
    before = path.stat()
    assert write_research_report(payload, tmp_path / "reports") == report
    assert path.stat().st_ino == before.st_ino
    assert path.stat().st_mtime_ns == before.st_mtime_ns
    assert load_research_report(tmp_path / "reports", report["report_hash"]) == report
    metadata = list_research_reports(tmp_path / "reports")
    assert metadata[0]["trial_count"] == 1
    assert metadata[0]["timeframes"] == ["M5"]
    assert "data_manifest" not in metadata[0]


def test_report_tampering_fails_load_and_listing(tmp_path):
    report = write_research_report(report_payload(), tmp_path)
    report["trials"][0]["folds"][0]["trading_metrics"]["total_return"] = 100
    (tmp_path / (report["report_hash"] + ".json")).write_text(json.dumps(report))
    with pytest.raises(ValueError, match="hash mismatch"):
        load_research_report(tmp_path, report["report_hash"])
    with pytest.raises(ValueError):
        list_research_reports(tmp_path)
    with pytest.raises(ValueError):
        write_research_report(report_payload(), tmp_path)


@pytest.mark.parametrize("report_id", ["../report", "/etc/passwd", "A" * 64, "a" * 63, "a" * 64 + ".json", None, 17])
def test_unsafe_ids_rejected(tmp_path, report_id):
    with pytest.raises(ValueError):
        load_research_report(tmp_path, report_id)


def test_symlink_ancestor_file_and_hardlink_rejected(tmp_path):
    directory = tmp_path / "reports"
    report = write_research_report(report_payload(), directory)
    path = directory / (report["report_hash"] + ".json")
    alias = tmp_path / "alias"
    alias.symlink_to(directory, target_is_directory=True)
    with pytest.raises(OSError):
        load_research_report(alias, report["report_hash"])
    with pytest.raises(OSError):
        list_research_reports(alias)
    with pytest.raises(OSError):
        write_research_report(report_payload(), alias)
    target = tmp_path / "original.json"
    path.rename(target)
    path.symlink_to(target)
    with pytest.raises(OSError):
        load_research_report(directory, report["report_hash"])
    path.unlink()
    os.link(target, path)
    with pytest.raises(OSError):
        load_research_report(directory, report["report_hash"])


def test_filename_hash_mismatch_rejected(tmp_path):
    report = write_research_report(report_payload(), tmp_path)
    (tmp_path / (report["report_hash"] + ".json")).rename(tmp_path / ("f" * 64 + ".json"))
    with pytest.raises(ValueError, match="filename"):
        load_research_report(tmp_path, "f" * 64)


@pytest.mark.parametrize("mutation", [
    lambda p: p.update(schema_version=True),
    lambda p: p.update(created_at="2026-10-24T01:00:00"),
    lambda p: p.update(created_at="2026-10-24T01:00:00+01:00"),
    lambda p: p.update(study_hash="bad"),
    lambda p: p.update(limitations="not a list"),
    lambda p: p["selection"].update(validation_only=False),
    lambda p: p["selection"].update(selected_trial_ids=["missing"]),
    lambda p: p["holdout"].update(status="sealed", results=[{"total_return": 1}]),
    lambda p: p["trials"][0].update(horizon=True),
    lambda p: p["trials"][0].update(seed=-1),
    lambda p: p["trials"][0].update(timeframe="M1"),
    lambda p: p["trials"][0].update(mode="remote"),
    lambda p: p["trials"][0].update(status="failed"),
    lambda p: p["trials"][0].update(folds=[]),
    lambda p: p["trials"].append(deepcopy(p["trials"][0])),
    lambda p: p["trials"][0]["folds"].append(deepcopy(p["trials"][0]["folds"][0])),
    lambda p: p["trials"][0]["folds"][0]["decision_counts"].update(reason=-1),
    lambda p: p["trials"][0]["aggregate"].update(score=float("nan")),
    lambda p: p["trials"][0]["aggregate"].update(score=float("inf")),
    lambda p: p["trials"][0]["aggregate"].update(score=(1, 2)),
])
def test_invalid_payloads_never_publish(tmp_path, mutation):
    payload = report_payload()
    mutation(payload)
    with pytest.raises(ValueError):
        write_research_report(payload, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("text", ['{"schema_version":1,"schema_version":1}', '{"score":NaN}', '{"score":1e999}', 'not JSON'])
def test_strict_json_loader_rejects_invalid_files(tmp_path, text):
    (tmp_path / ("a" * 64 + ".json")).write_text(text)
    with pytest.raises(ValueError):
        load_research_report(tmp_path, "a" * 64)


def test_missing_directory_is_empty_but_not_created(tmp_path):
    assert list_research_reports(tmp_path / "absent") == []
    assert not (tmp_path / "absent").exists()
    with pytest.raises(FileNotFoundError):
        load_research_report(tmp_path / "absent", "a" * 64)


def test_hash_verifies_additional_evidence_and_redaction_is_projection(tmp_path):
    payload = report_payload()
    payload["data_manifest"].update(source_path="/private/prices.csv", api_key="sensitive", note="loaded /private/prices.csv")
    report = write_research_report(payload, tmp_path)
    view = research_report_view(report)
    assert view["data_manifest"]["source_path"] == "[redacted]"
    assert view["data_manifest"]["api_key"] == "[redacted]"
    assert "/private" not in json.dumps(view)
    assert report["data_manifest"]["api_key"] == "sensitive"
    assert view["report_hash"] == report["report_hash"]
    assert hash_mapping({k: v for k, v in view.items() if k != "report_hash"}) != view["report_hash"]
    validate_research_report(report)


def test_metadata_sort_uses_instants_not_iso_lexicographic_order(tmp_path):
    first = report_payload()
    later = report_payload()
    later["created_at"] = "2026-10-24T01:00:00.100000+00:00"
    first_report = write_research_report(first, tmp_path)
    later_report = write_research_report(later, tmp_path)
    assert [entry["report_hash"] for entry in list_research_reports(tmp_path)] == [
        later_report["report_hash"], first_report["report_hash"],
    ]


def test_directory_disguised_as_report_is_rejected(tmp_path):
    (tmp_path / ("a" * 64 + ".json")).mkdir()
    with pytest.raises(OSError):
        load_research_report(tmp_path, "a" * 64)
    with pytest.raises(OSError):
        list_research_reports(tmp_path)


def test_evaluated_holdout_needs_results_and_failures_mark_incomplete(tmp_path):
    payload = report_payload()
    payload["holdout"]["status"] = "evaluated"
    with pytest.raises(ValueError, match="result evidence"):
        write_research_report(payload, tmp_path)
    payload = report_payload()
    payload["trials"][0].update(status="failed", errors=["synthetic missing checkpoint"])
    with pytest.raises(ValueError, match="incomplete"):
        write_research_report(payload, tmp_path)
    payload["status"] = "incomplete"
    assert write_research_report(payload, tmp_path)["status"] == "incomplete"


def test_projection_redacts_path_keys_without_collisions_or_evidence_loss():
    payload = {"/synthetic/one.csv": {"value": 1}, "/synthetic/two.csv": {"value": 2},
               "[redacted key 0]": {"value": 3}, "source_path": "/synthetic/three.csv"}
    viewed = research_report_view(payload)
    assert "/synthetic/" not in json.dumps(viewed)
    assert len(viewed) == 4
    assert sorted(item["value"] for item in viewed.values() if isinstance(item, dict)) == [1, 2, 3]
    assert viewed["source_path"] == "[redacted]"
