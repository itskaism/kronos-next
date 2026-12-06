"""Read-only HTTP boundaries and genuine JavaScript filtering/pairing semantics."""
import importlib
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from kronos_ops.research_reports import write_research_report

web_app = importlib.import_module("webui.app")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def report_data():
    return {
        "schema_version": 1, "report_type": "xauusd_research", "study_id": "synthetic-web-fixture",
        "created_at": "2026-10-24T00:00:00Z", "study_hash": "a" * 64,
        "status": "incomplete", "data_manifest": {"source_path": "/private/source.csv", "rights": "Synthetic test only"},
        "trials": [], "selection": {"method": "validation", "validation_only": True,
            "selected_trial_ids": [], "reasons": ["No eligible trials"], "selection_hash": "b" * 64},
        "holdout": {"status": "unavailable", "results": [], "reasons": ["No winner"]},
        "limitations": ["No market performance evidence"],
    }


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setitem(web_app.app.config, "TESTING", True)
    monkeypatch.setitem(web_app.app.config, "KRONOS_RESEARCH_REPORT_DIR", str(tmp_path / "reports"))
    with web_app.app.test_client() as client:
        yield client


def test_navigation_and_research_assets_are_available(client):
    assert client.get("/").status_code == 200
    assert b'href="/research"' in client.get("/").data
    assert client.get("/research").status_code == 200
    assert client.get("/static/research.js").status_code == 200
    assert client.get("/static/research.css").status_code == 200


def test_report_routes_are_read_only(client, tmp_path):
    assert client.get("/api/research/reports").json == {"reports": []}
    for method in (client.post, client.put, client.delete, client.patch):
        assert method("/api/research/reports").status_code == 405
        assert method("/api/research/reports/" + "a" * 64).status_code == 405
    assert not (tmp_path / "reports").exists()


def test_api_loads_verified_projection_not_raw_paths(client, tmp_path, report_data):
    saved = write_research_report(report_data, tmp_path / "reports")
    listing = client.get("/api/research/reports")
    assert listing.status_code == 200
    assert listing.json["reports"][0]["report_hash"] == saved["report_hash"]
    response = client.get("/api/research/reports/" + saved["report_hash"])
    assert response.status_code == 200
    assert response.json["integrity_verified"] is True
    assert response.json["projection"] == "paths_and_credentials_redacted"
    assert response.json["report"]["data_manifest"]["source_path"] == "[redacted]"
    assert b"/private" not in response.data
    assert response.json["report"]["holdout"]["results"] == []


def test_api_missing_invalid_and_unconfigured_states(client, monkeypatch):
    assert client.get("/api/research/reports/" + "a" * 64).status_code == 404
    assert client.get("/api/research/reports/invalid").status_code == 400
    assert client.get("/api/research/reports/%2E%2E%2Fsecret").status_code == 404
    monkeypatch.setitem(web_app.app.config, "KRONOS_RESEARCH_REPORT_DIR", None)
    response = client.get("/api/research/reports")
    assert response.status_code == 503
    assert response.json["code"] == "not_configured"


def test_tampering_is_not_reported_as_clean_empty_store(client, tmp_path, report_data):
    saved = write_research_report(report_data, tmp_path / "reports")
    path = tmp_path / "reports" / (saved["report_hash"] + ".json")
    saved["study_id"] = "tampered"
    path.write_text(json.dumps(saved))
    listing = client.get("/api/research/reports")
    assert listing.status_code == 503
    assert "reports" not in listing.json
    assert str(tmp_path) not in listing.get_data(as_text=True)
    response = client.get("/api/research/reports/" + saved["report_hash"])
    assert response.status_code == 400
    assert "report" not in response.json


def test_symlink_report_is_never_served(client, tmp_path, report_data):
    saved = write_research_report(report_data, tmp_path / "reports")
    path = tmp_path / "reports" / (saved["report_hash"] + ".json")
    original = tmp_path / "outside.json"
    path.rename(original)
    path.symlink_to(original)
    assert client.get("/api/research/reports").status_code == 503
    response = client.get("/api/research/reports/" + saved["report_hash"])
    assert response.status_code == 503
    assert str(tmp_path) not in response.get_data(as_text=True)


def test_javascript_filters_and_comparisons_use_real_cohort_identity():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for executing the browser's pure comparison functions")
    script = r"""
const assert = require('node:assert/strict');
const {filterTrials, comparisonEvidence, trialDisposition} = require(process.argv[1]);
const trial = {id:'a',timeframe:'M5',horizon:3,strategy:'trend',mode:'pretrained',seed:1,status:'complete',
    folds:[{fold:0,cohort_hash:'a'.repeat(64),forecast_metrics:{}}]};
const second = {...trial,id:'b',seed:2,mode:'lora'};
const third = {...trial,id:'c',timeframe:'H1',horizon:1,strategy:'breakout'};
assert.deepEqual(filterTrials([trial,second,third],{timeframe:'M5',mode:'lora'}),[second]);
assert.deepEqual(filterTrials([trial,second,third],{horizon:'1',strategy:'breakout'}),[third]);
assert.equal(filterTrials([trial,second],{strategy:'mean_reversion'}).length,0);
assert.equal(comparisonEvidence([trial,second]).paired,true);
assert.equal(comparisonEvidence([trial]).paired,false);
assert.equal(comparisonEvidence([trial,third]).paired,false);
assert.equal(comparisonEvidence([trial,{...second,status:'failed'}]).paired,false);
assert.equal(comparisonEvidence([trial,{...second,folds:[{fold:0,cohort_hash:'b'.repeat(64)}]}]).paired,false);
assert.equal(comparisonEvidence([trial,{...second,folds:[{fold:0}]}]).paired,false);
assert.equal(comparisonEvidence([trial,{...second,folds:[]}]).paired,false);
assert.equal(comparisonEvidence([trial,{...second,folds:[{fold:0,forecast_metrics:{pair_hash:'a'.repeat(64)}}]}]).paired,true);
const selection = {selected_trial_ids:[], families:[{trial_ids:['a','b'],eligible:false,rejection_reasons:['insufficient_trades:a:0','insufficient_trades:b:0']}]};
assert.deepEqual(trialDisposition(selection,trial),{state:'rejected',codes:['insufficient_trades']});
selection.families[0].eligible = true;
assert.equal(trialDisposition(selection,trial).state,'eligible');
selection.selected_trial_ids=['a','b'];
assert.equal(trialDisposition(selection,trial).state,'selected');
assert.equal(trialDisposition(selection,{...trial,status:'failed'}).state,'failed');
assert.equal(trialDisposition(selection,third).state,'unverified');
"""
    result = subprocess.run([node, "-e", script, str(ROOT / "webui/static/research.js")],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
