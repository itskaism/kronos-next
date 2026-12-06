"""Immutable, hash-addressed local research reports and safe browser projections.

Schema v1 follows the research matrix contract. Extra evidence fields are kept,
not coerced. Store operations never execute a report or accept a browser path.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import re

from .config_hash import hash_mapping
from .local_io import (
    atomic_create_text, parse_json_strict, read_regular_text_nofollow,
    release_created_files, serialize_json_strict, snapshot_directory_nofollow,
)

_HASH = re.compile(r"[0-9a-f]{64}\Z")
_TIMEFRAMES = {"M5", "M15", "H1", "H4"}
_MODES = {"pretrained", "lora", "full"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _text(value):
    return type(value) is str and bool(value.strip())


def _strings(value):
    return type(value) is list and all(type(item) is str for item in value)


def _digest(value):
    return type(value) is str and _HASH.fullmatch(value) is not None


def validate_research_report(payload, *, require_hash=True):
    """Validate JSON types, report structure and referential integrity.

    Hash verification covers all additional evidence fields too. It establishes
    integrity, not authenticity, data rights or scientific validity.
    """
    serialize_json_strict(payload)
    _require(type(payload) is dict, "report must be an object")
    required = {"schema_version", "report_type", "study_id", "created_at", "study_hash",
                "status", "data_manifest", "trials", "selection", "holdout", "limitations"}
    _require(required <= payload.keys(), "report is missing required fields")
    _require(type(payload["schema_version"]) is int and payload["schema_version"] == 1,
             "unsupported report schema")
    _require(payload["report_type"] == "xauusd_research", "unsupported report type")
    _require(_text(payload["study_id"]), "study_id must be nonempty text")
    _require(_digest(payload["study_hash"]), "study_hash must be lowercase SHA-256")
    _require(type(payload["created_at"]) is str, "created_at must be UTC ISO text")
    try:
        created = datetime.fromisoformat(payload["created_at"].replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("created_at must be UTC ISO text") from exc
    _require(created.tzinfo is not None and created.utcoffset() == timedelta(0),
             "created_at must be UTC")
    _require(payload["status"] in ("complete", "incomplete"), "invalid report status")
    _require(type(payload["data_manifest"]) is dict, "data_manifest must be an object")
    _require(_strings(payload["limitations"]), "limitations must be text entries")
    _require(type(payload["trials"]) is list, "trials must be a list")
    ids, complete = set(), set()
    for trial in payload["trials"]:
        fields = {"id", "timeframe", "horizon", "mode", "seed", "strategy", "parameters",
                  "status", "folds", "aggregate", "gpu", "errors"}
        _require(type(trial) is dict and fields <= trial.keys(), "trial fields are missing")
        _require(_text(trial["id"]) and trial["id"] not in ids, "trial IDs must be unique text")
        ids.add(trial["id"])
        _require(type(trial["timeframe"]) is str and trial["timeframe"] in _TIMEFRAMES,
                 "invalid trial timeframe")
        _require(type(trial["mode"]) is str and trial["mode"] in _MODES, "invalid trial mode")
        _require(type(trial["horizon"]) is int and trial["horizon"] > 0, "invalid trial horizon")
        _require(type(trial["seed"]) is int and trial["seed"] >= 0, "invalid trial seed")
        _require(_text(trial["strategy"]), "strategy must be nonempty text")
        _require(trial["status"] in ("complete", "failed"), "invalid trial status")
        for field in ("parameters", "aggregate", "gpu"):
            _require(type(trial[field]) is dict, f"trial {field} must be an object")
        _require(_strings(trial["errors"]), "errors must be text entries")
        _require(trial["status"] != "failed" or trial["errors"], "failed trials require an error")
        _require(type(trial["folds"]) is list, "folds must be a list")
        folds = set()
        for fold in trial["folds"]:
            fields = {"fold", "forecast_metrics", "trading_metrics", "regime_metrics",
                      "session_metrics", "decision_counts", "calibration"}
            _require(type(fold) is dict and fields <= fold.keys(), "fold fields are missing")
            _require(type(fold["fold"]) in (int, str) and fold["fold"] not in folds,
                     "fold IDs must be unique integers or strings")
            folds.add(fold["fold"])
            for field in fields - {"fold"}:
                _require(type(fold[field]) is dict, f"fold {field} must be an object")
            for count in fold["decision_counts"].values():
                _require(type(count) is int and count >= 0, "decision counts must be nonnegative integers")
        if trial["status"] == "complete":
            _require(bool(trial["folds"]), "complete trials require fold evidence")
            complete.add(trial["id"])
    selection = payload["selection"]
    fields = {"method", "validation_only", "selected_trial_ids", "reasons", "selection_hash"}
    _require(type(selection) is dict and fields <= selection.keys(), "selection fields are missing")
    _require(_text(selection["method"]) and selection["validation_only"] is True,
             "selection must use validation only")
    selected = selection["selected_trial_ids"]
    _require(_strings(selected) and len(set(selected)) == len(selected), "selected IDs must be unique text")
    _require(set(selected) <= complete, "selected IDs must reference complete trials")
    _require(_strings(selection["reasons"]) and _digest(selection["selection_hash"]),
             "invalid selection reasons or hash")
    holdout = payload["holdout"]
    _require(type(holdout) is dict and {"status", "results"} <= holdout.keys(), "holdout fields are missing")
    _require(holdout["status"] in ("sealed", "evaluated", "unavailable"), "invalid holdout status")
    _require(type(holdout["results"]) is list and all(type(row) is dict for row in holdout["results"]),
             "holdout results must be objects")
    _require(holdout["status"] == "evaluated" or not holdout["results"],
             "sealed or unavailable holdout cannot contain results")
    _require(holdout["status"] != "evaluated" or bool(holdout["results"]),
             "evaluated holdout requires result evidence")
    _require(payload["status"] != "complete" or len(complete) == len(ids),
             "failed trials require an incomplete report")
    if require_hash or "report_hash" in payload:
        _require(_digest(payload.get("report_hash")), "report_hash must be lowercase SHA-256")
        body = {key: value for key, value in payload.items() if key != "report_hash"}
        _require(hash_mapping(body) == payload["report_hash"], "report hash mismatch")
    return payload


def write_research_report(payload, directory):
    """Create a canonical immutable report; identical retries are idempotent."""
    validate_research_report(payload, require_hash=False)
    report = {key: value for key, value in payload.items() if key != "report_hash"}
    report["report_hash"] = hash_mapping(report)
    text = serialize_json_strict(report, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    path = Path(directory) / f'{report["report_hash"]}.json'
    try:
        token = atomic_create_text(path, text)
    except FileExistsError:
        existing = load_research_report(directory, report["report_hash"])
        _require(existing == report, "immutable report collision")
    else:
        release_created_files([token])
    return report


def load_research_report(directory, report_hash):
    """Read a stable regular file without following any ancestor symlinks."""
    _require(_digest(report_hash), "invalid report ID")
    text = read_regular_text_nofollow(Path(directory) / f"{report_hash}.json")
    if text is None:
        raise FileNotFoundError("research report not found")
    report = validate_research_report(parse_json_strict(text, label="research report"))
    _require(report["report_hash"] == report_hash, "report filename/hash mismatch")
    return report


def list_research_reports(directory):
    """List verified metadata, newest first; refuse any malformed hash-named file.

    Unrelated filenames are ignored. Corrupt/unsafe report files cause an explicit
    store-unavailable state rather than silently presenting an incomplete list.
    """
    snapshot = snapshot_directory_nofollow(Path(directory), max_entries=10000)
    if snapshot is None:
        return []
    reports = []
    for name in snapshot.entries:
        if not name.endswith(".json") or not _digest(name[:-5]):
            continue
        report = load_research_report(directory, name[:-5])
        reports.append({
            **{key: report[key] for key in ("report_hash", "study_id", "created_at", "study_hash", "status")},
            "trial_count": len(report["trials"]),
            "timeframes": sorted({trial["timeframe"] for trial in report["trials"]}),
            "modes": sorted({trial["mode"] for trial in report["trials"]}),
            "strategies": sorted({trial["strategy"] for trial in report["trials"]}),
            "holdout_status": report["holdout"]["status"],
        })
    return sorted(reports, key=lambda item: (
        datetime.fromisoformat(item["created_at"].replace("Z", "+00:00")), item["report_hash"]
    ), reverse=True)


_PRIVATE_KEY = re.compile(r"(?:path|directory|credential|password|secret|token|api_key|authorization|cookie)", re.I)
_PRIVATE_TEXT = re.compile(r"(?:https?://[^\s]+|(?:[A-Za-z]:[\\/]|/)[^\s,;\"']+|(?:Bearer\s+)[^\s]+)")


def research_report_view(value):
    """Remove local paths and credential-bearing fields from browser evidence.

    This is a display projection, not a new hash-verifiable stored report.
    Configured report directories must contain research evidence, never secrets.
    """
    if type(value) is dict:
        projected = {}
        reserved = set(value)
        for index, (key, item) in enumerate(value.items()):
            safe_key = _PRIVATE_TEXT.sub("[redacted]", key)
            if safe_key != key:
                safe_key = f"[redacted key {index}]"
                while safe_key in reserved or safe_key in projected:
                    safe_key += "_"
            projected[safe_key] = "[redacted]" if _PRIVATE_KEY.search(key) else research_report_view(item)
        return projected
    if type(value) is list:
        return [research_report_view(item) for item in value]
    if type(value) is str:
        return _PRIVATE_TEXT.sub("[redacted]", value)
    return value
