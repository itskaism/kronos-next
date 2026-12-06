"""Immutable research results and explicit checkpoint recovery; never execution authority.

A cohort fixes all origin/target identities before evaluation. Each checkpoint is
an immutable complete snapshot, selected by its hash (never a mutable 'latest').
Recovery requires the caller's expected completed-origin list. No inference is
rerun, dropped or substituted by these functions.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd

from .config_hash import hash_mapping
from .data_contract import parse_research_timestamps, require_same_clock
from .local_io import atomic_create_text, parse_json_strict, read_regular_text_nofollow, release_created_files, serialize_json_strict


def _digest(value: str, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{label} must be a SHA-256 digest")
    return value


def _seal(payload: dict, field: str) -> dict:
    serialize_json_strict(payload)
    return {**payload, field: hash_mapping(payload)}


def _verify(payload: dict, field: str) -> None:
    serialize_json_strict(payload)
    if not isinstance(payload, dict) or payload.get(field) != hash_mapping({k: v for k, v in payload.items() if k != field}):
        raise ValueError(f"{field} mismatch")


def build_evaluation_cohort(*, origins: list[dict], data_hash: str, split_hash: str, model_hash: str, config_hash: str) -> dict:
    """Origins contain origin_timestamp, target_timestamps, and input_hash."""
    identities = {name: _digest(value, name) for name, value in {
        "data_hash": data_hash, "split_hash": split_hash, "model_hash": model_hash, "config_hash": config_hash,
    }.items()}
    entries = []
    for origin in origins:
        stamp = parse_research_timestamps([origin["origin_timestamp"]])[0]
        targets = parse_research_timestamps(origin["target_timestamps"])
        require_same_clock([stamp], targets)
        if pd.isna(stamp) or targets.empty or targets.hasnans or not targets.is_unique or not targets.is_monotonic_increasing or (targets <= stamp).any():
            raise ValueError("cohort origins require ordered future target timestamps")
        entries.append(_seal({"origin_timestamp": stamp.isoformat(), "target_timestamps": [ts.isoformat() for ts in targets], "input_hash": _digest(origin["input_hash"], "input_hash")}, "origin_id"))
    stamps = [entry["origin_timestamp"] for entry in entries]
    clock = parse_research_timestamps(stamps)
    if not entries or stamps != sorted(set(stamps)):
        raise ValueError("cohort origins must be nonempty, unique and ordered")
    return _seal({"schema_version": 1, **identities, "origins": entries, "timestamp_timezone": str(clock.tz) if clock.tz is not None else "floating_unknown", "will_execute": False}, "cohort_hash")


def _validate_cohort(cohort: dict) -> None:
    _verify(cohort, "cohort_hash")
    rebuilt = build_evaluation_cohort(origins=cohort["origins"], **{key: cohort[key] for key in ("data_hash", "split_hash", "model_hash", "config_hash")})
    if rebuilt != cohort:
        raise ValueError("cohort schema or origin identity mismatch")


def _validate_result(cohort: dict, result: dict) -> None:
    _verify(result, "result_hash")
    entries = {entry["origin_id"]: entry for entry in cohort["origins"]}
    origin = entries.get(result.get("origin_id"))
    if origin is None or result.get("cohort_hash") != cohort["cohort_hash"] or result.get("origin") != origin:
        raise ValueError("result origin/cohort identity mismatch")
    compute = result.get("compute", {})
    if not isinstance(compute.get("device"), str) or not compute["device"].strip() or not isinstance(compute.get("backend"), str) or not compute["backend"].strip():
        raise ValueError("compute receipt requires explicit device and backend")
    seconds = compute.get("wall_seconds")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("compute receipt requires finite nonnegative wall_seconds")
    count = compute.get("sample_count")
    if type(count) is not int or count <= 0:
        raise ValueError("compute receipt requires positive sample_count")
    if not isinstance(result.get("evidence_hashes"), list) or not result["evidence_hashes"]:
        raise ValueError("result requires evidence hashes")
    for digest in result["evidence_hashes"]:
        _digest(digest, "evidence_hash")
    if not isinstance(result.get("payload"), dict) or not result["payload"]:
        raise ValueError("result requires nonempty evidence payload")


def build_origin_result(cohort: dict, *, origin_id: str, payload: dict, compute: dict, evidence_hashes: list[str]) -> dict:
    """Bind caller-observed result/evidence/compute to one preregistered origin."""
    _validate_cohort(cohort)
    origin = next((item for item in cohort["origins"] if item["origin_id"] == origin_id), None)
    if origin is None:
        raise ValueError("origin not in preregistered cohort")
    result = _seal({"schema_version": 1, "cohort_hash": cohort["cohort_hash"], "origin_id": origin_id, "origin": origin, "payload": payload, "compute": compute, "evidence_hashes": evidence_hashes}, "result_hash")
    _validate_result(cohort, result)
    return result

def evaluate_cohort_origin(
    cohort: dict, *, origin_id: str, predicted: pd.DataFrame,
    actual: pd.DataFrame, samples, compute: dict, representation: str,
) -> dict:
    """Evaluate actual paired frames and retain the scored finite ensemble."""
    import numpy as np

    from .evaluation import paired_keys, compute_forecast_metrics, compute_ensemble_metrics

    _validate_cohort(cohort)
    origin = next((item for item in cohort["origins"] if item["origin_id"] == origin_id), None)
    if origin is None:
        raise ValueError("origin not in preregistered cohort")
    expected = [(origin["origin_timestamp"], target) for target in origin["target_timestamps"]]
    if paired_keys(predicted) != expected or paired_keys(actual) != expected:
        raise ValueError("evaluation pairs differ from immutable cohort origin/targets")
    if representation not in {"raw", "repaired"}:
        raise ValueError("representation must be explicitly raw or repaired")
    point = compute_forecast_metrics(predicted, actual)
    ensemble = compute_ensemble_metrics(samples, predicted, actual)
    if compute.get("sample_count") != ensemble["members"]:
        raise ValueError("compute sample_count differs from scored ensemble")
    payload = {
        "representation": representation, "point_metrics": point,
        "ensemble_metrics": ensemble, "predicted_close": predicted["close"].astype(float).tolist(),
        "actual_close": actual["close"].astype(float).tolist(),
        "samples": np.asarray(samples, dtype=float).tolist(),
    }
    return build_origin_result(cohort, origin_id=origin_id, payload=payload, compute=compute, evidence_hashes=[hash_mapping(payload)])



def _store(path: Path, payload: dict) -> None:
    text = serialize_json_strict(payload, indent=2, sort_keys=True) + "\n"
    existing = read_regular_text_nofollow(path)
    if existing is not None:
        if existing != text:
            raise ValueError("immutable artifact differs; refusing replacement")
        return
    try:
        token = atomic_create_text(path, text)
    except FileExistsError:
        if read_regular_text_nofollow(path) != text:
            raise ValueError("immutable artifact raced with different content")
    else:
        release_created_files((token,))


def recover_evaluation_checkpoint(directory: str | Path, cohort: dict, *, checkpoint_hash: str, completed_origin_ids: list[str]) -> dict:
    """Recover exactly the explicitly selected checkpoint; missing is an error."""
    _validate_cohort(cohort)
    root = Path(directory)
    digest = _digest(checkpoint_hash, "checkpoint_hash")
    text = read_regular_text_nofollow(root / f"{digest}.json")
    if text is None:
        raise ValueError("completed-origin checkpoint is missing")
    checkpoint = parse_json_strict(text)
    _verify(checkpoint, "checkpoint_hash")
    if checkpoint["checkpoint_hash"] != digest or checkpoint.get("cohort") != cohort:
        raise ValueError("checkpoint cohort/hash mismatch")
    results = checkpoint.get("results", [])
    ids = [result["origin_id"] for result in results]
    if ids != completed_origin_ids:
        raise ValueError("completed origin set/order changed; no dropping or replacement allowed")
    order = [origin["origin_id"] for origin in cohort["origins"]]
    if len(set(ids)) != len(ids) or ids != [item for item in order if item in ids]:
        raise ValueError("completed origin order differs from cohort")
    for result in results:
        _validate_result(cohort, result)
        result_text = read_regular_text_nofollow(root / f"result-{cohort['cohort_hash']}-{result['origin_id']}.json")
        if result_text is None or parse_json_strict(result_text) != result:
            raise ValueError("completed origin result is missing or changed")
    return checkpoint


def save_evaluation_checkpoint(directory: str | Path, cohort: dict, *, results: list[dict], previous_checkpoint: dict | None = None) -> dict:
    """Append completed results; old checkpoints remain immutable and replayable.

    To resume, pass the exact previous checkpoint returned by recovery. This
    validates its persisted copy and forbids removing/replacing prior results.
    """
    _validate_cohort(cohort)
    root = Path(directory)
    ids = [result["origin_id"] for result in results]
    order = [origin["origin_id"] for origin in cohort["origins"]]
    if len(set(ids)) != len(ids) or ids != [item for item in order if item in ids]:
        raise ValueError("results must be unique and in cohort order")
    for result in results:
        _validate_result(cohort, result)
    previous_hash = None
    if previous_checkpoint is not None:
        prior = recover_evaluation_checkpoint(root, cohort, checkpoint_hash=previous_checkpoint["checkpoint_hash"], completed_origin_ids=[result["origin_id"] for result in previous_checkpoint["results"]])
        if prior != previous_checkpoint:
            raise ValueError("previous checkpoint changed")
        by_id = {result["origin_id"]: result for result in results}
        if any(by_id.get(result["origin_id"]) != result for result in prior["results"]):
            raise ValueError("cannot drop or replace completed origin results")
        previous_hash = prior["checkpoint_hash"]
    checkpoint = _seal({"schema_version": 1, "cohort": cohort, "results": results, "previous_checkpoint_hash": previous_hash, "complete": ids == order, "will_execute": False}, "checkpoint_hash")
    for result in results:
        _store(root / f"result-{cohort['cohort_hash']}-{result['origin_id']}.json", result)
    _store(root / f"{checkpoint['checkpoint_hash']}.json", checkpoint)
    return checkpoint
