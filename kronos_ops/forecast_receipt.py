"""Content-addressed forecast evidence, never execution or trading authority.

The store refuses new receipts at capacity; it never mutates or evicts evidence.
Hashes establish local integrity, not authenticity or statistical calibration.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import fcntl
import os
from pathlib import Path
import re
import threading

import numpy as np

from .local_io import (
    atomic_create_text, parse_json_strict, read_regular_bytes_nofollow,
    release_created_files, serialize_json_strict, snapshot_directory_nofollow,
    _open_or_create_directory_chain,
)

MAX_ARTIFACT_BYTES = 16 * 1024 * 1024
MAX_RECEIPTS = 100
MAX_PATH_VALUES = 500_000
MAX_LIST_BYTES = 64 * 1024 * 1024
_ID = re.compile(r"[0-9a-f]{64}\Z")
_STORE_LOCK = threading.RLock()


def _json(value):
    try:
        return serialize_json_strict(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except RecursionError as exc:
        raise ValueError("receipt nesting exceeds supported depth") from exc


def content_hash(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _parse_receipt(raw):
    try:
        return parse_json_strict(raw.decode("utf-8"), label="forecast receipt")
    except RecursionError as exc:
        raise ValueError("receipt nesting exceeds supported depth") from exc


def _forecast(payload):
    from model.forecast import ForecastResult
    # Bound the encoded payload before numpy conversion, even for untrusted reads.
    if len(_json(payload).encode("utf-8")) > MAX_ARTIFACT_BYTES:
        raise ValueError("forecast exceeds artifact byte limit")
    if not isinstance(payload, dict):
        raise ValueError("forecast must be an object")
    for kind in ("raw_paths", "repaired_paths"):
        batches = payload.get(kind)
        count = 0
        if not isinstance(batches, list):
            raise ValueError("forecast paths must be nested arrays")
        for batch in batches:
            if not isinstance(batch, list):
                raise ValueError("forecast batch must be an array")
            for path in batch:
                if not isinstance(path, list):
                    raise ValueError("forecast sample must be an array")
                count += len(path) * 6
                if count > MAX_PATH_VALUES:
                    raise ValueError("forecast exceeds path value limit")
    result = ForecastResult.from_dict(payload)
    if result.raw_paths.size > MAX_PATH_VALUES:
        raise ValueError("forecast exceeds path value limit")
    return result


def summarize_forecast(result):
    """All six fields, every batch and target; quantiles are not calibrated."""
    if result.raw_paths.size > MAX_PATH_VALUES:
        raise ValueError("forecast exceeds path value limit")
    summary = {"shape": list(result.raw_paths.shape), "quantile_calibration": "uncalibrated"}
    analytics = {}
    for kind in ("raw", "repaired"):
        paths = getattr(result, kind + "_paths")
        closes = paths[..., 3]
        if closes.shape[-1] < 2 or np.any(closes <= 0):
            analytics[kind] = {"volatility": None, "reason": "requires at least two positive closes in every path"}
        else:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                values = result.volatility(kind=kind)
            analytics[kind] = {"volatility": values.tolist() if np.isfinite(values).all() else None,
                               "reason": None if np.isfinite(values).all() else "non-finite return volatility"}
        summary[kind] = {
            "mean": paths.mean(axis=1).tolist(),
            "quantiles": {str(q): np.quantile(paths, q, axis=1).tolist() for q in (0.1, 0.5, 0.9)},
        }
    summary["analytics"] = analytics
    summary["changed_values"] = int(np.count_nonzero(result.raw_paths != result.repaired_paths))
    # Strict serialization catches overflow in derived summaries as well.
    _json(summary)
    return summary


def summarize_actual(result, actual_data):
    """Retain continuity analysis only for exactly paired realized targets."""
    if not actual_data:
        return {"state": "missing", "reason": "actual observations unavailable"}
    targets = [[timestamp.isoformat() for timestamp in index] for index in result.timestamps]
    if len(targets) != 1 or targets[0] != [row.get("timestamp") for row in actual_data]:
        return {"state": "incompatible", "reason": "actual and forecast target cohorts differ"}
    fields = ("open", "high", "low", "close")
    first = result.mean_frame(kind="repaired").iloc[0]
    predicted = {field: float(first[field]) for field in fields}
    actual = {field: actual_data[0][field] for field in fields}
    gaps = {}
    percentages = {}
    for field in fields:
        gap = abs(predicted[field] - actual[field])
        gaps[field + "_gap"] = gap if np.isfinite(gap) else None
        percentage = gap / abs(actual[field]) * 100 if actual[field] != 0 else None
        percentages[field + "_gap_pct"] = percentage if percentage is not None and np.isfinite(percentage) else None
    return {"state": "compatible", "representation": "repaired mean", "continuity": {
        "first_prediction": predicted, "first_actual": actual,
        "gaps": gaps, "gap_percentages": percentages,
    }}


def build_forecast_receipt(result, *, provenance, actual_data=None, created_at=None):
    """Bind caller provenance separately from computed model metadata."""
    if result.raw_paths.size > MAX_PATH_VALUES:
        raise ValueError("forecast exceeds path value limit")
    payload = result.to_dict()
    validated = _forecast(payload)
    body = {
        "schema_version": 1,
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
        "forecast": payload,
        "forecast_sha256": content_hash(payload),
        "provenance": provenance,
        "actual_data": [] if actual_data is None else actual_data,
        "summary": summarize_forecast(validated),
        "analysis": summarize_actual(validated, [] if actual_data is None else actual_data),
    }
    receipt = {**body, "receipt_id": content_hash(body)}
    validate_receipt(receipt)
    return receipt


def _unknown(value):
    return value is None or (isinstance(value, str) and value.strip().lower() in {"", "unknown"})


def _identity_issues(result, provenance):
    """Unknown identities are partial evidence; malformed identities are invalid."""
    issues = []

    def digest(value, label):
        if _unknown(value):
            issues.append(f"{label} identity unknown")
        elif not isinstance(value, str) or not _ID.fullmatch(value):
            raise ValueError(f"malformed {label} SHA-256 identity")

    def timestamp(value, label):
        if _unknown(value):
            issues.append(f"{label} identity unknown")
        elif not isinstance(value, str):
            raise ValueError(f"malformed {label} timestamp")
        else:
            try:
                datetime.fromisoformat(value)
            except ValueError as exc:
                raise ValueError(f"malformed {label} timestamp") from exc

    digest(provenance.get("data_sha256"), "declared data")
    timestamp(provenance.get("origin"), "declared origin")
    for key in ("calendar", "instrument"):
        value = provenance.get(key)
        if _unknown(value):
            issues.append(f"{key} identity unknown")
        elif not isinstance(value, str):
            raise ValueError(f"malformed {key} identity")
    checkpoints = result.metadata.get("checkpoints")
    if _unknown(checkpoints):
        checkpoints = {}
    if not isinstance(checkpoints, dict):
        raise ValueError("malformed checkpoints identity object")
    for key in ("model", "tokenizer"):
        identity = checkpoints.get(key)
        if _unknown(identity) or identity == {}:
            issues.append(f"{key} checkpoint identity unknown")
        elif not isinstance(identity, dict):
            raise ValueError(f"malformed {key} checkpoint identity")
        else:
            digest(identity.get("sha256"), f"{key} checkpoint")
            for name, value in identity.items():
                if name.endswith("_sha256"):
                    digest(value, f"{key} checkpoint {name}")
    series = result.metadata.get("series")
    if _unknown(series):
        issues.append("computed series cohort identity unknown")
        return issues
    if not isinstance(series, list) or len(series) != result.raw_paths.shape[0]:
        raise ValueError("computed series identities must match batch count and order")
    for index, item in enumerate(series):
        if not isinstance(item, dict):
            raise ValueError("computed series identity must be an object")
        digest(item.get("data_sha256"), f"computed series {index} data")
        context = item.get("context_timestamps")
        if context is None or context == []:
            issues.append(f"computed series {index} context identity unknown")
        elif not isinstance(context, list):
            raise ValueError("computed context timestamps must be an ordered array")
        else:
            for value in context:
                if _unknown(value):
                    raise ValueError("computed context timestamp cannot be unknown")
                timestamp(value, f"computed series {index} context")
        targets = item.get("forecast_timestamps")
        if targets is None:
            issues.append(f"computed series {index} target identity unknown")
        elif targets != [value.isoformat() for value in result.timestamps[index]]:
            raise ValueError("computed target identity contradicts forecast timestamps")
        if "timestamp_sha256" in item:
            digest(item["timestamp_sha256"], f"computed series {index} timestamps")
    return issues


def validate_receipt(receipt):
    if not isinstance(receipt, dict) or set(receipt) != {
        "schema_version", "created_at", "forecast", "forecast_sha256",
        "provenance", "actual_data", "summary", "analysis", "receipt_id",
    } or type(receipt["schema_version"]) is not int or receipt["schema_version"] != 1:
        raise ValueError("invalid forecast receipt schema")
    if not isinstance(receipt["receipt_id"], str) or not _ID.fullmatch(receipt["receipt_id"]):
        raise ValueError("invalid receipt id")
    if content_hash({k: v for k, v in receipt.items() if k != "receipt_id"}) != receipt["receipt_id"]:
        raise ValueError("receipt content hash mismatch")
    if content_hash(receipt["forecast"]) != receipt["forecast_sha256"]:
        raise ValueError("forecast content hash mismatch")
    timestamp = datetime.fromisoformat(receipt["created_at"])
    if timestamp.tzinfo is None:
        raise ValueError("receipt creation timestamp must include timezone")
    if not isinstance(receipt["provenance"], dict) or not isinstance(receipt["actual_data"], list):
        raise ValueError("invalid receipt provenance or actual data")
    for row in receipt["actual_data"]:
        if not isinstance(row, dict) or "timestamp" not in row:
            raise ValueError("invalid actual observation")
        for key in ("open", "high", "low", "close"):
            if type(row.get(key)) not in (float, int) or not np.isfinite(row[key]):
                raise ValueError("actual observations require finite OHLC values")
        for key in ("volume", "amount"):
            value = row.get(key)
            if value is not None and (type(value) not in (float, int) or not np.isfinite(value)):
                raise ValueError("actual volume/amount must be finite observed values or null")
    result = _forecast(receipt["forecast"])
    _identity_issues(result, receipt["provenance"])
    if summarize_forecast(result) != receipt["summary"]:
        raise ValueError("forecast summary mismatch")
    if summarize_actual(result, receipt["actual_data"]) != receipt["analysis"]:
        raise ValueError("actual comparison summary mismatch")
    _json(receipt)
    return result


def receipt_view(receipt, *, now=None, stale_after_seconds=86400, include_paths=True, lifecycle="replay", persisted=True):
    result = validate_receipt(receipt)
    now = now or datetime.now(timezone.utc)
    age = (now - datetime.fromisoformat(receipt["created_at"])).total_seconds()
    if lifecycle not in ("live", "replay"):
        raise ValueError("receipt lifecycle must be live or replay")
    provenance = receipt["provenance"]
    issues = _identity_issues(result, provenance)
    if result.raw_paths.shape[1] < 2:
        issues.append("single sample: quantiles do not measure ensemble dispersion")
    if receipt["summary"]["changed_values"]:
        issues.append("raw paths contain values changed by OHLC/nonnegative repair")
    metadata_issues = result.metadata.get("quality_issues", [])
    if isinstance(metadata_issues, list):
        issues.extend(str(issue) for issue in metadata_issues)
    if isinstance(provenance.get("quality_issues"), list):
        issues.extend(str(issue) for issue in provenance["quality_issues"])
    for key in ("volume", "amount"):
        if any(row.get(key) is None for row in receipt["actual_data"]):
            issues.append(f"actual {key} observations missing: null means unobserved, not zero")
    states = [lifecycle]
    if any("unknown" in issue or "missing" in issue for issue in issues):
        states.append("partial")
    if age > stale_after_seconds:
        states.append("stale")
        issues.append(f"receipt age exceeds {stale_after_seconds} seconds; not a current forecast")
    view = {k: v for k, v in receipt.items() if k != "forecast"}
    view.update({
        "state": states[-1], "states": states, "quality_issues": issues,
        "metadata": result.metadata, "timestamps": receipt["forecast"]["timestamps"],
        "columns": receipt["forecast"]["columns"], "stale_after_seconds": stale_after_seconds,
        "authority": "read-only evidence; no trading or execution authority",
        "persisted": persisted, "lifecycle": lifecycle,
    })
    if include_paths:
        view["forecast"] = receipt["forecast"]
    return view


def compare_receipts(left, right):
    """Exact full cohort pairing; never truncate horizons, batches or targets."""
    a, b = validate_receipt(left), validate_receipt(right)
    reasons = []
    for key in ("calendar", "instrument"):
        av, bv = left["provenance"].get(key), right["provenance"].get(key)
        if _unknown(av) or _unknown(bv):
            reasons.append(f"{key} identity unknown")
        elif av != bv:
            reasons.append(f"{key} differs")
    series_a, series_b = a.metadata.get("series"), b.metadata.get("series")
    if not isinstance(series_a, list) or not isinstance(series_b, list):
        reasons.append("computed series cohort identity unknown")
    elif len(series_a) != len(series_b):
        reasons.append("computed batch cohorts differ")
    else:
        for index, (sa, sb) in enumerate(zip(series_a, series_b)):
            for key in ("data_sha256", "context_timestamps", "forecast_timestamps"):
                av, bv = sa.get(key), sb.get(key)
                if _unknown(av) or _unknown(bv) or av == [] or bv == []:
                    reasons.append(f"computed series {index} {key} identity unknown")
                elif av != bv:
                    reasons.append(f"computed series {index} {key} differs")
            # Named zones distinguish otherwise-equal ISO offsets across calendars.
            if sa.get("timezone") != sb.get("timezone"):
                reasons.append(f"computed series {index} timezone differs")
    if left["forecast"]["timestamps"] != right["forecast"]["timestamps"]:
        reasons.append("target timestamps differ")
    if a.raw_paths.shape[0] != b.raw_paths.shape[0]:
        reasons.append("batch cohorts differ")
    if reasons:
        return {"compatible": False, "state": "incompatible", "reasons": reasons}
    deltas = {}
    for kind in ("raw", "repaired"):
        delta = getattr(b, kind + "_paths").mean(axis=1) - getattr(a, kind + "_paths").mean(axis=1)
        deltas[kind] = delta.tolist()
    return {
        "compatible": True, "state": "compatible", "reasons": [],
        "left": left["receipt_id"], "right": right["receipt_id"],
        "timestamps": left["forecast"]["timestamps"], "columns": left["forecast"]["columns"],
        "mean_delta_right_minus_left": deltas, "quantile_calibration": "uncalibrated",
        "interpretation": "Forecast differences, not realized accuracy or trading performance",
    }


class ForecastReceiptStore:
    def __init__(self, root, *, max_files=MAX_RECEIPTS, max_bytes=MAX_ARTIFACT_BYTES):
        if type(max_files) is not int or not 1 <= max_files <= MAX_RECEIPTS:
            raise ValueError(f"receipt file cap must be 1..{MAX_RECEIPTS}")
        if type(max_bytes) is not int or not 1 <= max_bytes <= MAX_ARTIFACT_BYTES:
            raise ValueError(f"receipt byte cap must be 1..{MAX_ARTIFACT_BYTES}")
        self.root = Path(root)
        self.max_files, self.max_bytes = max_files, max_bytes

    def _path(self, receipt_id):
        if not isinstance(receipt_id, str) or not _ID.fullmatch(receipt_id):
            raise ValueError("invalid receipt id")
        return self.root / (receipt_id + ".json")

    def _names(self):
        snapshot = snapshot_directory_nofollow(self.root, max_entries=MAX_RECEIPTS + 2)
        return [] if snapshot is None else sorted(
            name for name in snapshot.entries if name.endswith(".json")
        )

    def load(self, receipt_id):
        raw = read_regular_bytes_nofollow(self._path(receipt_id), max_bytes=self.max_bytes)
        if raw is None:
            raise FileNotFoundError("forecast receipt not found")
        receipt = _parse_receipt(raw)
        validate_receipt(receipt)
        if receipt["receipt_id"] != receipt_id:
            raise ValueError("receipt filename/content hash mismatch")
        return receipt

    def save(self, receipt):
        validate_receipt(receipt)
        text = _json(receipt)
        if len(text.encode("utf-8")) > self.max_bytes:
            raise ValueError("receipt exceeds artifact byte limit")
        path = self._path(receipt["receipt_id"])
        with _STORE_LOCK:
            # Bootstrap only the directory; file mutations require its process lock.
            _, parent_fd, _, created_directories = _open_or_create_directory_chain(self.root)
            try:
                lock_fd = os.open(".", os.O_RDONLY | os.O_DIRECTORY, dir_fd=parent_fd)
            finally:
                os.close(parent_fd)
                release_created_files((), created_directories=created_directories)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                existing = read_regular_bytes_nofollow(path, max_bytes=self.max_bytes)
                if existing is not None:
                    self.load(receipt["receipt_id"])
                    return receipt["receipt_id"]
                if len(self._names()) >= self.max_files:
                    raise OSError("forecast receipt store is full; immutable receipts are not evicted")
                token = atomic_create_text(path, text)
                release_created_files((token,))
            finally:
                os.close(lock_fd)
        return receipt["receipt_id"]

    def detail(self, receipt_id):
        try:
            return receipt_view(self.load(receipt_id))
        except FileNotFoundError:
            return {"receipt_id": receipt_id, "state": "missing", "states": ["missing"], "quality_issues": ["forecast receipt not found"]}
        except (ValueError, TypeError, OSError, UnicodeError, KeyError) as exc:
            return {"receipt_id": receipt_id, "state": "invalid", "states": ["invalid"], "quality_issues": [str(exc)]}

    def list(self):
        items, consumed = [], 0
        for name in self._names():
            if consumed + self.max_bytes > MAX_LIST_BYTES:
                return {"items": items, "state": "partial", "truncated": True,
                        "quality_issues": ["listing inspection byte budget reached; open receipts by id"]}
            receipt_id = name[:-5]
            try:
                raw = read_regular_bytes_nofollow(self.root / name, max_bytes=self.max_bytes)
                consumed += len(raw) if raw is not None else 0
                if raw is None:
                    raise FileNotFoundError("forecast receipt not found")
                receipt = _parse_receipt(raw)
                if receipt.get("receipt_id") != receipt_id:
                    raise ValueError("receipt filename/content hash mismatch")
                item = receipt_view(receipt, include_paths=False)
                # Listing is bounded metadata; detail contains full arrays/summaries.
                item.pop("summary", None)
                item.pop("actual_data", None)
                item.pop("metadata", None)
                item.pop("timestamps", None)
            except (ValueError, TypeError, OSError, UnicodeError, KeyError, AttributeError) as exc:
                item = {"receipt_id": receipt_id, "state": "invalid", "states": ["invalid"], "quality_issues": [str(exc)]}
            items.append(item)
        return {"items": items, "state": "ready" if items else "missing", "truncated": False, "quality_issues": []}
