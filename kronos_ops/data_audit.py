"""Fail-closed data audit gate.

The audit is pure CPU logic. It refuses to mark a data
manifest as audit-passed unless every required piece of evidence is
present and verifiable. Missing or unknown evidence fails closed unless
the caller explicitly requests a metadata-only audit.

Six checks must all pass for ``run_data_audit`` to report ``ok=True``:

1. ``schema``              - required manifest keys, positive rows,
                              non-empty columns, optional CSV drift check.
2. ``target_integrity``    - declared target columns exist, are numeric
                              and finite, and are not silently all zero.
3. ``return_realism``      - close column is positive with finite returns,
                              OHLC invariant holds, and futures manifests
                              carry roll artifact URIs.
4. ``feature_assumptions`` - manifest declares feature view, timestamp
                              policy, and leakage policy.
5. ``eval_consistency``    - manifest pins split hash, metric set, and
                              baseline set.
6. ``provenance``          - sha256 is well-formed, timestamps present,
                              data source recorded, file digest matches
                              when a dataset path is supplied.

Without a dataset path, target/return statistical checks report ``skipped``
and fail by default. ``allow_metadata_only=True`` permits skipped statistics,
but still rejects invalid metadata; it does not certify dataset values.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from .config_hash import hash_mapping
from .data_contract import file_sha256


SCHEMA_VERSION = 1

_REQUIRED_SCHEMA_KEYS: tuple[str, ...] = (
    "sha256",
    "rows",
    "columns",
    "timestamp_start",
    "timestamp_end",
)
_REQUIRED_FEATURE_FIELDS: tuple[str, ...] = (
    "feature_view",
    "timestamp_policy",
    "leakage_policy",
)
_REQUIRED_EVAL_FIELDS: tuple[str, ...] = (
    "split_hash",
    "metric_set",
    "baseline_set",
)
_OHLC_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def build_check_result(
    name: str,
    ok: bool,
    evidence: dict | None = None,
    reasons: list[str] | None = None,
) -> dict:
    """Return the canonical per-check result dict."""
    return {
        "name": str(name),
        "ok": bool(ok),
        "evidence": dict(evidence) if evidence else {},
        "reasons": list(reasons) if reasons else [],
    }


def _is_filled(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) > 0
    return True


def _resolve_dataset_path(dataset_path: str | Path | None) -> Path | None:
    if dataset_path is None:
        return None
    return Path(dataset_path).expanduser().resolve()


def _read_dataset(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _coerce_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _all_finite(series: pd.Series) -> bool:
    return bool(series.apply(lambda value: isinstance(value, (int, float)) and math.isfinite(value)).all())


def check_schema(
    data_manifest: Mapping[str, Any],
    dataset_path: str | Path | None = None,
) -> dict:
    """Validate the static shape of a data manifest and optional CSV file."""
    if not isinstance(data_manifest, Mapping):
        return build_check_result(
            "schema",
            False,
            reasons=["data_manifest must be a mapping"],
        )

    reasons: list[str] = []
    evidence: dict[str, Any] = {"required_keys": list(_REQUIRED_SCHEMA_KEYS)}

    missing = [key for key in _REQUIRED_SCHEMA_KEYS if key not in data_manifest]
    if missing:
        reasons.append(f"data_manifest missing required keys: {missing}")

    rows = data_manifest.get("rows")
    if not isinstance(rows, int) or isinstance(rows, bool) or rows <= 0:
        reasons.append("rows must be a positive integer")

    columns = data_manifest.get("columns")
    if not isinstance(columns, (list, tuple)) or len(columns) == 0:
        reasons.append("columns must be a non-empty list")

    resolved = _resolve_dataset_path(dataset_path)
    if resolved is not None:
        if not resolved.exists():
            reasons.append(f"dataset_path does not exist: {resolved}")
        else:
            try:
                df = _read_dataset(resolved)
            except Exception as exc:  # pandas raises a variety of read errors
                reasons.append(f"failed to read dataset CSV: {exc}")
            else:
                evidence["csv_rows"] = int(len(df))
                evidence["csv_columns"] = list(df.columns)
                if isinstance(rows, int) and not isinstance(rows, bool) and len(df) != rows:
                    reasons.append(
                        f"csv rows {len(df)} differ from manifest rows {rows}"
                    )
                if isinstance(columns, (list, tuple)) and list(df.columns) != list(columns):
                    reasons.append("csv columns differ from manifest columns")

    return build_check_result("schema", not reasons, evidence=evidence, reasons=reasons)


def check_target_integrity(
    data_manifest: Mapping[str, Any],
    dataset_path: str | Path | None = None,
    *,
    allow_metadata_only: bool = False,
) -> dict:
    """Validate declared target membership and, with a dataset, numeric values."""
    if not isinstance(data_manifest, Mapping):
        return build_check_result(
            "target_integrity",
            False,
            reasons=["data_manifest must be a mapping"],
        )

    target_columns = data_manifest.get("target_columns")
    if not isinstance(target_columns, (list, tuple)) or len(target_columns) == 0:
        return build_check_result(
            "target_integrity",
            False,
            reasons=["data_manifest.target_columns must be a non-empty list"],
        )

    allow_all_zero = bool(data_manifest.get("allow_all_zero_targets", False))
    evidence: dict[str, Any] = {
        "target_columns": list(target_columns),
        "allow_all_zero_targets": allow_all_zero,
    }
    reasons: list[str] = []
    columns = data_manifest.get("columns", [])
    missing_cols = [
        col for col in target_columns
        if not isinstance(columns, (list, tuple)) or col not in columns
    ]
    if missing_cols:
        reasons.append(f"target columns missing in manifest columns: {missing_cols}")

    resolved = _resolve_dataset_path(dataset_path)
    if resolved is None:
        if not allow_metadata_only:
            reasons.append("dataset_path is required for target statistics")
        result = build_check_result(
            "target_integrity", not reasons, evidence=evidence, reasons=reasons
        )
        result["status"] = "skipped"
        return result

    if not resolved.exists():
        return build_check_result(
            "target_integrity",
            False,
            evidence=evidence,
            reasons=[f"dataset_path does not exist: {resolved}"],
        )

    try:
        df = _read_dataset(resolved)
    except Exception as exc:
        return build_check_result(
            "target_integrity",
            False,
            evidence=evidence,
            reasons=[f"failed to read dataset CSV: {exc}"],
        )

    missing_cols = [col for col in target_columns if col not in df.columns]
    if missing_cols:
        reasons.append(f"target columns missing in CSV: {missing_cols}")

    for col in target_columns:
        if col not in df.columns:
            continue
        series = _coerce_numeric(df[col])
        if series.isna().any():
            reasons.append(f"target column {col!r} has NaN or non-numeric values")
            continue
        if not _all_finite(series):
            reasons.append(f"target column {col!r} has non-finite values")
            continue
        if not allow_all_zero and (series == 0).all():
            reasons.append(
                f"target column {col!r} is all-zero "
                "(set allow_all_zero_targets=true to override)"
            )

    return build_check_result(
        "target_integrity",
        not reasons,
        evidence=evidence,
        reasons=reasons,
    )


def check_return_realism(
    data_manifest: Mapping[str, Any],
    dataset_path: str | Path | None = None,
    *,
    allow_metadata_only: bool = False,
) -> dict:
    """Validate price realism: positive close, OHLC invariant, futures rolls."""
    if not isinstance(data_manifest, Mapping):
        return build_check_result(
            "return_realism",
            False,
            reasons=["data_manifest must be a mapping"],
        )

    reasons: list[str] = []
    evidence: dict[str, Any] = {}

    asset_class = data_manifest.get("asset_class")
    if isinstance(asset_class, str) and asset_class.strip().lower() == "futures":
        metadata = data_manifest.get("metadata") or {}
        if not isinstance(metadata, Mapping):
            metadata = {}
        roll_mask_uri = metadata.get("roll_mask_uri") or data_manifest.get("roll_mask_uri")
        roll_audit_uri = metadata.get("roll_audit_uri") or data_manifest.get("roll_audit_uri")
        evidence["roll_mask_uri"] = roll_mask_uri
        evidence["roll_audit_uri"] = roll_audit_uri
        if not _is_filled(roll_mask_uri):
            reasons.append("futures manifest missing roll_mask_uri")
        if not _is_filled(roll_audit_uri):
            reasons.append("futures manifest missing roll_audit_uri")

    resolved = _resolve_dataset_path(dataset_path)
    if resolved is None:
        if not allow_metadata_only:
            reasons.append("dataset_path is required for return statistics")
        result = build_check_result(
            "return_realism", not reasons, evidence=evidence, reasons=reasons
        )
        result["status"] = "skipped"
        return result
    if resolved is not None:
        if not resolved.exists():
            reasons.append(f"dataset_path does not exist: {resolved}")
        else:
            try:
                df = _read_dataset(resolved)
            except Exception as exc:
                reasons.append(f"failed to read dataset CSV: {exc}")
            else:
                if "close" in df.columns:
                    close = _coerce_numeric(df["close"])
                    if close.isna().any():
                        reasons.append("close column has NaN or non-numeric values")
                    elif (close <= 0).any():
                        reasons.append("close column must be strictly positive")
                    elif len(close) > 1:
                        pct = close.pct_change().iloc[1:]
                        if not _all_finite(pct):
                            reasons.append("close pct_change is not finite after first row")
                if all(col in df.columns for col in _OHLC_COLUMNS):
                    open_s = _coerce_numeric(df["open"])
                    high_s = _coerce_numeric(df["high"])
                    low_s = _coerce_numeric(df["low"])
                    close_s = _coerce_numeric(df["close"])
                    if (high_s < low_s).any():
                        reasons.append("OHLC invariant failed: high below low")
                    body_max = pd.concat([open_s, close_s], axis=1).max(axis=1)
                    body_min = pd.concat([open_s, close_s], axis=1).min(axis=1)
                    if (high_s < body_max).any() or (low_s > body_min).any():
                        reasons.append(
                            "OHLC invariant failed: range does not contain open/close"
                        )

    return build_check_result(
        "return_realism",
        not reasons,
        evidence=evidence,
        reasons=reasons,
    )


def check_feature_assumptions(data_manifest: Mapping[str, Any]) -> dict:
    """Validate the feature_assumptions block declares its policies."""
    if not isinstance(data_manifest, Mapping):
        return build_check_result(
            "feature_assumptions",
            False,
            reasons=["data_manifest must be a mapping"],
        )
    fa = data_manifest.get("feature_assumptions")
    if not isinstance(fa, Mapping):
        return build_check_result(
            "feature_assumptions",
            False,
            reasons=["data_manifest.feature_assumptions must be a mapping"],
        )

    missing = [field for field in _REQUIRED_FEATURE_FIELDS if not _is_filled(fa.get(field))]
    if missing:
        return build_check_result(
            "feature_assumptions",
            False,
            evidence={"feature_assumptions": dict(fa)},
            reasons=[f"feature_assumptions missing required fields: {missing}"],
        )

    return build_check_result(
        "feature_assumptions",
        True,
        evidence={"feature_assumptions": dict(fa)},
    )


def check_eval_consistency(data_manifest: Mapping[str, Any]) -> dict:
    """Validate the eval_consistency block pins split, metrics, and baselines."""
    if not isinstance(data_manifest, Mapping):
        return build_check_result(
            "eval_consistency",
            False,
            reasons=["data_manifest must be a mapping"],
        )
    ec = data_manifest.get("eval_consistency")
    if not isinstance(ec, Mapping):
        return build_check_result(
            "eval_consistency",
            False,
            reasons=["data_manifest.eval_consistency must be a mapping"],
        )

    missing = [field for field in _REQUIRED_EVAL_FIELDS if not _is_filled(ec.get(field))]
    if missing:
        return build_check_result(
            "eval_consistency",
            False,
            evidence={"eval_consistency": dict(ec)},
            reasons=[f"eval_consistency missing required fields: {missing}"],
        )

    return build_check_result(
        "eval_consistency",
        True,
        evidence={"eval_consistency": dict(ec)},
    )


def check_provenance(
    data_manifest: Mapping[str, Any],
    dataset_path: str | Path | None = None,
) -> dict:
    """Validate provenance: sha256, timestamps, source, file digest match."""
    if not isinstance(data_manifest, Mapping):
        return build_check_result(
            "provenance",
            False,
            reasons=["data_manifest must be a mapping"],
        )

    reasons: list[str] = []
    evidence: dict[str, Any] = {}

    sha = data_manifest.get("sha256")
    if not isinstance(sha, str) or not _SHA256_RE.match(sha):
        reasons.append("sha256 must be 64 lowercase hex characters")

    if not _is_filled(data_manifest.get("timestamp_start")):
        reasons.append("timestamp_start required")
    if not _is_filled(data_manifest.get("timestamp_end")):
        reasons.append("timestamp_end required")

    data_source = data_manifest.get("data_source") or data_manifest.get("provenance")
    if not _is_filled(data_source):
        reasons.append("data_source or provenance evidence required")
    evidence["data_source"] = data_source

    resolved = _resolve_dataset_path(dataset_path)
    if resolved is not None:
        if not resolved.exists():
            reasons.append(f"dataset_path does not exist: {resolved}")
        elif isinstance(sha, str) and _SHA256_RE.match(sha):
            recomputed = file_sha256(resolved)
            evidence["recomputed_sha256"] = recomputed
            if recomputed != sha:
                reasons.append("recomputed file sha256 differs from manifest sha256")

    return build_check_result(
        "provenance",
        not reasons,
        evidence=evidence,
        reasons=reasons,
    )


def check_market_quality(data_manifest: Mapping[str, Any]) -> dict:
    """Verify a published quality report without promoting unknown PIT evidence."""
    report = data_manifest.get("quality_report")
    reasons = []
    if not isinstance(report, Mapping):
        return build_check_result("market_quality", False, reasons=["quality report missing"])
    body = {key: value for key, value in report.items() if key != "report_hash"}
    if report.get("report_hash") != hash_mapping(body):
        reasons.append("quality report hash mismatch")
    if report.get("content_hash") != data_manifest.get("content_hash"):
        reasons.append("quality report content identity mismatch")
    if not isinstance(report.get("content_hash"), str) or not _SHA256_RE.fullmatch(report["content_hash"]):
        reasons.append("quality report requires a SHA-256 content identity")
    if report.get("closed_bar_status") != "verified":
        reasons.append("closed-bar cutoff is unknown")
    if report.get("availability_status") != "verified":
        reasons.append("point-in-time availability is unknown")
    if report.get("calendar_status") not in {"explicit_schedule", "fixed_frequency"}:
        reasons.append("calendar/frequency evidence is unknown")
    if report.get("gap_count") != 0:
        reasons.append("calendar/frequency quality issues remain")
    return build_check_result("market_quality", not reasons, evidence=dict(report), reasons=reasons)


def run_data_audit(
    data_manifest: Mapping[str, Any],
    dataset_path: str | Path | None = None,
    *,
    require_point_in_time: bool = False,
    allow_metadata_only: bool = False,
) -> dict:
    """Run the base statistical/data checks; optionally require PIT evidence.

    Clock/cutoff/availability quality remains visible in ``point_in_time`` even
    when not required. A base audit pass is never a point-in-time certification.
    Missing dataset values fail closed unless ``allow_metadata_only=True``;
    skipped target/return statistics remain explicitly labeled in either mode.
    """
    if not isinstance(require_point_in_time, bool):
        raise ValueError("require_point_in_time must be a boolean")
    if not isinstance(allow_metadata_only, bool):
        raise ValueError("allow_metadata_only must be a boolean")
    checks = [
        check_schema(data_manifest, dataset_path),
        check_target_integrity(
            data_manifest, dataset_path, allow_metadata_only=allow_metadata_only
        ),
        check_return_realism(
            data_manifest, dataset_path, allow_metadata_only=allow_metadata_only
        ),
        check_feature_assumptions(data_manifest),
        check_eval_consistency(data_manifest),
        check_provenance(data_manifest, dataset_path),
    ]
    quality_check = check_market_quality(data_manifest if isinstance(data_manifest, Mapping) else {})
    if require_point_in_time:
        checks.append(quality_check)

    aggregated_reasons: list[str] = []
    for check in checks:
        if not check["ok"]:
            for reason in check["reasons"]:
                aggregated_reasons.append(f"{check['name']}: {reason}")

    manifest_for_hash = dict(data_manifest) if isinstance(data_manifest, Mapping) else {}

    return {
        "schema_version": SCHEMA_VERSION,
        "ok": all(check["ok"] for check in checks),
        "checks": checks,
        "reasons": aggregated_reasons,
        "data_manifest_hash": hash_mapping(manifest_for_hash),
        "point_in_time": {
            "required": require_point_in_time,
            "status": ("passed" if quality_check["ok"] else "failed") if require_point_in_time else "not_requested",
            "check": quality_check,
        },
    }


__all__ = [
    "SCHEMA_VERSION",
    "build_check_result",
    "check_schema",
    "check_target_integrity",
    "check_return_realism",
    "check_feature_assumptions",
    "check_eval_consistency",
    "check_provenance",
    "check_market_quality",
    "run_data_audit",
]
