from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _write_prices(
    path: Path,
    *,
    periods: int = 12,
    with_target: bool = True,
    all_zero_target: bool = False,
    target_nan: bool = False,
    target_string: bool = False,
) -> pd.DataFrame:
    timestamps = pd.date_range("2024-01-01", periods=periods, freq="h")
    df = pd.DataFrame(
        {
            "timestamps": timestamps,
            "open": np.linspace(100.0, 111.0, periods),
            "high": np.linspace(101.0, 112.0, periods),
            "low": np.linspace(99.0, 110.0, periods),
            "close": np.linspace(100.5, 111.5, periods),
            "volume": np.arange(1, periods + 1, dtype=float),
        }
    )
    if with_target:
        if target_string:
            df["target_5h"] = ["up", "down"] * (periods // 2) + (["up"] if periods % 2 else [])
        elif all_zero_target:
            df["target_5h"] = np.zeros(periods, dtype=float)
        elif target_nan:
            values = np.linspace(0.001, 0.005, periods)
            values[3] = np.nan
            df["target_5h"] = values
        else:
            df["target_5h"] = np.linspace(0.001, 0.005, periods)
    df.to_csv(path, index=False)
    return df


def _augment_full_manifest(manifest: dict) -> dict:
    augmented = dict(manifest)
    augmented["target_columns"] = ["target_5h"]
    augmented["feature_assumptions"] = {
        "feature_view": "ohlcv_basic_v1",
        "timestamp_policy": "anchor_close",
        "leakage_policy": "no_lookahead",
    }
    augmented["eval_consistency"] = {
        "split_hash": "a" * 64,
        "metric_set": ["mae_price", "directional_accuracy"],
        "baseline_set": ["persistence", "no_position"],
    }
    augmented["data_source"] = "test_synthetic_v1"
    return augmented


def test_run_data_audit_happy_path_passes_with_full_manifest(tmp_path: Path) -> None:
    from kronos_ops.data_audit import run_data_audit
    from kronos_ops.data_contract import validate_market_csv

    csv_path = tmp_path / "prices.csv"
    _write_prices(csv_path)
    manifest = _augment_full_manifest(validate_market_csv(csv_path, expected_freq="h"))

    audit = run_data_audit(manifest, dataset_path=csv_path)

    assert audit["ok"] is True
    assert audit["reasons"] == []
    expected_names = {
        "schema",
        "target_integrity",
        "return_realism",
        "feature_assumptions",
        "eval_consistency",
        "provenance",
    }
    assert {check["name"] for check in audit["checks"]} == expected_names
    assert all(check["ok"] is True for check in audit["checks"])
    assert isinstance(audit["schema_version"], int) and audit["schema_version"] >= 1
    assert isinstance(audit["data_manifest_hash"], str)
    assert len(audit["data_manifest_hash"]) == 64


def test_build_check_result_returns_stable_shape() -> None:
    from kronos_ops.data_audit import build_check_result

    result = build_check_result("schema", True, evidence={"x": 1}, reasons=None)
    assert set(result.keys()) == {"name", "ok", "evidence", "reasons"}
    assert result["name"] == "schema"
    assert result["ok"] is True
    assert result["evidence"] == {"x": 1}
    assert result["reasons"] == []

    bad = build_check_result("schema", False, reasons=["missing keys"])
    assert bad["ok"] is False
    assert bad["evidence"] == {}
    assert bad["reasons"] == ["missing keys"]


def test_check_schema_fails_when_required_keys_missing() -> None:
    from kronos_ops.data_audit import check_schema

    result = check_schema({"rows": 5})

    assert result["ok"] is False
    assert any("sha256" in reason or "timestamp_start" in reason for reason in result["reasons"])


def test_check_schema_fails_when_rows_non_positive() -> None:
    from kronos_ops.data_audit import check_schema

    manifest = {
        "sha256": "a" * 64,
        "rows": 0,
        "columns": ["timestamps", "close"],
        "timestamp_start": "2024-01-01T00:00:00",
        "timestamp_end": "2024-01-01T05:00:00",
    }

    result = check_schema(manifest)

    assert result["ok"] is False
    assert any("rows" in reason for reason in result["reasons"])


def test_check_schema_detects_csv_drift_when_dataset_path_given(tmp_path: Path) -> None:
    from kronos_ops.data_audit import check_schema
    from kronos_ops.data_contract import validate_market_csv

    csv_path = tmp_path / "prices.csv"
    _write_prices(csv_path)
    manifest = validate_market_csv(csv_path, expected_freq="h")
    manifest = dict(manifest)
    manifest["rows"] = manifest["rows"] + 1  # tamper

    result = check_schema(manifest, dataset_path=csv_path)

    assert result["ok"] is False
    assert any("rows" in reason for reason in result["reasons"])


def test_check_target_integrity_fails_without_target_columns(tmp_path: Path) -> None:
    from kronos_ops.data_audit import check_target_integrity

    csv_path = tmp_path / "prices.csv"
    _write_prices(csv_path)

    result = check_target_integrity({}, dataset_path=csv_path)

    assert result["ok"] is False
    assert any("target_columns" in reason for reason in result["reasons"])


def test_check_target_integrity_rejects_nan_targets(tmp_path: Path) -> None:
    from kronos_ops.data_audit import check_target_integrity

    csv_path = tmp_path / "prices.csv"
    _write_prices(csv_path, target_nan=True)

    result = check_target_integrity(
        {"target_columns": ["target_5h"], "columns": ["target_5h"]}, dataset_path=csv_path
    )

    assert result["ok"] is False
    assert any("NaN or non-numeric" in reason for reason in result["reasons"])


def test_check_target_integrity_rejects_non_numeric_targets(tmp_path: Path) -> None:
    from kronos_ops.data_audit import check_target_integrity

    csv_path = tmp_path / "prices.csv"
    _write_prices(csv_path, target_string=True)

    result = check_target_integrity(
        {"target_columns": ["target_5h"], "columns": ["target_5h"]}, dataset_path=csv_path
    )

    assert result["ok"] is False
    assert any("NaN or non-numeric" in reason for reason in result["reasons"])


def test_check_target_integrity_rejects_all_zero_unless_override(tmp_path: Path) -> None:
    from kronos_ops.data_audit import check_target_integrity

    csv_path = tmp_path / "prices.csv"
    _write_prices(csv_path, all_zero_target=True)

    blocked = check_target_integrity(
        {"target_columns": ["target_5h"], "columns": ["target_5h"]}, dataset_path=csv_path
    )
    assert blocked["ok"] is False
    assert any("zero" in reason for reason in blocked["reasons"])

    allowed = check_target_integrity(
        {
            "target_columns": ["target_5h"],
            "columns": ["target_5h"],
            "allow_all_zero_targets": True,
        },
        dataset_path=csv_path,
    )
    assert allowed["ok"] is True


def test_check_return_realism_futures_fails_without_roll_artifacts(tmp_path: Path) -> None:
    from kronos_ops.data_audit import check_return_realism

    csv_path = tmp_path / "es.csv"
    _write_prices(csv_path)

    manifest = {
        "asset_class": "futures",
        "columns": ["timestamps", "open", "high", "low", "close", "volume"],
        "metadata": {"root_symbol": "ES"},
    }

    result = check_return_realism(manifest, dataset_path=csv_path)

    assert result["ok"] is False
    assert any("roll" in reason for reason in result["reasons"])


def test_check_return_realism_futures_passes_with_roll_artifacts(tmp_path: Path) -> None:
    from kronos_ops.data_audit import check_return_realism

    csv_path = tmp_path / "es.csv"
    _write_prices(csv_path)

    manifest = {
        "asset_class": "futures",
        "columns": ["timestamps", "open", "high", "low", "close", "volume"],
        "metadata": {
            "root_symbol": "ES",
            "roll_mask_uri": "file:///data/futures/ES/roll_mask.parquet",
            "roll_audit_uri": "file:///data/futures/ES/roll_audit.json",
        },
    }

    result = check_return_realism(manifest, dataset_path=csv_path)

    assert result["ok"] is True


def test_check_return_realism_rejects_non_positive_close(tmp_path: Path) -> None:
    from kronos_ops.data_audit import check_return_realism

    csv_path = tmp_path / "bad_close.csv"
    df = pd.DataFrame(
        {
            "timestamps": pd.date_range("2024-01-01", periods=5, freq="h"),
            "open": [1.0, 1.0, 1.0, 1.0, 1.0],
            "high": [2.0, 2.0, 2.0, 2.0, 2.0],
            "low": [0.0, 0.5, 0.0, 0.5, 0.5],
            "close": [1.0, 1.0, 0.0, 1.0, 1.0],
        }
    )
    df.to_csv(csv_path, index=False)

    result = check_return_realism({"columns": list(df.columns)}, dataset_path=csv_path)

    assert result["ok"] is False
    assert any("close" in reason for reason in result["reasons"])


def test_check_feature_assumptions_requires_three_fields() -> None:
    from kronos_ops.data_audit import check_feature_assumptions

    missing = check_feature_assumptions({})
    assert missing["ok"] is False
    assert any("feature_assumptions" in reason for reason in missing["reasons"])

    partial = check_feature_assumptions(
        {"feature_assumptions": {"feature_view": "ohlcv_basic_v1"}}
    )
    assert partial["ok"] is False
    assert any(
        "timestamp_policy" in reason or "leakage_policy" in reason
        for reason in partial["reasons"]
    )

    full = check_feature_assumptions(
        {
            "feature_assumptions": {
                "feature_view": "ohlcv_basic_v1",
                "timestamp_policy": "anchor_close",
                "leakage_policy": "no_lookahead",
            }
        }
    )
    assert full["ok"] is True


def test_check_eval_consistency_requires_three_fields() -> None:
    from kronos_ops.data_audit import check_eval_consistency

    missing = check_eval_consistency({})
    assert missing["ok"] is False

    partial = check_eval_consistency({"eval_consistency": {"split_hash": "a" * 64}})
    assert partial["ok"] is False
    assert any(
        "metric_set" in reason or "baseline_set" in reason
        for reason in partial["reasons"]
    )

    full = check_eval_consistency(
        {
            "eval_consistency": {
                "split_hash": "a" * 64,
                "metric_set": ["mae_price"],
                "baseline_set": ["persistence"],
            }
        }
    )
    assert full["ok"] is True


def test_check_provenance_requires_sha_timestamps_and_data_source(tmp_path: Path) -> None:
    from kronos_ops.data_audit import check_provenance
    from kronos_ops.data_contract import validate_market_csv

    csv_path = tmp_path / "prices.csv"
    _write_prices(csv_path)
    manifest = validate_market_csv(csv_path, expected_freq="h")

    no_source = check_provenance(manifest, dataset_path=csv_path)
    assert no_source["ok"] is False
    assert any("data_source" in reason or "provenance" in reason for reason in no_source["reasons"])

    with_source = dict(manifest)
    with_source["data_source"] = "test_synthetic_v1"
    ok_result = check_provenance(with_source, dataset_path=csv_path)
    assert ok_result["ok"] is True


def test_check_provenance_rejects_short_or_invalid_sha() -> None:
    from kronos_ops.data_audit import check_provenance

    short = check_provenance({"sha256": "abc", "data_source": "x", "timestamp_start": "t", "timestamp_end": "t"})
    assert short["ok"] is False
    assert any("sha256" in reason for reason in short["reasons"])


def test_check_provenance_detects_sha_mismatch_against_dataset(tmp_path: Path) -> None:
    from kronos_ops.data_audit import check_provenance
    from kronos_ops.data_contract import validate_market_csv

    csv_path = tmp_path / "prices.csv"
    _write_prices(csv_path)
    manifest = validate_market_csv(csv_path, expected_freq="h")
    tampered = dict(manifest)
    tampered["sha256"] = "0" * 64
    tampered["data_source"] = "test_synthetic_v1"

    result = check_provenance(tampered, dataset_path=csv_path)

    assert result["ok"] is False
    assert any("sha" in reason.lower() for reason in result["reasons"])


def test_run_data_audit_blocks_on_unknown_evidence(tmp_path: Path) -> None:
    from kronos_ops.data_audit import run_data_audit

    audit = run_data_audit({"sha256": "a" * 64})

    assert audit["ok"] is False
    assert audit["reasons"]


def test_run_data_audit_data_manifest_hash_stable_across_key_ordering() -> None:
    from kronos_ops.data_audit import run_data_audit

    base = {
        "sha256": "f" * 64,
        "rows": 8,
        "columns": ["timestamps", "open", "high", "low", "close"],
        "timestamp_start": "2024-01-01T00:00:00",
        "timestamp_end": "2024-01-01T07:00:00",
        "data_source": "test_synthetic_v1",
        "target_columns": ["target_5h"],
        "feature_assumptions": {
            "feature_view": "ohlcv_basic_v1",
            "timestamp_policy": "anchor_close",
            "leakage_policy": "no_lookahead",
        },
        "eval_consistency": {
            "split_hash": "a" * 64,
            "metric_set": ["mae_price"],
            "baseline_set": ["persistence"],
        },
    }
    reordered = {key: base[key] for key in reversed(list(base.keys()))}

    first = run_data_audit(base)
    second = run_data_audit(reordered)

    assert first["data_manifest_hash"] == second["data_manifest_hash"]


def test_default_audit_exposes_unknown_pit_without_changing_base_gate(tmp_path: Path) -> None:
    from kronos_ops.data_audit import run_data_audit
    from kronos_ops.data_contract import validate_market_csv

    csv_path = tmp_path / "floating.csv"
    _write_prices(csv_path)
    manifest = _augment_full_manifest(validate_market_csv(csv_path, expected_freq="h"))
    base = run_data_audit(manifest, dataset_path=csv_path)
    assert base["ok"] is True
    assert base["point_in_time"]["status"] == "not_requested"
    assert base["point_in_time"]["check"]["ok"] is False
    assert base["point_in_time"]["check"]["evidence"]["closed_bar_status"] == "unknown"
    assert base["point_in_time"]["check"]["evidence"]["timestamp_timezone"] == "floating_unknown"
    required = run_data_audit(manifest, dataset_path=csv_path, require_point_in_time=True)
    assert required["ok"] is False
    assert required["point_in_time"]["status"] == "failed"
    assert any("closed-bar cutoff is unknown" in reason for reason in required["reasons"])
    manifest.pop("quality_report")
    missing = run_data_audit(manifest, dataset_path=csv_path, require_point_in_time=True)
    assert missing["ok"] is False
    assert any("quality report missing" in reason for reason in missing["reasons"])


def test_explicit_pit_gate_passes_only_with_verified_clock_and_availability(tmp_path: Path) -> None:
    from kronos_ops.data_audit import run_data_audit
    from kronos_ops.data_contract import validate_market_csv

    csv_path = tmp_path / "localized.csv"
    frame = _write_prices(csv_path)
    frame["available_at"] = frame["timestamps"]
    frame.to_csv(csv_path, index=False)
    manifest = _augment_full_manifest(validate_market_csv(
        csv_path, expected_freq="h", source_timezone="UTC",
        as_of="2024-01-01T11:00:00Z", available_at_col="available_at",
    ))
    audit = run_data_audit(manifest, dataset_path=csv_path, require_point_in_time=True)
    assert audit["ok"] is True
    assert audit["point_in_time"]["required"] is True
    assert audit["point_in_time"]["status"] == "passed"


def test_audit_requires_dataset_unless_metadata_only_is_explicit(tmp_path: Path) -> None:
    from kronos_ops.data_audit import run_data_audit
    from kronos_ops.data_contract import validate_market_csv

    csv_path = tmp_path / "prices.csv"
    _write_prices(csv_path)
    manifest = _augment_full_manifest(validate_market_csv(csv_path, expected_freq="h"))
    assert run_data_audit(manifest, dataset_path=csv_path)["ok"] is True

    strict = run_data_audit(manifest)
    assert strict["ok"] is False
    for check in strict["checks"]:
        if check["name"] in {"target_integrity", "return_realism"}:
            assert check["status"] == "skipped"
            assert check["ok"] is False
            assert any("dataset_path" in reason for reason in check["reasons"])

    metadata = run_data_audit(manifest, allow_metadata_only=True)
    assert metadata["ok"] is True
    for check in metadata["checks"]:
        if check["name"] in {"target_integrity", "return_realism"}:
            assert check["status"] == "skipped"

    manifest["columns"].remove("target_5h")
    assert run_data_audit(manifest, allow_metadata_only=True)["ok"] is False


def test_target_integrity_rejects_target_absent_from_manifest_columns(tmp_path: Path) -> None:
    from kronos_ops.data_audit import check_target_integrity

    csv_path = tmp_path / "prices.csv"
    frame = _write_prices(csv_path)
    manifest = {"target_columns": ["target_5h"], "columns": list(frame.columns)}
    assert check_target_integrity(manifest, dataset_path=csv_path)["ok"] is True
    manifest["columns"].remove("target_5h")
    rejected = check_target_integrity(manifest, dataset_path=csv_path)
    assert rejected["ok"] is False
    assert any("manifest columns" in reason for reason in rejected["reasons"])


def test_metadata_only_does_not_override_failed_dataset_statistics(tmp_path: Path) -> None:
    from kronos_ops.data_audit import run_data_audit
    from kronos_ops.data_contract import validate_market_csv

    csv_path = tmp_path / "prices.csv"
    _write_prices(csv_path, all_zero_target=True)
    manifest = _augment_full_manifest(validate_market_csv(csv_path, expected_freq="h"))
    audit = run_data_audit(manifest, dataset_path=csv_path, allow_metadata_only=True)
    assert audit["ok"] is False
    assert any("all-zero" in reason for reason in audit["reasons"])

    manifest["asset_class"] = "futures"
    metadata = run_data_audit(manifest, allow_metadata_only=True)
    assert metadata["ok"] is False
    assert any("roll_mask_uri" in reason for reason in metadata["reasons"])
