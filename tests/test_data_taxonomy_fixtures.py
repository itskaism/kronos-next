"""Tests pinning the Kronos multi-market data taxonomy contract.

These tests are intentionally CPU-only and dependency-light. They prove
that the canonical fixtures under ``tests/fixtures/data_taxonomy/``
round-trip through :func:`kronos_ops.data_contract.validate_market_csv`
with manifest metadata appropriate for each supported asset class, and
that required-field omissions remain fail-closed.

They also pin ``docs/data-taxonomy.md`` as the canonical doc for the
MVP data layer, the multi-market asset coverage, the phase-2 layers
(news/macro/fundamental), and the no-leakage / as_of contract.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "data_taxonomy"
TAXONOMY_DOC = ROOT / "docs" / "data-taxonomy.md"

ASSET_CLASSES = ("forex", "crypto", "futures", "equity")
REQUIRED_MANIFEST_KEYS = (
    "asset_class",
    "instrument_id",
    "calendar_id",
    "metadata",
    "expected_freq",
    "source",
    "provenance",
)


def _load_manifest(asset_class: str) -> dict:
    manifest_path = FIXTURE_DIR / f"{asset_class}_manifest.json"
    assert manifest_path.exists(), f"missing manifest fixture: {manifest_path}"
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _fixture_csv(asset_class: str) -> Path:
    csv_path = FIXTURE_DIR / f"{asset_class}_minimal.csv"
    assert csv_path.exists(), f"missing csv fixture: {csv_path}"
    return csv_path


def _is_ascii(text: str) -> bool:
    return all(ord(ch) < 128 for ch in text)


@pytest.mark.parametrize("asset_class", ASSET_CLASSES)
def test_fixture_files_exist_and_are_ascii(asset_class):
    csv_path = _fixture_csv(asset_class)
    manifest_path = FIXTURE_DIR / f"{asset_class}_manifest.json"
    csv_text = csv_path.read_text(encoding="utf-8")
    manifest_text = manifest_path.read_text(encoding="utf-8")
    assert _is_ascii(csv_text), f"{csv_path} must be ASCII"
    assert _is_ascii(manifest_text), f"{manifest_path} must be ASCII"


@pytest.mark.parametrize("asset_class", ASSET_CLASSES)
def test_fixture_manifest_declares_required_taxonomy_fields(asset_class):
    manifest = _load_manifest(asset_class)
    missing = [key for key in REQUIRED_MANIFEST_KEYS if key not in manifest]
    assert missing == [], f"{asset_class} manifest missing taxonomy fields: {missing}"
    assert manifest["asset_class"] == asset_class
    assert isinstance(manifest["metadata"], dict)
    assert isinstance(manifest["instrument_id"], str) and manifest["instrument_id"].strip()
    assert isinstance(manifest["calendar_id"], str) and manifest["calendar_id"].strip()


@pytest.mark.parametrize("asset_class", ASSET_CLASSES)
def test_fixture_csv_rows_are_strictly_increasing_and_ohlc_consistent(asset_class):
    csv_path = _fixture_csv(asset_class)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert rows, f"{csv_path} must have at least one row"
    prev_ts = None
    for row in rows:
        ts = row["timestamps"]
        assert ts, f"{csv_path} has empty timestamp"
        if prev_ts is not None:
            assert ts > prev_ts, f"{csv_path} timestamps must be strictly increasing"
        prev_ts = ts
        o = float(row["open"])
        h = float(row["high"])
        low = float(row["low"])
        c = float(row["close"])
        assert h >= max(o, c) and low <= min(o, c), (
            f"{csv_path} OHLC invariant failed at row {row}"
        )


def test_forex_fixture_round_trips_with_pair_metadata():
    from kronos_ops.data_contract import validate_market_csv

    manifest = _load_manifest("forex")
    out = validate_market_csv(
        _fixture_csv("forex"),
        expected_freq=manifest["expected_freq"],
        asset_class="forex",
        instrument_id=manifest["instrument_id"],
        calendar_id=manifest["calendar_id"],
        metadata=manifest["metadata"],
    )
    assert out["asset_class"] == "forex"
    assert out["metadata"]["base_currency"] == manifest["metadata"]["base_currency"]
    assert out["metadata"]["quote_currency"] == manifest["metadata"]["quote_currency"]
    assert out["metadata"]["pair"] == manifest["metadata"]["pair"]


def test_crypto_fixture_round_trips_with_venue_metadata():
    from kronos_ops.data_contract import validate_market_csv

    manifest = _load_manifest("crypto")
    out = validate_market_csv(
        _fixture_csv("crypto"),
        expected_freq=manifest["expected_freq"],
        asset_class="crypto",
        instrument_id=manifest["instrument_id"],
        calendar_id=manifest["calendar_id"],
        metadata=manifest["metadata"],
    )
    assert out["asset_class"] == "crypto"
    assert out["metadata"]["venue"] == manifest["metadata"]["venue"]
    assert out["metadata"]["quote_currency"] == manifest["metadata"]["quote_currency"]
    assert out["metadata"]["symbol"] == manifest["metadata"]["symbol"]


def test_forex_fixture_fails_closed_without_pair_metadata():
    from kronos_ops.data_contract import validate_market_csv

    manifest = _load_manifest("forex")
    bad_metadata = {k: v for k, v in manifest["metadata"].items() if k != "pair"}
    with pytest.raises(ValueError, match="pair"):
        validate_market_csv(
            _fixture_csv("forex"),
            expected_freq=manifest["expected_freq"],
            asset_class="forex",
            instrument_id=manifest["instrument_id"],
            calendar_id=manifest["calendar_id"],
            metadata=bad_metadata,
        )


def test_crypto_fixture_fails_closed_without_venue_metadata():
    from kronos_ops.data_contract import validate_market_csv

    manifest = _load_manifest("crypto")
    bad_metadata = {k: v for k, v in manifest["metadata"].items() if k != "venue"}
    with pytest.raises(ValueError, match="venue"):
        validate_market_csv(
            _fixture_csv("crypto"),
            expected_freq=manifest["expected_freq"],
            asset_class="crypto",
            instrument_id=manifest["instrument_id"],
            calendar_id=manifest["calendar_id"],
            metadata=bad_metadata,
        )


def test_futures_fixture_round_trips_only_with_roll_artifacts():
    from kronos_ops.data_contract import validate_market_csv

    manifest = _load_manifest("futures")
    metadata = dict(manifest["metadata"])
    assert "roll_mask_uri" in metadata and metadata["roll_mask_uri"].strip()
    assert "roll_audit_uri" in metadata and metadata["roll_audit_uri"].strip()

    out = validate_market_csv(
        _fixture_csv("futures"),
        expected_freq=manifest["expected_freq"],
        asset_class="futures",
        instrument_id=manifest["instrument_id"],
        calendar_id=manifest["calendar_id"],
        metadata=metadata,
    )
    assert out["asset_class"] == "futures"
    assert out["metadata"]["roll_mask_uri"] == metadata["roll_mask_uri"]
    assert out["metadata"]["roll_audit_uri"] == metadata["roll_audit_uri"]


def test_futures_fixture_fails_closed_without_roll_mask_uri():
    from kronos_ops.data_contract import validate_market_csv

    manifest = _load_manifest("futures")
    bad_metadata = {k: v for k, v in manifest["metadata"].items() if k != "roll_mask_uri"}
    with pytest.raises(ValueError, match="roll_mask_uri"):
        validate_market_csv(
            _fixture_csv("futures"),
            expected_freq=manifest["expected_freq"],
            asset_class="futures",
            instrument_id=manifest["instrument_id"],
            calendar_id=manifest["calendar_id"],
            metadata=bad_metadata,
        )


def test_futures_fixture_fails_closed_without_roll_audit_uri():
    from kronos_ops.data_contract import validate_market_csv

    manifest = _load_manifest("futures")
    bad_metadata = {k: v for k, v in manifest["metadata"].items() if k != "roll_audit_uri"}
    with pytest.raises(ValueError, match="roll_audit_uri"):
        validate_market_csv(
            _fixture_csv("futures"),
            expected_freq=manifest["expected_freq"],
            asset_class="futures",
            instrument_id=manifest["instrument_id"],
            calendar_id=manifest["calendar_id"],
            metadata=bad_metadata,
        )


def test_equity_fixture_round_trips_with_corporate_actions_uri():
    from kronos_ops.data_contract import validate_market_csv

    manifest = _load_manifest("equity")
    metadata = dict(manifest["metadata"])
    assert metadata.get("corporate_actions_uri", "").strip()
    out = validate_market_csv(
        _fixture_csv("equity"),
        expected_freq=manifest["expected_freq"],
        asset_class="equity",
        instrument_id=manifest["instrument_id"],
        calendar_id=manifest["calendar_id"],
        metadata=metadata,
    )
    assert out["asset_class"] == "equity"
    assert out["metadata"]["corporate_actions_uri"] == metadata["corporate_actions_uri"]


def test_equity_fixture_fails_closed_without_corporate_actions_uri():
    from kronos_ops.data_contract import validate_market_csv

    manifest = _load_manifest("equity")
    bad_metadata = {
        k: v for k, v in manifest["metadata"].items() if k != "corporate_actions_uri"
    }
    with pytest.raises(ValueError, match="corporate_actions_uri"):
        validate_market_csv(
            _fixture_csv("equity"),
            expected_freq=manifest["expected_freq"],
            asset_class="equity",
            instrument_id=manifest["instrument_id"],
            calendar_id=manifest["calendar_id"],
            metadata=bad_metadata,
        )


def test_taxonomy_doc_exists_and_is_ascii():
    assert TAXONOMY_DOC.exists(), "docs/data-taxonomy.md must exist"
    text = TAXONOMY_DOC.read_text(encoding="utf-8")
    assert _is_ascii(text), "docs/data-taxonomy.md must be ASCII / English-only"


def test_taxonomy_doc_mentions_mvp_phase2_and_no_leakage():
    text = TAXONOMY_DOC.read_text(encoding="utf-8").lower()
    required_terms = [
        "mvp data layer",
        "ohlcv",
        "asset metadata",
        "calendar",
        "friction",
        "walk-forward",
        "baseline",
        "forex",
        "crypto",
        "futures",
        "equity",
        "etf",
        "raw",
        "derived",
        "as_of",
        "no-leakage",
        "closed bars",
        "roll_mask_uri",
        "roll_audit_uri",
        "corporate_actions_uri",
        "point-in-time universe",
        "phase-2",
        "news",
        "macro",
        "fundamental",
        "no live trading",
        "no broker execution",
    ]
    missing = [term for term in required_terms if term not in text]
    assert missing == [], f"docs/data-taxonomy.md must mention: {missing}"
