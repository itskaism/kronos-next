from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _write_prices(path: Path, periods: int = 8) -> None:
    timestamps = pd.date_range("2024-01-01", periods=periods, freq="h")
    pd.DataFrame(
        {
            "timestamps": timestamps,
            "open": np.linspace(100.0, 107.0, periods),
            "high": np.linspace(101.0, 108.0, periods),
            "low": np.linspace(99.0, 106.0, periods),
            "close": np.linspace(100.5, 107.5, periods),
            "volume": np.arange(1, periods + 1, dtype=float),
        }
    ).to_csv(path, index=False)


def test_validate_market_csv_without_asset_metadata_keeps_existing_manifest_shape(tmp_path):
    from kronos_ops.data_contract import validate_market_csv

    csv_path = tmp_path / "prices.csv"
    _write_prices(csv_path)

    manifest = validate_market_csv(csv_path, expected_freq="h")

    assert "asset_class" not in manifest
    assert "instrument_id" not in manifest
    assert "calendar_id" not in manifest
    assert "metadata" not in manifest
    assert manifest["rows"] == 8


def test_validate_market_csv_records_asset_metadata_when_provided(tmp_path):
    from kronos_ops.asset_metadata import AssetClass, InstrumentSpec
    from kronos_ops.data_contract import validate_market_csv

    csv_path = tmp_path / "prices.csv"
    _write_prices(csv_path)

    spec = InstrumentSpec(
        instrument_id="EURUSD",
        asset_class=AssetClass.FOREX,
        calendar_id="forex_24x5",
        metadata={"base_currency": "EUR", "quote_currency": "USD", "pair": "EUR/USD"},
    )

    manifest = validate_market_csv(csv_path, expected_freq="h", instrument_spec=spec)

    assert manifest["asset_class"] == "forex"
    assert manifest["instrument_id"] == "EURUSD"
    assert manifest["calendar_id"] == "forex_24x5"
    assert manifest["metadata"]["pair"] == "EUR/USD"


def test_validate_market_csv_accepts_kwarg_asset_metadata(tmp_path):
    from kronos_ops.data_contract import validate_market_csv

    csv_path = tmp_path / "prices.csv"
    _write_prices(csv_path)

    manifest = validate_market_csv(
        csv_path,
        expected_freq="h",
        asset_class="crypto",
        instrument_id="BTCUSDT",
        calendar_id="crypto_24x7",
        metadata={"symbol": "BTCUSDT", "venue": "binance", "quote_currency": "USDT"},
    )

    assert manifest["asset_class"] == "crypto"
    assert manifest["instrument_id"] == "BTCUSDT"
    assert manifest["calendar_id"] == "crypto_24x7"
    assert manifest["metadata"]["venue"] == "binance"


def test_validate_market_csv_rejects_futures_without_roll_artifacts(tmp_path):
    from kronos_ops.asset_metadata import AssetClass, InstrumentSpec
    from kronos_ops.data_contract import validate_market_csv

    csv_path = tmp_path / "es_continuous.csv"
    _write_prices(csv_path)

    spec = InstrumentSpec(
        instrument_id="ES_continuous",
        asset_class=AssetClass.FUTURES,
        calendar_id="cme_futures",
        metadata={
            "root_symbol": "ES",
            "continuous_series_method": "calendar_roll",
            "tick_size": 0.25,
            "multiplier": 50,
        },
    )

    with pytest.raises(ValueError, match="roll_mask_uri|roll_audit_uri"):
        validate_market_csv(csv_path, expected_freq="h", instrument_spec=spec)


def test_validate_market_csv_rejects_equity_without_corporate_actions(tmp_path):
    from kronos_ops.data_contract import validate_market_csv

    csv_path = tmp_path / "aapl.csv"
    _write_prices(csv_path)

    with pytest.raises(ValueError, match="corporate_actions_uri"):
        validate_market_csv(
            csv_path,
            expected_freq="h",
            asset_class="equity",
            instrument_id="AAPL",
            calendar_id="us_equities",
            metadata={"ticker": "AAPL", "exchange": "NASDAQ", "currency": "USD"},
        )


def test_validate_market_csv_accepts_valid_futures_manifest(tmp_path):
    from kronos_ops.data_contract import validate_market_csv

    csv_path = tmp_path / "es.csv"
    _write_prices(csv_path)

    manifest = validate_market_csv(
        csv_path,
        expected_freq="h",
        asset_class="futures",
        instrument_id="ES_continuous",
        calendar_id="cme_futures",
        metadata={
            "root_symbol": "ES",
            "continuous_series_method": "calendar_roll",
            "tick_size": 0.25,
            "multiplier": 50,
            "roll_mask_uri": "file:///data/futures/ES/roll_mask.parquet",
            "roll_audit_uri": "file:///data/futures/ES/roll_audit.json",
        },
    )

    assert manifest["asset_class"] == "futures"
    assert manifest["metadata"]["roll_mask_uri"].endswith("roll_mask.parquet")


def test_validate_market_csv_rejects_conflict_between_spec_and_kwargs(tmp_path):
    from kronos_ops.asset_metadata import AssetClass, InstrumentSpec
    from kronos_ops.data_contract import validate_market_csv

    csv_path = tmp_path / "conflict.csv"
    _write_prices(csv_path)

    spec = InstrumentSpec(
        instrument_id="EURUSD",
        asset_class=AssetClass.FOREX,
        calendar_id="forex_24x5",
        metadata={"base_currency": "EUR", "quote_currency": "USD", "pair": "EUR/USD"},
    )

    with pytest.raises(ValueError, match="conflict|already"):
        validate_market_csv(
            csv_path,
            expected_freq="h",
            instrument_spec=spec,
            asset_class="crypto",
        )
