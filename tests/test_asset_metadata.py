from __future__ import annotations

import json

import pytest


def test_asset_class_enum_includes_supported_classes():
    from kronos_ops.asset_metadata import AssetClass

    expected = {"forex", "crypto", "futures", "equity", "etf", "fixed_income", "other"}
    assert expected.issubset({member.value for member in AssetClass})
    assert AssetClass("forex") is AssetClass.FOREX
    assert AssetClass.FUTURES.value == "futures"


def test_asset_class_rejects_unknown_value():
    from kronos_ops.asset_metadata import AssetClass

    with pytest.raises(ValueError):
        AssetClass("equities")


def test_instrument_spec_requires_core_fields():
    from kronos_ops.asset_metadata import AssetClass, InstrumentSpec

    spec = InstrumentSpec(
        instrument_id="EURUSD",
        asset_class=AssetClass.FOREX,
        calendar_id="forex_24x5",
        metadata={
            "base_currency": "EUR",
            "quote_currency": "USD",
            "pair": "EUR/USD",
        },
    )

    assert spec.instrument_id == "EURUSD"
    assert spec.asset_class is AssetClass.FOREX
    assert spec.calendar_id == "forex_24x5"
    assert spec.metadata["pair"] == "EUR/USD"


def test_instrument_spec_blank_instrument_id_is_rejected():
    from kronos_ops.asset_metadata import AssetClass, InstrumentSpec

    with pytest.raises(ValueError, match="instrument_id"):
        InstrumentSpec(
            instrument_id="   ",
            asset_class=AssetClass.CRYPTO,
            calendar_id="crypto_24x7",
            metadata={"symbol": "BTCUSDT", "venue": "binance", "quote_currency": "USDT"},
        )


def test_instrument_spec_blank_calendar_id_is_rejected():
    from kronos_ops.asset_metadata import AssetClass, InstrumentSpec

    with pytest.raises(ValueError, match="calendar_id"):
        InstrumentSpec(
            instrument_id="BTCUSDT",
            asset_class=AssetClass.CRYPTO,
            calendar_id="",
            metadata={"symbol": "BTCUSDT", "venue": "binance", "quote_currency": "USDT"},
        )


def test_instrument_spec_accepts_string_asset_class():
    from kronos_ops.asset_metadata import AssetClass, InstrumentSpec

    spec = InstrumentSpec(
        instrument_id="BTCUSDT",
        asset_class="crypto",
        calendar_id="crypto_24x7",
        metadata={"symbol": "BTCUSDT", "venue": "binance", "quote_currency": "USDT"},
    )

    assert spec.asset_class is AssetClass.CRYPTO


def test_forex_requires_base_quote_pair_metadata():
    from kronos_ops.asset_metadata import AssetClass, InstrumentSpec, validate_instrument_metadata

    spec = InstrumentSpec(
        instrument_id="EURUSD",
        asset_class=AssetClass.FOREX,
        calendar_id="forex_24x5",
        metadata={"base_currency": "EUR"},
    )

    with pytest.raises(ValueError, match="quote_currency"):
        validate_instrument_metadata(spec)


def test_forex_passes_when_all_required_fields_present():
    from kronos_ops.asset_metadata import AssetClass, InstrumentSpec, validate_instrument_metadata

    spec = InstrumentSpec(
        instrument_id="EURUSD",
        asset_class=AssetClass.FOREX,
        calendar_id="forex_24x5",
        metadata={"base_currency": "EUR", "quote_currency": "USD", "pair": "EUR/USD"},
    )

    validate_instrument_metadata(spec)


def test_crypto_requires_symbol_venue_quote_currency():
    from kronos_ops.asset_metadata import AssetClass, InstrumentSpec, validate_instrument_metadata

    spec = InstrumentSpec(
        instrument_id="BTCUSDT",
        asset_class=AssetClass.CRYPTO,
        calendar_id="crypto_24x7",
        metadata={"symbol": "BTCUSDT"},
    )

    with pytest.raises(ValueError, match="venue"):
        validate_instrument_metadata(spec)


def test_futures_requires_roll_artifacts_and_contract_method():
    from kronos_ops.asset_metadata import AssetClass, InstrumentSpec, validate_instrument_metadata

    base_metadata = {
        "root_symbol": "ES",
        "tick_size": 0.25,
        "multiplier": 50,
        "roll_mask_uri": "file:///data/futures/ES/roll_mask.parquet",
        "roll_audit_uri": "file:///data/futures/ES/roll_audit.json",
    }

    no_contract_method = InstrumentSpec(
        instrument_id="ES_continuous",
        asset_class=AssetClass.FUTURES,
        calendar_id="cme_futures",
        metadata=dict(base_metadata),
    )
    with pytest.raises(ValueError, match="contract_id|continuous_series_method"):
        validate_instrument_metadata(no_contract_method)

    missing_roll_audit = InstrumentSpec(
        instrument_id="ESZ4",
        asset_class=AssetClass.FUTURES,
        calendar_id="cme_futures",
        metadata={**base_metadata, "contract_id": "ESZ4", "roll_audit_uri": ""},
    )
    with pytest.raises(ValueError, match="roll_audit_uri"):
        validate_instrument_metadata(missing_roll_audit)

    valid = InstrumentSpec(
        instrument_id="ES_continuous",
        asset_class=AssetClass.FUTURES,
        calendar_id="cme_futures",
        metadata={**base_metadata, "continuous_series_method": "calendar_roll"},
    )
    validate_instrument_metadata(valid)


def test_futures_tick_size_must_be_finite_positive_number():
    from kronos_ops.asset_metadata import AssetClass, InstrumentSpec, validate_instrument_metadata

    base_metadata = {
        "root_symbol": "ES",
        "multiplier": 50,
        "roll_mask_uri": "file:///data/futures/ES/roll_mask.parquet",
        "roll_audit_uri": "file:///data/futures/ES/roll_audit.json",
        "contract_id": "ESZ4",
    }

    for bad_tick in (0, -0.25, "0.25", float("inf"), float("nan"), True):
        spec = InstrumentSpec(
            instrument_id="ESZ4",
            asset_class=AssetClass.FUTURES,
            calendar_id="cme_futures",
            metadata={**base_metadata, "tick_size": bad_tick},
        )
        with pytest.raises(ValueError, match="tick_size"):
            validate_instrument_metadata(spec)


def test_futures_multiplier_must_be_finite_positive_number():
    from kronos_ops.asset_metadata import AssetClass, InstrumentSpec, validate_instrument_metadata

    base_metadata = {
        "root_symbol": "ES",
        "tick_size": 0.25,
        "roll_mask_uri": "file:///data/futures/ES/roll_mask.parquet",
        "roll_audit_uri": "file:///data/futures/ES/roll_audit.json",
        "contract_id": "ESZ4",
    }

    for bad_mult in (0, -50, "50", float("inf"), float("nan"), True):
        spec = InstrumentSpec(
            instrument_id="ESZ4",
            asset_class=AssetClass.FUTURES,
            calendar_id="cme_futures",
            metadata={**base_metadata, "multiplier": bad_mult},
        )
        with pytest.raises(ValueError, match="multiplier"):
            validate_instrument_metadata(spec)


def test_equity_requires_ticker_exchange_currency_corp_actions():
    from kronos_ops.asset_metadata import AssetClass, InstrumentSpec, validate_instrument_metadata

    missing_corp = InstrumentSpec(
        instrument_id="AAPL",
        asset_class=AssetClass.EQUITY,
        calendar_id="us_equities",
        metadata={"ticker": "AAPL", "exchange": "NASDAQ", "currency": "USD"},
    )
    with pytest.raises(ValueError, match="corporate_actions_uri"):
        validate_instrument_metadata(missing_corp)

    valid = InstrumentSpec(
        instrument_id="AAPL",
        asset_class=AssetClass.EQUITY,
        calendar_id="us_equities",
        metadata={
            "ticker": "AAPL",
            "exchange": "NASDAQ",
            "currency": "USD",
            "corporate_actions_uri": "file:///data/equity/AAPL/corp_actions.json",
        },
    )
    validate_instrument_metadata(valid)


def test_etf_uses_same_required_fields_as_equity():
    from kronos_ops.asset_metadata import AssetClass, InstrumentSpec, validate_instrument_metadata

    spec = InstrumentSpec(
        instrument_id="SPY",
        asset_class=AssetClass.ETF,
        calendar_id="us_equities",
        metadata={
            "ticker": "SPY",
            "exchange": "ARCA",
            "currency": "USD",
            "corporate_actions_uri": "file:///data/etf/SPY/corp_actions.json",
        },
    )
    validate_instrument_metadata(spec)


def test_other_asset_class_does_not_require_extra_metadata():
    from kronos_ops.asset_metadata import AssetClass, InstrumentSpec, validate_instrument_metadata

    spec = InstrumentSpec(
        instrument_id="custom-1",
        asset_class=AssetClass.OTHER,
        calendar_id="custom",
        metadata={},
    )
    validate_instrument_metadata(spec)


def test_instrument_spec_round_trip_serialization():
    from kronos_ops.asset_metadata import AssetClass, InstrumentSpec

    spec = InstrumentSpec(
        instrument_id="EURUSD",
        asset_class=AssetClass.FOREX,
        calendar_id="forex_24x5",
        metadata={"base_currency": "EUR", "quote_currency": "USD", "pair": "EUR/USD"},
    )

    payload = spec.to_dict()
    encoded = json.dumps(payload, sort_keys=True)
    decoded = json.loads(encoded)
    restored = InstrumentSpec.from_dict(decoded)

    assert restored == spec
    assert restored.asset_class is AssetClass.FOREX
