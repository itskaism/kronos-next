"""Synthetic declarations exercise the shared CSV path without market-quality claims."""
import copy

import numpy as np
import pandas as pd
import pytest

from finetune_csv.finetune_base_model import CustomKlineDataset
from finetune_csv.preprocessing import load_csv_frame, validate_data_contract


SPECS = [
    ("EURUSD", "forex", "otc_spot", {"base_currency": "EUR", "quote_currency": "USD", "pair": "EURUSD"}),
    ("BTCUSDT", "crypto", "spot", {"symbol": "BTCUSDT", "venue": "synthetic", "quote_currency": "USDT"}),
    ("ES-test", "futures", "futures", {"root_symbol": "ES", "tick_size": .25, "multiplier": 50.,
        "roll_mask_uri": "synthetic:roll-mask", "roll_audit_uri": "synthetic:roll-audit", "contract_id": "test"}),
    ("ABC", "equity", "cash", {"ticker": "ABC", "exchange": "synthetic", "currency": "USD",
        "corporate_actions_uri": "synthetic:actions", "price_adjustment": "raw"}),
    ("ETF-test", "etf", "cash", {"ticker": "ETF-test", "exchange": "synthetic", "currency": "USD",
        "corporate_actions_uri": "synthetic:actions", "price_adjustment": "split_adjusted"}),
]


def contract_for(spec):
    symbol, asset, market, metadata = spec
    return {"schema_version": 2, "instrument": symbol, "market_type": market,
            "instrument_spec": {"instrument_id": symbol, "asset_class": asset,
                                "calendar_id": "synthetic-only", "metadata": copy.deepcopy(metadata)},
            "feed": "project-generated synthetic test data", "price_unit": "synthetic units",
            "price_domain": "strictly_positive", "quote_convention": "mid" if asset == "forex" else "trade",
            "timezone": "UTC", "bar_timestamp": "close", "bar_interval": "5min",
            "volume": "absent", "amount": "absent", "missing_feature_encoding": "zero_sentinel"}


@pytest.fixture
def bars(tmp_path):
    price = np.arange(24, dtype=float) + 100
    frame = pd.DataFrame({"timestamps": pd.date_range("2024-01-01", periods=24, freq="5min", tz="UTC"),
                          "open": price, "high": price + 2, "low": price - 2, "close": price + 1})
    path = tmp_path / "synthetic.csv"
    frame.to_csv(path, index=False)
    return path


@pytest.mark.parametrize("spec", SPECS)
def test_multiasset_csv_reaches_real_training_windows_with_explicit_sentinels(bars, spec):
    contract = contract_for(spec)
    frame = load_csv_frame(bars, contract)
    assert frame.attrs["instrument_spec"] == contract["instrument_spec"]
    assert frame.attrs["absent_features"] == ["volume", "amount"]
    dataset = CustomKlineDataset(bars, data_contract=contract, lookback_window=2, predict_window=1,
                                train_ratio=.5, val_ratio=.5, test_ratio=0)
    values, _, _ = dataset[0]
    assert values.shape == (4, 6)
    assert not values[:, 4:].any()
    changed = copy.deepcopy(contract)
    changed["instrument_spec"]["calendar_id"] = "another-declared-calendar"
    other = CustomKlineDataset(bars, data_contract=changed, lookback_window=2, predict_window=1,
                              train_ratio=.5, val_ratio=.5, test_ratio=0)
    assert other.source_digest == dataset.source_digest
    assert other.cohort_identity != dataset.cohort_identity


@pytest.mark.parametrize("mutate,match", [
    (lambda c: c.update(schema_version=True), "schema_version"),
    (lambda c: c.update(schema_version=1), "schema_version: 2"),
    (lambda c: c["instrument_spec"].update(instrument_id="wrong"), "must match"),
    (lambda c: c["instrument_spec"].update(calendar_id=None), "calendar_id"),
    (lambda c: c["instrument_spec"]["metadata"].pop("venue"), "required metadata"),
    (lambda c: c.update(price_domain="signed"), "signed-price"),
    (lambda c: c.update(market_type="futures"), "market_type"),
    (lambda c: c.update(quote_convention="guess"), "quote_convention"),
    (lambda c: c.update(market_type="perpetual"), "settlement_currency"),
    (lambda c: c.update(amount="observed_turnover"), "amount_unit"),
])
def test_generic_contract_rejects_ambiguous_or_inconsistent_semantics(mutate, match):
    contract = contract_for(SPECS[1])
    mutate(contract)
    with pytest.raises(ValueError, match=match):
        validate_data_contract(contract)


def test_futures_roll_and_equity_adjustment_declarations_are_required():
    futures = contract_for(SPECS[2])
    futures["instrument_spec"]["metadata"]["continuous_series_method"] = "back_adjusted"
    with pytest.raises(ValueError, match="exactly one"):
        validate_data_contract(futures)
    equity = contract_for(SPECS[3])
    equity["instrument_spec"]["metadata"].pop("price_adjustment")
    with pytest.raises(ValueError, match="price_adjustment"):
        validate_data_contract(equity)


def test_legacy_contract_is_not_silently_generalized():
    legacy = contract_for(SPECS[0])
    legacy.pop("schema_version")
    legacy.pop("instrument_spec")
    with pytest.raises(ValueError, match="requires instrument XAUUSD"):
        validate_data_contract(legacy)
