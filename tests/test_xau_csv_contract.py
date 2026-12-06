"""Synthetic input-contract tests, not XAUUSD market-data fixtures."""

import gzip
from hashlib import sha256
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from finetune_csv.config_loader import ConfigLoader, CustomFinetuneConfig
from finetune_csv.finetune_base_model import CustomKlineDataset, create_dataloaders
from finetune_csv.finetune_tokenizer import create_dataloaders as tokenizer_dataloaders
from finetune_csv.preprocessing import load_csv_frame, validate_data_contract


@pytest.fixture
def contract():
    return {
        "instrument": "XAUUSD", "market_type": "cfd", "feed": "project-generated synthetic test bars",
        "quote_convention": "mid", "price_unit": "synthetic price units",
        "timezone": "UTC", "bar_timestamp": "close", "bar_interval": "5min",
        "volume": "absent", "amount": "absent", "missing_feature_encoding": "zero_sentinel",
    }


@pytest.fixture
def bars(tmp_path):
    prices = np.arange(24, dtype=float) + 100
    frame = pd.DataFrame({
        "timestamps": pd.date_range("2024-01-01", periods=24, freq="5min"),
        "open": prices, "high": prices + 2, "low": prices - 2, "close": prices + 1,
    })
    path = tmp_path / "synthetic.csv"
    frame.to_csv(path, index=False)
    return path


def dataset(path, contract, **kwargs):
    return CustomKlineDataset(path, lookback_window=2, predict_window=1,
                              train_ratio=.5, val_ratio=.5, test_ratio=0,
                              data_contract=contract, **kwargs)


def test_ohlc_absence_is_explicit_and_bound_to_cohort(bars, contract):
    frame = load_csv_frame(bars, contract)
    assert frame.attrs["absent_features"] == ["volume", "amount"]
    assert frame.attrs["data_contract"] == contract
    quality = frame.attrs["validation_manifest"]["quality_report"]
    assert quality["closed_bar_status"] == quality["availability_status"] == "unknown"
    assert quality["calendar_status"] == "unknown"
    assert not frame[["volume", "amount"]].to_numpy().any()
    train = dataset(bars, contract)
    assert train.observed_feature_indices == [0, 1, 2, 3]
    values, stamps, excluded = train[0]
    assert values.shape == (4, 6)
    assert stamps.shape == (4, 5)
    assert not values[:, 4:].any()
    assert not excluded.any()
    other_contract = dict(contract, quote_convention="bid")
    other = dataset(bars, other_contract)
    assert train.source_digest == other.source_digest
    assert train.cohort_identity != other.cohort_identity


def test_declared_source_digest_rejects_valid_but_modified_prices(bars, contract):
    contract["expected_sha256"] = sha256(bars.read_bytes()).hexdigest()
    original = load_csv_frame(bars, contract)
    assert original.iloc[0]["high"] == 102
    modified = pd.read_csv(bars)
    modified.loc[0, "high"] = 103
    modified.to_csv(bars, index=False)
    with pytest.raises(ValueError, match="SHA-256 does not match"):
        load_csv_frame(bars, contract)
    with pytest.raises(ValueError, match="SHA-256 does not match"):
        dataset(bars, contract)


def test_no_implicit_missing_feature_or_false_observation(bars, contract):
    with pytest.raises(ValueError, match="declare its absence"):
        load_csv_frame(bars)
    frame = pd.read_csv(bars)
    frame["volume"] = 0
    frame.to_csv(bars, index=False)
    with pytest.raises(ValueError, match="declares it absent"):
        load_csv_frame(bars, contract)


def test_tick_counts_never_manufacture_amount(bars, contract):
    frame = pd.read_csv(bars)
    frame["volume"] = np.arange(len(frame), dtype=float) + 1
    frame.to_csv(bars, index=False)
    contract["volume"] = "tick_count"
    loaded = load_csv_frame(bars, contract)
    np.testing.assert_array_equal(loaded["volume"], frame["volume"])
    assert not loaded["amount"].any()
    assert loaded.attrs["absent_features"] == ["amount"]
    assert dataset(bars, contract).observed_feature_indices == [0, 1, 2, 3, 4]
    frame.loc[0, "volume"] = 1.5
    frame.to_csv(bars, index=False)
    with pytest.raises(ValueError, match="integer counts"):
        load_csv_frame(bars, contract)


@pytest.mark.parametrize("field,value,match", [
    ("feed", None, "feed"), ("quote_convention", "unknown", "quote_convention"),
    ("market_type", "futures", "not GC"), ("timezone", "unknown", "timezone"),
    ("bar_timestamp", "unknown", "bar_timestamp"), ("bar_interval", "0min", "positive"),
    ("volume", "real_volume", "volume_unit"), ("amount", "observed_turnover", "amount_unit"),
    ("missing_feature_encoding", None, "zero_sentinel"),
])
def test_contract_rejects_unknown_or_invented_semantics(contract, field, value, match):
    contract[field] = value
    with pytest.raises(ValueError, match=match):
        validate_data_contract(contract)


@pytest.mark.parametrize("mutation,match", [
    (lambda df: df.assign(close=np.inf), "finite"),
    (lambda df: df.assign(close=np.nan), "NaN"),
    (lambda df: df.assign(high=df["low"] - 1), "OHLC"),
    (lambda df: df.assign(open=0, high=0, low=0, close=0), "positive"),
    (lambda df: df.iloc[::-1], "strictly increasing"),
    (lambda df: df.assign(timestamps=df["timestamps"].iloc[0]), "duplicate"),
    (lambda df: df.assign(timestamps=None), "timestamps"),
])
def test_csv_fails_instead_of_silent_repair(bars, contract, mutation, match):
    mutation(pd.read_csv(bars)).to_csv(bars, index=False)
    with pytest.raises(ValueError, match=match):
        load_csv_frame(bars, contract)


def test_timezone_and_explicit_split_boundaries(bars, contract):
    contract["timezone"] = "Etc/GMT-3"
    train = dataset(bars, contract, split_mode="time", train_end_time="2024-01-01 00:55:00",
                    val_end_time="2024-01-01 01:55:00")
    val = dataset(bars, contract, data_type="val", split_mode="time",
                  train_end_time="2024-01-01 00:55:00", val_end_time="2024-01-01 01:55:00")
    assert len(train) == 9 and len(val) == 9 + val.context_rows
    assert str(train.timestamps.dt.tz) == "Etc/GMT-3"
    assert train.timestamps.max() < val.timestamps.iloc[val.context_rows:].min()


@pytest.mark.parametrize("factory", [create_dataloaders, tokenizer_dataloaders])
def test_training_loaders_enforce_complete_batch_boundaries(bars, contract, factory):
    config = SimpleNamespace(data_path=bars, lookback_window=2, predict_window=1, clip=5,
                             seed=42, train_ratio=.5, val_ratio=.5, test_ratio=0,
                             data_contract=contract, batch_size=2, num_workers=0)
    train_loader, _, _, _, _, _ = factory(config)
    values, _, _ = next(iter(train_loader))
    assert values.shape == (2, 4, 6)
    assert values[..., 4:].count_nonzero().item() == 0
    config.batch_size = 100
    with pytest.raises(ValueError, match="no complete batch"):
        factory(config)


def test_unresolved_environment_variable_is_actionable(tmp_path, monkeypatch):
    monkeypatch.delenv("KRONOS_XAUUSD_CSV", raising=False)
    path = tmp_path / "input.yaml"
    path.write_text('data:\n  data_path: "${KRONOS_XAUUSD_CSV}"\n')
    with pytest.raises(ValueError, match="Unresolved environment variable.*KRONOS_XAUUSD_CSV"):
        ConfigLoader(str(path))


def configured_yaml(tmp_path, bars, contract):
    local_model = tmp_path / "local-checkpoint"
    local_model.mkdir()
    config = {
        "data": {"data_path": str(bars), "contract": contract, "split_mode": "time",
                 "train_end_time": "2024-01-01 00:55:00", "val_end_time": "2024-01-01 01:55:00"},
        "model_paths": {"pretrained_tokenizer": str(local_model), "pretrained_predictor": str(local_model),
                        "base_save_path": str(tmp_path / "output"), "exp_name": "synthetic-contract-test"},
    }
    path = tmp_path / "xauusd.yaml"
    path.write_text(yaml.safe_dump(config))
    return path, config


@pytest.mark.parametrize("mutation,error,match", [
    (lambda cfg: cfg["data"].update(data_path="/missing/user-owned-xauusd.csv"), FileNotFoundError, "KRONOS_XAUUSD_CSV"),
    (lambda cfg: cfg["data"].update(train_end_time=None), ValueError, "explicit train_end_time"),
    (lambda cfg: cfg["data"].update(split_mode="ratio"), ValueError, "split_mode: time"),
    (lambda cfg: cfg["model_paths"].update(pretrained_predictor="unavailable/remote-model"), FileNotFoundError, "local checkpoint"),
])
def test_xau_configuration_blocks_incomplete_inputs(tmp_path, bars, contract, mutation, error, match):
    path, config = configured_yaml(tmp_path, bars, contract)
    mutation(config)
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(error, match=match):
        CustomFinetuneConfig(str(path))


@pytest.mark.parametrize("tokenizer_path", ["unavailable/remote-tokenizer", "not-yet-trained"])
def test_predictor_requires_local_tokenizer_at_stage_start(tmp_path, bars, contract, monkeypatch, tokenizer_path):
    from finetune_csv.finetune_base_model import main

    path, config = configured_yaml(tmp_path, bars, contract)
    config["model_paths"]["finetuned_tokenizer"] = tokenizer_path
    path.write_text(yaml.safe_dump(config))
    # Sequential training may configure the future tokenizer before it exists.
    configured = CustomFinetuneConfig(str(path))
    assert configured.finetuned_tokenizer_path == tokenizer_path
    monkeypatch.setattr(sys, "argv", ["finetune_base_model", "--config", str(path)])
    with pytest.raises(FileNotFoundError, match="finetuned_tokenizer.*existing local checkpoint"):
        main()


def test_observed_turnover_is_preserved_not_derived(bars, contract):
    frame = pd.read_csv(bars)
    frame["volume"] = np.arange(len(frame), dtype=float)
    frame["amount"] = np.arange(len(frame), dtype=float) * 3
    frame.to_csv(bars, index=False)
    contract.update(volume="real_volume", volume_unit="synthetic units",
                    amount="observed_turnover", amount_unit="synthetic currency")
    loaded = load_csv_frame(bars, contract)
    np.testing.assert_array_equal(loaded["amount"], frame["amount"])
    assert loaded.attrs["absent_features"] == []
    assert dataset(bars, contract).observed_feature_indices == list(range(6))


def test_offset_timestamps_use_declared_timezone(bars, contract):
    frame = pd.read_csv(bars)
    frame["timestamps"] = pd.to_datetime(frame["timestamps"]).dt.tz_localize("UTC")
    frame.to_csv(bars, index=False)
    contract["timezone"] = "Etc/GMT-3"
    loaded = load_csv_frame(bars, contract)
    assert loaded["timestamps"].iloc[0].hour == 3
    assert str(loaded["timestamps"].dt.tz) == "Etc/GMT-3"


def test_declared_cutoff_reuses_point_in_time_validator(bars, contract):
    contract["as_of"] = "2024-01-01T01:50:00+00:00"
    with pytest.raises(ValueError, match="closed-bar cutoff"):
        load_csv_frame(bars, contract)
    contract["as_of"] = "2024-01-01T02:00:00+00:00"
    quality = load_csv_frame(bars, contract).attrs["validation_manifest"]["quality_report"]
    assert quality["closed_bar_status"] == "verified"
    assert quality["availability_status"] == "unknown"


@pytest.mark.parametrize("compression", [None, "gzip"])
@pytest.mark.parametrize("swap_during_parse", [False, True])
def test_loaded_frame_and_provenance_share_a_snapshot(bars, contract, monkeypatch, swap_during_parse, compression):
    original = bars.read_bytes()
    expected = pd.read_csv(bars)
    replacement = expected.copy()
    replacement[["open", "high", "low", "close"]] += 1000
    if compression == "gzip":
        bars = bars.with_suffix(".csv.gz")
        original = gzip.compress(original)
        bars.write_bytes(original)
    replacement_bytes = replacement.to_csv(index=False).encode()
    if compression == "gzip":
        replacement_bytes = gzip.compress(replacement_bytes)
    read_csv = pd.read_csv

    def parse_with_concurrent_replacement(source, *args, **kwargs):
        if swap_during_parse:
            bars.write_bytes(replacement_bytes)
        try:
            return read_csv(source, *args, **kwargs)
        finally:
            bars.write_bytes(original)

    monkeypatch.setattr(pd, "read_csv", parse_with_concurrent_replacement)
    loaded = load_csv_frame(bars, contract)
    np.testing.assert_array_equal(loaded["close"], expected["close"])
    assert loaded.attrs["validation_manifest"]["sha256"] == sha256(original).hexdigest()


def test_generic_csv_preserves_input_calendar_clock(bars):
    frame = pd.read_csv(bars)
    frame["timestamps"] = pd.date_range("2024-01-01T00:00:00+03:00", periods=len(frame), freq="5min")
    frame["volume"] = 100.0
    frame["amount"] = 1000.0
    frame.to_csv(bars, index=False)
    loaded = load_csv_frame(bars)
    assert loaded["timestamps"].iloc[0].hour == 0
    assert loaded["timestamps"].iloc[0].day == 1
    training = CustomKlineDataset(bars, lookback_window=2, predict_window=1,
                                 train_ratio=.5, val_ratio=.5, test_ratio=0)
    assert training.data.iloc[0]["hour"] == 0
    assert training.data.iloc[0]["weekday"] == 0
