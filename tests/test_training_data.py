"""Managed dataset behavior: chronological isolation, immutable bytes, no fills."""
import json
import importlib

import pandas as pd
import pytest

from kronos_ops.qdm_dataset import publish_qdm_csv
from kronos_ops.training_data import curate_data, validate_settings, validate_source_contract, verify_data


def contract():
    return {"instrument": "XAUUSD", "market_type": "otc_spot", "feed": "fixture documented feed",
            "quote_convention": "bid", "price_unit": "USD per troy ounce", "timezone": "UTC",
            "bar_timestamp": "open", "bar_interval": "1min", "volume": "absent", "amount": "absent",
            "missing_feature_encoding": "zero_sentinel", "source": "test-owned source",
            "rights_reference": "test fixture", "evidence_reference": "test fixture contract"}


def settings(file_id="qdm/" + "a" * 32 + "/XAUUSD-M1.csv"):
    return {"source": "M1", "source_file_id": file_id, "timeframes": ["M5"], "mode": "lora",
            "epochs": 1, "batch_size": 2, "lookback": 16, "horizon": 2, "seed": 17,
            "train_end": "2024-01-01T03:00:00Z", "validation_end": "2024-01-01T05:00:00Z",
            "test_end": "2024-01-01T06:00:00Z"}


@pytest.mark.parametrize("change", [{"mode": "scratch"}, {"device": "cpu"}, {"epochs": True},
                                      {"lookback": 512, "horizon": 128}, {"train_end": "2024-01-01"},
                                      {"validation_end": "2023-01-01T00:00:00Z"}, {"predictor": "/tmp/model"},
                                      {"timeframe": "M5"}, {"timeframes": []}, {"timeframes": ["M5", "M5"]},
                                      {"windows_per_timeframe": 31}, {"evaluation_origins_per_timeframe": 257},
                                      {"lr_schedule": "cosine"}, {"lr_schedule": None},
                                      {"mode": "lora", "trainable_layers": 2}])
def test_training_settings_reject_unsafe_or_nonchronological_input(change):
    with pytest.raises(ValueError):
        validate_settings(dict(settings(), **change))


@pytest.mark.parametrize("name,values", [
    ("max_replays_per_window", [0, 5, True, 1.0]),
    ("validation_windows_per_timeframe", [0, 8193, True, 1.0]),
    ("validation_origins_per_timeframe", [0, 31, 1025, True, 1.0]),
    ("early_stopping_patience", [-1, 21, True, 1.0]),
    ("learning_rate", [0, 1e-8, 0.01, True, "0.001", float("nan"), float("inf")]),
    ("early_stopping_min_delta", [-0.1, 1.1, False, float("nan"), float("inf")]),
    ("max_validation_regression", [-0.1, 1.1, False, float("nan"), float("inf")]),
    ("evaluate_test", [0, 1, "false", None]),
    ("validation_interval_steps", [-1, 100001, True, 2.0]),
    ("trainable_layers", [-1, 65, True, 1.0]),
])
def test_development_settings_reject_wrong_types_and_out_of_bounds(name, values):
    for value in values:
        with pytest.raises(ValueError, match=name):
            validate_settings(dict(settings(), **{name: value}))


def test_development_defaults_and_inclusive_bounds():
    payload = settings()
    payload.pop("mode")
    chosen = validate_settings(payload)
    assert chosen["mode"] == "full"
    assert chosen["max_replays_per_window"] == 1
    assert chosen["validation_windows_per_timeframe"] == 2048
    assert chosen["validation_origins_per_timeframe"] == 256
    assert chosen["learning_rate"] == 1e-5
    assert chosen["lr_schedule"] == "onecycle"
    assert chosen["validation_interval_steps"] == 0 and chosen["trainable_layers"] == 0
    assert chosen["early_stopping_patience"] == 3
    assert chosen["early_stopping_min_delta"] == 0.0
    assert chosen["max_validation_regression"] == 0.05
    assert chosen["evaluate_test"] is False
    from kronos_ops.training_data import BOUNDS, FLOAT_BOUNDS
    for name in ("max_replays_per_window", "validation_windows_per_timeframe",
                 "validation_origins_per_timeframe", "early_stopping_patience",
                 "learning_rate", "early_stopping_min_delta", "max_validation_regression",
                 "validation_interval_steps", "trainable_layers"):
        for bound in {**BOUNDS, **FLOAT_BOUNDS}[name]:
            assert validate_settings(dict(payload, **{name: bound}))[name] == bound
    assert validate_settings(dict(payload, evaluate_test=True))["evaluate_test"] is True
    assert validate_settings(dict(payload, lr_schedule="constant"))["lr_schedule"] == "constant"
    assert validate_settings(dict(payload, mode="full", trainable_layers=2))["trainable_layers"] == 2


def test_source_evidence_is_required_and_volume_never_guessed():
    value = contract()
    del value["evidence_reference"]
    with pytest.raises(ValueError, match="evidence_reference"):
        validate_source_contract(value)
    value = dict(contract(), quote_convention="unknown")
    with pytest.raises(ValueError, match="quote_convention"):
        validate_source_contract(value)


def test_curation_excludes_incomplete_bins_and_physically_withholds_test_labels(tmp_path):
    data_dir, job_dir = tmp_path / "data", tmp_path / "private"
    data_dir.mkdir()
    job_dir.mkdir()
    source = tmp_path / "source.csv"
    stamps = pd.date_range("2024-01-01", periods=360, freq="min", tz="UTC")
    # A missing constituent must drop its entire five-minute bin, not fill it.
    source.write_text("Date,Time,Open,High,Low,Close,Volume\n" + "".join(
        f"{stamp.strftime('%Y.%m.%d')},{stamp.strftime('%H:%M')},2000,2002,1999,2001,0\n"
        for index, stamp in enumerate(stamps) if index != 17))
    summary = publish_qdm_csv(source, data_dir)
    chosen = validate_settings(settings(summary["file_id"]))
    with pytest.raises(ValueError, match="Configured source SHA-256"):
        curate_data(data_dir, job_dir, "a" * 32, chosen, dict(contract(), expected_sha256="0" * 64))
    with pytest.raises(ValueError, match="timestamp semantics"):
        curate_data(data_dir, job_dir, "a" * 32, chosen, dict(contract(), bar_timestamp="close"))
    assert not (data_dir / "training" / ("a" * 32)).exists()
    manifest = curate_data(data_dir, job_dir, "a" * 32, chosen, contract())
    assert manifest["schema_version"] == 3
    metadata = manifest["frames"]["M5"]
    assert metadata["excluded_bins"] == 1
    assert metadata["rows"] == 71
    bars = pd.read_csv(data_dir / metadata["file_id"])
    assert "volume" not in bars and "amount" not in bars
    assert "2024-01-01 00:20:00+00:00" not in bars.timestamps.tolist()
    fit = pd.read_csv(job_dir / metadata["fit_file"])
    assert pd.to_datetime(fit.timestamps, utc=True).max() <= pd.Timestamp(chosen["validation_end"])
    assert manifest["test_labels_used_for_training"] is False
    first_test = metadata["split_counts"]["train"] + metadata["split_counts"]["validation"]
    assert all(origin + 1 >= first_test for origin in metadata["evaluation_origins"])
    assert json.loads((job_dir / "data.json").read_text())["identity"] == manifest["identity"]
    verify_data(data_dir, job_dir, manifest)
    with (job_dir / metadata["fit_file"]).open("a") as stream:
        stream.write("tampered")
    with pytest.raises(ValueError, match="training partition"):
        verify_data(data_dir, job_dir, manifest)


def test_tick_minutes_preserve_equal_timestamp_order_and_exclude_boundary_minutes(tmp_path, monkeypatch):
    from kronos_ops import qdm_dataset
    from kronos_ops.training_data import _tick_minutes
    ticks = []
    for minute in range(6):
        stamp = f"2024-01-01T00:0{minute}:00.000+00:00"
        ticks.extend([{"timestamps": stamp, "bid": 2000., "ask": 2001.},
                      {"timestamps": stamp, "bid": 2002., "ask": 2003.}])
    identifier = "qdm-ticks/" + "a" * 32 + "/XAUUSD-tick.csv"
    monkeypatch.setattr(qdm_dataset, "get_qdm_tick_dataset",
                        lambda _root: {"file_id": identifier, "sha256": "b" * 64, "rows": len(ticks)})
    monkeypatch.setattr(qdm_dataset, "iter_qdm_ticks", lambda _root, _identifier: iter(ticks))
    with pytest.raises(ValueError, match="Configured source SHA-256"):
        _tick_minutes(tmp_path, identifier, dict(contract(), expected_sha256="0" * 64))
    frame, manifest = _tick_minutes(tmp_path, identifier, contract())
    assert len(frame) == 4
    assert frame.open.tolist() == [2000.] * 4
    assert frame.close.tolist() == [2002.] * 4
    assert frame.timestamps.iloc[0] == pd.Timestamp("2024-01-01T00:02:00Z")
    assert manifest["boundary_minutes_excluded"] == 2
    assert manifest["raw_tick_rows"] == 12
    assert (frame.volume == 0).all()


@pytest.mark.parametrize(("quote", "expected"), [
    ("bid", [[2000., 2003., 1999., 1999.], [2005., 2005., 2001., 2001.]]),
    ("ask", [[2002., 2006., 2002., 2006.], [2007., 2007., 2002., 2002.]]),
    ("mid", [[2001., 2003.5, 2001., 2002.5], [2006., 2006., 2001.5, 2001.5]]),
])
def test_native_tick_minutes_preserve_quotes_gaps_and_utc_rollover(tmp_path, quote, expected):
    from kronos_ops.qdm_ticks import publish_qdm_ticks
    from kronos_ops.training_data import _tick_minutes

    source = tmp_path / "ticks.csv"
    source.write_text(
        "timestamps,bid,ask\n"
        "2024-12-31T23:58:59.999+00:00,2000,2001\n"
        "2024-12-31T23:59:00.000+00:00,2000,2002\n"
        "2024-12-31T23:59:00.000+00:00,2003,2004\n"
        "2024-12-31T23:59:59.999+00:00,1999,2006\n"
        "2025-01-01T00:02:00.000+00:00,2005,2007\n"
        "2025-01-01T00:02:00.000+00:00,2001,2002\n"
        "2025-01-01T00:05:00.000+00:00,2010,2011\n")
    data_dir = tmp_path / "data"
    summary = publish_qdm_ticks(source, data_dir)
    frame, manifest = _tick_minutes(
        data_dir, summary["file_id"],
        dict(contract(), quote_convention=quote, expected_sha256=summary["sha256"]))

    assert frame[["open", "high", "low", "close"]].values.tolist() == expected
    assert frame.timestamps.tolist() == [
        pd.Timestamp("2025-01-01T00:00:00Z"), pd.Timestamp("2025-01-01T00:03:00Z")]
    assert str(frame.timestamps.dtype) == "datetime64[ns, UTC]"
    assert (frame[["volume", "amount"]] == 0.).all().all()
    assert manifest == {
        "sha256": summary["sha256"], "file_id": summary["file_id"],
        "raw_tick_rows": 7, "boundary_minutes_excluded": 2, "quote_policy": quote,
        "coverage_policy": "Only occupied interior minutes; no event-free minute filling. Capture gaps remain unknown.",
    }


@pytest.mark.parametrize(("change", "error"), [
    ({"timestamps": "2024-01-01T00:00:00.001+00:00"}, "nondecreasing"),
    ({"bid": float("nan")}, "invalid bid/ask"),
    ({"ask": float("inf")}, "invalid bid/ask"),
    ({"bid": 0.}, "invalid bid/ask"),
    ({"ask": 1999.}, "invalid bid/ask"),
])
def test_tick_minutes_keep_order_and_quote_guards(tmp_path, monkeypatch, change, error):
    from kronos_ops import qdm_dataset
    from kronos_ops.training_data import _tick_minutes

    first = {"timestamps": "2024-01-01T00:00:00.002+00:00", "bid": 2000., "ask": 2001.}
    ticks = [first, dict(first, **change)]
    identifier = "qdm-ticks/" + "a" * 32 + "/XAUUSD-tick.csv"
    monkeypatch.setattr(qdm_dataset, "get_qdm_tick_dataset",
                        lambda _root: {"file_id": identifier, "sha256": "b" * 64, "rows": len(ticks)})
    monkeypatch.setattr(qdm_dataset, "iter_qdm_ticks", lambda *_: iter(ticks))
    with pytest.raises(ValueError, match=error):
        _tick_minutes(tmp_path, identifier, contract())


def test_tick_minutes_propagate_iterator_final_validation(tmp_path, monkeypatch):
    from kronos_ops import qdm_dataset
    from kronos_ops.training_data import _tick_minutes

    identifier = "qdm-ticks/" + "a" * 32 + "/XAUUSD-tick.csv"
    monkeypatch.setattr(qdm_dataset, "get_qdm_tick_dataset",
                        lambda _root: {"file_id": identifier, "sha256": "b" * 64, "rows": 3})

    def ticks(*_):
        for minute in range(3):
            yield {"timestamps": f"2024-01-01T00:0{minute}:00.000+00:00",
                   "bid": 2000., "ask": 2001.}
        raise ValueError("Managed tick generation changed during read")

    monkeypatch.setattr(qdm_dataset, "iter_qdm_ticks", ticks)
    with pytest.raises(ValueError, match="generation changed"):
        _tick_minutes(tmp_path, identifier, contract())


@pytest.mark.parametrize("invalid", [["unexpected"], "unexpected", 1, True])
def test_invalid_source_contract_reports_not_ready_instead_of_crashing(tmp_path, monkeypatch, invalid):
    from kronos_ops.training_data import source_choices
    monkeypatch.setattr(importlib.import_module("kronos_ops.training_data"), "get_qdm_dataset", lambda _root: {
        "file_id": "qdm/" + "a" * 32 + "/XAUUSD-M1.csv", "rows": 100,
        "start_date": "2024-01-01T00:00:00Z", "end_date": "2024-01-01T01:39:00Z", "sha256": "b" * 64,
        "timestamp_semantics": "bar_open",
    })
    choices = source_choices(tmp_path, invalid)
    assert choices[0]["ready"] is False
    assert choices[0]["reasons"]
    assert choices[0]["quote_basis"] is None
