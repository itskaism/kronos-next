"""Offline synthetic capture tests; no provider requests or training are made."""
from copy import deepcopy
from hashlib import sha256
import json

import pandas as pd
import pytest

from finetune_csv.preprocessing import load_csv_frame, validate_data_contract
from kronos_ops.config_hash import hash_mapping
import kronos_ops.dukascopy_import as importer
from kronos_ops.dukascopy_import import import_dukascopy_capture
from kronos_ops.research_data import prepare_research_data


START = pd.Timestamp("2024-01-01T00:00:00Z")
AS_OF = "2024-01-02T00:00:00Z"


def _capture(rows=None, *, side="bid", timeframe="m1", instrument="xauusd", minutes=240):
    if rows is None:
        rows = [{"timestamp": int((START + pd.Timedelta(minutes=index)).timestamp() * 1000),
                 "open": 100 + index, "high": 102 + index, "low": 99 + index,
                 "close": 101 + index, "volume": 3} for index in range(minutes)]
    return {"schema_version": 1, "provider": "dukascopy", "package_version": "1.51.0",
            "source_revision": "33a6c6e3de97fab9904afc80a3a2fac8b46d8bfb",
            "runtime": {"node": "v22.synthetic-test", "package": "dukascopy-node"},
            "operation": "historical", "instrument": instrument, "timeframe": timeframe,
            "price_type": "both" if timeframe == "tick" else side,
            "request": {"instrument": instrument, "timeframe": timeframe, "priceType": side,
                        "dates": {"from": START.isoformat(), "to": (START + pd.Timedelta(minutes=minutes)).isoformat()},
                        "utcOffset": 0, "format": "json", "volumes": True, "volumeUnits": "units", "ignoreFlats": False},
            "rights_reference": "author-owned generated synthetic fixture; not provider authorization",
            "rights_status": "caller_declared_not_independently_verified",
            "captured_at": AS_OF, "synthetic": True, "rows": rows}


def _write(tmp_path, capture, name="capture.json"):
    path = tmp_path / name
    path.write_text(json.dumps(capture), encoding="utf-8")
    return path


def _import(tmp_path, capture=None, **kwargs):
    path = _write(tmp_path, _capture() if capture is None else capture)
    output = tmp_path / "imported"
    result = import_dukascopy_capture(path, output, as_of=AS_OF, **kwargs)
    data = json.loads((output / "data.json").read_text())
    return result, data, pd.read_csv(output / "bars.csv")


def test_xau_output_consumed_by_existing_research_and_csv_loaders(tmp_path):
    manifest, data, csv = _import(tmp_path)
    assert data["synthetic"] is True
    assert data["contract"]["instrument"] == "XAUUSD"
    assert data["contract"]["provider_instrument"] == "xauusd"
    assert data["contract"]["quote_convention"] == "bid"
    assert "volume" not in csv and "amount" not in csv
    loaded = load_csv_frame(data["path"], data["contract"])
    assert loaded.attrs["absent_features"] == ["volume", "amount"]
    assert loaded[["volume", "amount"]].eq(0).all().all()
    result = prepare_research_data(data["path"], data["contract"], ["M5", "M15", "H1", "H4"],
                                   as_of=data["as_of"], context={"rolling_window": 2})
    assert [len(result["frames"][key]) for key in ("M5", "M15", "H1", "H4")] == [48, 16, 4, 1]
    h4 = result["frames"]["H4"].iloc[0]
    assert (h4.open, h4.high, h4.low, h4.close) == (100, 341, 99, 340)
    assert manifest["quality"]["output_bars"] == 240
    assert manifest["coverage"]["calendar_completeness"] == "unknown"
    assert manifest["coverage"]["provider_history_completeness"] == "unknown"
    assert manifest["rights_reference"] == data["contract"]["rights_reference"]
    unsigned = dict(manifest)
    assert unsigned.pop("manifest_hash") == hash_mapping(unsigned)
    for name, metadata in manifest["files"].items():
        assert sha256((tmp_path / "imported" / name).read_bytes()).hexdigest() == metadata["sha256"]
    assert data["contract"]["expected_sha256"] == manifest["files"]["bars.csv"]["sha256"]
    assert manifest["sources"][0]["sha256"] == sha256((tmp_path / "capture.json").read_bytes()).hexdigest()
    assert manifest["sources"][0]["capture"]["request"]["volumeUnits"] == "units"
    assert manifest["sources"][0]["raw_quote_liquidity"]["volume"] == {
        "count": 240, "zero_count": 0, "minimum": 3, "maximum": 3}
    assert json.loads((tmp_path / "imported" / "import_manifest.json").read_text()) == manifest


@pytest.mark.parametrize("instrument", ["eurusd", "aaplususd", "jpnidxjpy", "provider.unknown/raw-id"])
def test_arbitrary_provider_identity_preserved_without_enabling_xau_training(tmp_path, instrument):
    manifest, data, _ = _import(tmp_path, _capture(instrument=instrument, minutes=2))
    assert manifest["instrument"] == data["contract"]["instrument"] == instrument
    assert data["contract"]["provider_instrument"] == instrument
    assert data["contract"]["market_type"] == "provider_defined"
    with pytest.raises(ValueError, match="requires instrument XAUUSD"):
        validate_data_contract(data["contract"])


def _paired(tmp_path, *, minutes=3):
    bid = _capture(minutes=minutes)
    ask = _capture(side="ask", minutes=minutes)
    for row in ask["rows"]:
        for key in ("open", "high", "low", "close"):
            row[key] += 2
    return bid, ask


@pytest.mark.parametrize("basis", ["bid", "ask"])
def test_exact_paired_candles_preserve_both_sides_and_selected_ohlc(tmp_path, basis):
    bid, ask = _paired(tmp_path)
    ask_path = _write(tmp_path, ask, "ask.json")
    manifest, data, bars = _import(tmp_path, bid, paired_capture_path=ask_path, price_basis=basis)
    assert len(manifest["sources"]) == 2
    assert data["contract"]["quote_convention"] == basis
    for key in ("open", "high", "low", "close"):
        assert bars[key].equals(bars[f"{basis}_{key}"])
        assert bars[f"ask_{key}"].equals(bars[f"bid_{key}"] + 2)
    assert len(bars.columns) == 13


@pytest.mark.parametrize("mutation,match", [
    ("timestamp", "align exactly"), ("window", "window mismatch"),
    ("instrument", "instrument mismatch"), ("same_side", "opposite"),
    ("crossed", "crossed"), ("synthetic", "synthetic mismatch"),
])
def test_paired_negative_controls_leave_output_absent(tmp_path, mutation, match):
    bid, ask = _paired(tmp_path)
    if mutation == "timestamp":
        ask["rows"].pop()
    elif mutation == "window":
        ask["request"]["dates"]["to"] = "2024-01-01T00:04:00Z"
    elif mutation == "instrument":
        ask["instrument"] = ask["request"]["instrument"] = "eurusd"
    elif mutation == "same_side":
        ask["price_type"] = ask["request"]["priceType"] = "bid"
    elif mutation == "crossed":
        for key in ("open", "high", "low", "close"):
            ask["rows"][0][key] -= 10
    else:
        ask["synthetic"] = False
    bid_path, ask_path = _write(tmp_path, bid), _write(tmp_path, ask, "ask.json")
    original = {path: path.read_bytes() for path in (bid_path, ask_path)}
    with pytest.raises(ValueError, match=match):
        import_dukascopy_capture(bid_path, tmp_path / "output", as_of=AS_OF, paired_capture_path=ask_path)
    assert not (tmp_path / "output").exists()
    assert all(path.read_bytes() == content for path, content in original.items())


def test_candle_mid_is_rejected_even_with_exact_paired_quotes(tmp_path):
    bid, ask = _paired(tmp_path)
    with pytest.raises(ValueError, match="synchronous tick"):
        _import(tmp_path, bid, paired_capture_path=_write(tmp_path, ask, "ask.json"), price_basis="mid")
    assert not (tmp_path / "imported").exists()


def _tick(seconds, bid, ask, *, bid_volume=1, ask_volume=2):
    return {"timestamp": int((START + pd.Timedelta(seconds=seconds)).timestamp() * 1000),
            "bidPrice": bid, "askPrice": ask, "bidVolume": bid_volume, "askVolume": ask_volume}


@pytest.mark.parametrize("basis,expected", [("mid", (20, 21, 20, 21)),
                                            ("bid", (10, 20, 10, 20)),
                                            ("ask", (30, 30, 21, 22))])
def test_synchronous_tick_aggregation_preserves_equal_timestamp_order_and_true_mid(tmp_path, basis, expected):
    ticks = [_tick(0, 10, 30), _tick(0, 19, 21), _tick(30, 20, 22), _tick(120, 50, 52)]
    manifest, data, bars = _import(tmp_path, _capture(ticks, timeframe="tick", minutes=3), price_basis=basis)
    assert tuple(bars.iloc[0][list(("open", "high", "low", "close"))]) == expected
    assert tuple(bars.iloc[0][[f"bid_{key}" for key in ("open", "high", "low", "close")]]) == (10, 20, 10, 20)
    assert tuple(bars.iloc[0][[f"ask_{key}" for key in ("open", "high", "low", "close")]]) == (30, 30, 21, 22)
    assert len(bars) == 2
    assert manifest["quality"]["gap_intervals"] == 1
    assert manifest["coverage"]["intrabar_tick_completeness"] == "unknown"
    assert data["contract"]["volume"] == data["contract"]["amount"] == "absent"
    if basis == "mid":
        assert bars.high.iloc[0] != (bars.bid_high.iloc[0] + bars.ask_high.iloc[0]) / 2


def test_tick_interval_partial_request_and_zero_liquidity_counts(tmp_path):
    capture = _capture([_tick(0, 10, 12), _tick(30, 11, 13), _tick(60, 12, 14),
                        _tick(120, 13, 15, bid_volume=0), _tick(150, 14, 16),
                        _tick(240, 15, 17)], timeframe="tick", minutes=5)
    capture["request"]["dates"]["from"] = "2024-01-01T00:00:20Z"
    manifest, _, bars = _import(tmp_path, capture, tick_bar_interval="2min")
    quality = manifest["quality"]
    assert quality["dropped_out_of_request"] == 1
    assert quality["dropped_partial_or_unclosed"] == 3
    assert quality["dropped_zero_volume"] == 1
    assert len(bars) == 1 and pd.Timestamp(bars.timestamps.iloc[0]) == START + pd.Timedelta(minutes=2)


def test_zero_volume_gaps_unclosed_and_out_of_request_candles_are_counted_not_filled(tmp_path):
    capture = _capture(minutes=8)
    capture["request"]["dates"]["from"] = "2024-01-01T00:01:30Z"
    capture["request"]["dates"]["to"] = "2024-01-01T00:06:30Z"
    capture["rows"][3]["volume"] = 0
    capture["rows"].pop(4)
    manifest, _, bars = _import(tmp_path, capture)
    assert pd.to_datetime(bars.timestamps, utc=True).tolist() == [START + pd.Timedelta(minutes=index) for index in (2, 5)]
    assert manifest["quality"]["dropped_out_of_request"] == 3
    assert manifest["quality"]["dropped_partial_or_unclosed"] == 1
    assert manifest["quality"]["dropped_zero_volume"] == 1
    assert manifest["quality"]["gap_intervals"] == 2
    assert manifest["sources"][0]["raw_quote_liquidity"]["volume"]["zero_count"] == 1


def test_as_of_and_capture_time_bound_closed_bars(tmp_path):
    capture = _capture(minutes=4)
    capture["captured_at"] = "2024-01-01T00:02:30Z"
    manifest, _, bars = _import(tmp_path, capture)
    assert len(bars) == 2
    assert manifest["quality"]["dropped_partial_or_unclosed"] == 2
    path = _write(tmp_path, _capture(minutes=4), "later.json")
    result = import_dukascopy_capture(path, tmp_path / "earlier", as_of="2024-01-01T00:01:30Z")
    assert result["quality"]["output_bars"] == 1


@pytest.mark.parametrize("mutation,match", [
    ("empty", "empty capture"), ("all_zero", "no usable closed"),
    ("unordered", "ordered"), ("duplicate", "ordered"), ("off_grid", "UTC minute grid"),
    ("nonfinite", "non-finite"), ("negative", "positive"), ("bad_ohlc", "inconsistent"),
    ("missing_volume", "malformed"), ("extra_field", "ambiguous"), ("bool_price", "numeric"),
    ("zero_offset", "utcOffset"), ("volume_units", "volumeUnits"), ("flat_filter", "ignoreFlats"),
    ("missing_rights", "rights_reference"), ("naive", "timezone-aware"),
    ("unsupported", "native m1 or tick"), ("wrong_side", "price_basis"),
])
def test_malformed_or_ambiguous_captures_fail_before_any_writes(tmp_path, mutation, match):
    capture = _capture(minutes=3)
    if mutation == "empty":
        capture["rows"] = []
    elif mutation == "all_zero":
        for row in capture["rows"]:
            row["volume"] = 0
    elif mutation == "unordered":
        capture["rows"].reverse()
    elif mutation == "duplicate":
        capture["rows"][1] = deepcopy(capture["rows"][0])
    elif mutation == "off_grid":
        capture["rows"][0]["timestamp"] += 1
    elif mutation == "nonfinite":
        capture["rows"][0]["open"] = float("nan")
    elif mutation == "negative":
        capture["rows"][0]["low"] = -1
    elif mutation == "bad_ohlc":
        capture["rows"][0]["high"] = 1
    elif mutation == "missing_volume":
        del capture["rows"][0]["volume"]
    elif mutation == "extra_field":
        capture["rows"][0]["amount"] = 1
    elif mutation == "bool_price":
        capture["rows"][0]["open"] = True
    elif mutation == "zero_offset":
        capture["request"]["utcOffset"] = 1
    elif mutation == "volume_units":
        capture["request"]["volumeUnits"] = "millions"
    elif mutation == "flat_filter":
        capture["request"]["ignoreFlats"] = True
    elif mutation == "missing_rights":
        capture["rights_reference"] = ""
    elif mutation == "naive":
        capture["request"]["dates"]["from"] = "2024-01-01T00:00:00"
    elif mutation == "unsupported":
        capture["timeframe"] = capture["request"]["timeframe"] = "h1"
    elif mutation == "wrong_side":
        capture["price_type"] = capture["request"]["priceType"] = "ask"
    path = _write(tmp_path, capture)
    original = path.read_bytes()
    with pytest.raises(ValueError, match=match):
        import_dukascopy_capture(path, tmp_path / "output", as_of=AS_OF)
    assert path.read_bytes() == original
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("mutation,match", [("crossed", "crossed"), ("unordered", "ordered"),
                                           ("zero", "positive"), ("nonfinite", "non-finite")])
def test_tick_negative_controls(tmp_path, mutation, match):
    ticks = [_tick(0, 10, 11), _tick(30, 11, 12)]
    if mutation == "crossed":
        ticks[0]["bidPrice"] = 12
    elif mutation == "unordered":
        ticks.reverse()
    elif mutation == "zero":
        ticks[0]["askPrice"] = 0
    else:
        ticks[0]["askVolume"] = float("inf")
    with pytest.raises(ValueError, match=match):
        _import(tmp_path, _capture(ticks, timeframe="tick", minutes=1))
    assert not (tmp_path / "imported").exists()


def test_duplicate_json_keys_rejected(tmp_path):
    path = tmp_path / "capture.json"
    path.write_text('{"schema_version":1,"schema_version":1}')
    with pytest.raises(ValueError, match="duplicate key"):
        import_dukascopy_capture(path, tmp_path / "output", as_of=AS_OF)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("ancestor", [False, True])
def test_symlink_inputs_are_rejected_without_writing(tmp_path, ancestor):
    real = tmp_path / "real"
    real.mkdir()
    path = _write(real, _capture(minutes=1))
    link = tmp_path / "link"
    link.symlink_to(real if ancestor else path, target_is_directory=ancestor)
    source = link / path.name if ancestor else link
    with pytest.raises(OSError):
        import_dukascopy_capture(source, tmp_path / "output", as_of=AS_OF)
    assert not (tmp_path / "output").exists()
    assert path.exists()


def test_paired_symlink_rejected(tmp_path):
    bid, ask = _paired(tmp_path)
    ask_path = _write(tmp_path, ask, "ask.json")
    link = tmp_path / "ask-link.json"
    link.symlink_to(ask_path)
    with pytest.raises(OSError):
        _import(tmp_path, bid, paired_capture_path=link)
    assert not (tmp_path / "imported").exists()


@pytest.mark.parametrize("symlink", [False, True])
def test_existing_or_symlink_output_remains_untouched(tmp_path, symlink):
    path = _write(tmp_path, _capture(minutes=1))
    existing = tmp_path / "existing"
    existing.mkdir()
    sentinel = existing / "keep"
    sentinel.write_text("do not touch")
    output = existing
    if symlink:
        output = tmp_path / "link"
        output.symlink_to(existing, target_is_directory=True)
    with pytest.raises(OSError):
        import_dukascopy_capture(path, output, as_of=AS_OF)
    assert list(existing.iterdir()) == [sentinel]
    assert sentinel.read_text() == "do not touch"


def test_publication_failure_rolls_back_owned_files_and_new_ancestors(tmp_path, monkeypatch):
    path = _write(tmp_path, _capture(minutes=1))
    original = path.read_bytes()
    actual_create = importer.atomic_create_text
    calls = 0

    def fail_second(target, text):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected publication failure")
        return actual_create(target, text)

    monkeypatch.setattr(importer, "atomic_create_text", fail_second)
    with pytest.raises(OSError, match="injected publication"):
        import_dukascopy_capture(path, tmp_path / "new" / "output", as_of=AS_OF)
    assert not (tmp_path / "new").exists()
    assert path.read_bytes() == original


def test_output_directory_creation_race_compensates_only_owned_file(tmp_path, monkeypatch):
    path = _write(tmp_path, _capture(minutes=1))
    output = tmp_path / "output"
    actual_create = importer.atomic_create_text

    def raced_create(target, text):
        output.mkdir()
        (output / "foreign").write_text("preserve")
        return actual_create(target, text)

    monkeypatch.setattr(importer, "atomic_create_text", raced_create)
    with pytest.raises(FileExistsError, match="appeared during publication"):
        import_dukascopy_capture(path, output, as_of=AS_OF)
    assert [entry.name for entry in output.iterdir()] == ["foreign"]
    assert (output / "foreign").read_text() == "preserve"
