"""Convert bounded Dukascopy captures without filling gaps or inventing volume.

Only native m1 candles and synchronous ticks are admitted. The emitted data.json
is a study data object, not permission to train arbitrary instruments. Provider
quote liquidity remains source evidence, never a traded-volume model feature.
"""
from __future__ import annotations

import csv
from hashlib import sha256
import io
import math
import os
from pathlib import Path

import pandas as pd

from .config_hash import hash_mapping
from .local_io import (
    CrossResourceRollbackError, atomic_create_text, parse_json_strict,
    read_regular_bytes_nofollow, release_created_files, rollback_created_files,
    serialize_json_strict, snapshot_directory_nofollow,
)

__all__ = ["import_dukascopy_capture"]
_OHLC = ("open", "high", "low", "close")
_REVISION = "33a6c6e3de97fab9904afc80a3a2fac8b46d8bfb"
_RIGHTS_STATUS = "caller_declared_not_independently_verified"
_FLOAT32_MAX = 3.4028234663852886e38


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _clock(value, label):
    _require(isinstance(value, str) and bool(value.strip()), f"{label} requires a timezone-aware ISO timestamp")
    try:
        timestamp = pd.Timestamp(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid {label} timestamp") from exc
    _require(not pd.isna(timestamp) and timestamp.tzinfo is not None,
             f"{label} requires a timezone-aware timestamp")
    timestamp = timestamp.tz_convert("UTC")
    # Force nanosecond-range validation before any output can be written.
    timestamp.value
    return timestamp


def _number(value, label, *, price=False):
    _require(type(value) in (int, float), f"{label} must be numeric")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    _require(finite and (0 < value <= _FLOAT32_MAX if price else value >= 0),
             f"{label} must be finite and {'positive and fit float32' if price else 'nonnegative'}")
    return value


def _timestamp(value):
    _require(type(value) is int and value >= 0, "row timestamp must be nonnegative integer epoch milliseconds")
    try:
        result = pd.Timestamp(value, unit="ms", tz="UTC")
        result.value
        return result
    except (ValueError, OverflowError) as exc:
        raise ValueError("row timestamp is outside supported range") from exc


def _capture(path):
    path = Path(os.path.abspath(Path(path).expanduser()))
    payload = read_regular_bytes_nofollow(path)
    if payload is None:
        raise FileNotFoundError(path)
    capture = parse_json_strict(payload.decode("utf-8"), label="Dukascopy capture")
    _require(isinstance(capture, dict), "capture must be an object")
    _require(type(capture.get("schema_version")) is int and capture["schema_version"] == 1,
             "unsupported capture schema_version")
    _require(capture.get("provider") == "dukascopy" and capture.get("package_version") == "1.51.0"
             and capture.get("source_revision") == _REVISION, "unsupported capture provider/package/revision")
    _require(capture.get("operation") in ("historical", "realtime"), "invalid capture operation")
    _require(type(capture.get("synthetic")) is bool, "capture must declare synthetic explicitly")
    _require(isinstance(capture.get("runtime"), dict) and bool(capture["runtime"]), "capture runtime identity required")
    instrument = capture.get("instrument")
    _require(isinstance(instrument, str) and bool(instrument.strip()) and instrument == instrument.strip(),
             "exact provider instrument identity required")
    _require(isinstance(capture.get("rights_reference"), str) and bool(capture["rights_reference"].strip())
             and capture.get("rights_status") == _RIGHTS_STATUS, "caller-declared rights_reference and rights_status required")
    timeframe = capture.get("timeframe")
    _require(timeframe in ("m1", "tick"),
             "import supports native m1 or tick only; recapture m1/tick because aggregated candles cannot establish constituent completeness")
    price_type = capture.get("price_type")
    _require(price_type in (("both",) if timeframe == "tick" else ("bid", "ask")), "capture price_type conflicts with timeframe")
    request = capture.get("request")
    _require(isinstance(request, dict), "capture effective request required")
    _require(request.get("instrument") == instrument and request.get("timeframe") == timeframe,
             "request instrument/timeframe does not match capture")
    _require(request.get("priceType") in ("bid", "ask") and
             (timeframe == "tick" or request["priceType"] == price_type), "request priceType does not match capture")
    dates = request.get("dates")
    _require(isinstance(dates, dict) and set(dates) == {"from", "to"}, "bounded request dates required")
    start, end = (_clock(dates[key], f"request dates.{key}") for key in ("from", "to"))
    _require(start < end, "request dates.from must precede dates.to")
    for key, expected in (("format", "json"), ("volumes", True), ("volumeUnits", "units"), ("ignoreFlats", False), ("utcOffset", 0)):
        _require(key in request and type(request[key]) is type(expected) and request[key] == expected,
                 f"effective request must declare {key}={expected!r}")
    captured_at = _clock(capture.get("captured_at"), "captured_at")
    rows = capture.get("rows")
    _require(isinstance(rows, list) and bool(rows), "empty capture: no usable history to import")
    previous = None
    liquidity = {key: {"count": 0, "zero_count": 0, "minimum": None, "maximum": None}
                 for key in (("bidVolume", "askVolume") if timeframe == "tick" else ("volume",))}
    for row in rows:
        _require(isinstance(row, dict), "each row must be an object")
        expected_keys = ({"timestamp", "bidPrice", "askPrice", "bidVolume", "askVolume"}
                         if timeframe == "tick" else {"timestamp", *_OHLC, "volume"})
        _require(set(row) == expected_keys, "malformed or ambiguous row fields")
        clock = _timestamp(row["timestamp"])
        _require(previous is None or (clock >= previous if timeframe == "tick" else clock > previous),
                 "source timestamps must be ordered; candle duplicates are ambiguous")
        previous = clock
        if timeframe == "m1":
            _require(clock.value % pd.Timedelta("1min").value == 0, "m1 timestamps must align to UTC minute grid")
            for key in _OHLC:
                _number(row[key], key, price=True)
            _require(row["low"] <= min(row["open"], row["close"]) <= max(row["open"], row["close"]) <= row["high"],
                     "inconsistent candle OHLC")
        else:
            bid = _number(row["bidPrice"], "bidPrice", price=True)
            ask = _number(row["askPrice"], "askPrice", price=True)
            _require(bid <= ask, "crossed tick bid/ask prices")
        for key, stats in liquidity.items():
            value = _number(row[key], key)
            stats["count"] += 1
            stats["zero_count"] += int(value == 0)
            stats["minimum"] = value if stats["minimum"] is None else min(value, stats["minimum"])
            stats["maximum"] = value if stats["maximum"] is None else max(value, stats["maximum"])
    source = {"path": str(path), "sha256": sha256(payload).hexdigest(),
              "capture": {key: value for key, value in capture.items() if key != "rows"},
              "row_count": len(rows), "raw_quote_liquidity": liquidity}
    return capture, source, start, end, captured_at


def _ohlc(values):
    return dict(zip(_OHLC, (values[0], max(values), min(values), values[-1])))


def _json(value):
    return serialize_json_strict(value, indent=2, sort_keys=True) + "\n"


def import_dukascopy_capture(capture_path, output_dir, *, as_of,
                             paired_capture_path=None, price_basis="bid", tick_bar_interval="1min"):
    """Write bars.csv, study data.json and hashed provenance to an absent directory.

    Validation finishes before publication. Failed publication compensates only
    owned files/inodes. Zero-liquidity observations are excluded conservatively;
    time gaps do not assert a trading calendar or complete provider coverage.
    """
    _require(price_basis in ("bid", "ask", "mid"), "price_basis must be bid, ask, or mid")
    as_of_time = _clock(as_of, "as_of")
    capture, source, start, end, captured_at = _capture(capture_path)
    sources = [source]
    cutoff = min(as_of_time, end, captured_at)
    paired = None
    if paired_capture_path is not None:
        _require(capture["timeframe"] == "m1", "paired captures apply only to m1 bid/ask candles")
        paired, paired_source, other_start, other_end, other_captured = _capture(paired_capture_path)
        for key in ("instrument", "timeframe", "operation", "synthetic", "rights_reference", "rights_status"):
            _require(paired[key] == capture[key], f"paired capture {key} mismatch")
        _require({capture["price_type"], paired["price_type"]} == {"bid", "ask"}, "paired captures require opposite bid/ask sides")
        _require(start == other_start and end == other_end, "paired capture request window mismatch")
        _require([row["timestamp"] for row in capture["rows"]] == [row["timestamp"] for row in paired["rows"]],
                 "paired bid/ask timestamps must align exactly")
        sources.append(paired_source)
        cutoff = min(cutoff, other_captured)
    if capture["timeframe"] == "m1":
        _require(price_basis != "mid", "mid candle extrema are ambiguous; use synchronous tick capture for true mid OHLC")
        _require(paired is not None or capture["price_type"] == price_basis,
                 "price_basis requires a capture of that quote side")
        interval = pd.Timedelta("1min")
    else:
        try:
            interval = pd.Timedelta(tick_bar_interval)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("tick_bar_interval must be a positive fixed duration") from exc
        _require(not pd.isna(interval) and interval > pd.Timedelta(0) and interval.value % 1_000_000 == 0,
                 "tick_bar_interval must be positive whole milliseconds")
    quality = {"source_rows": len(capture["rows"]), "dropped_out_of_request": 0,
               "dropped_partial_or_unclosed": 0, "dropped_zero_volume": 0,
               "gap_intervals": 0, "gap_ranges": [], "output_bars": 0,
               "count_unit": "ticks" if capture["timeframe"] == "tick" else "aligned_candles"}
    records = []
    tick_groups = {}
    for index, row in enumerate(capture["rows"]):
        clock = _timestamp(row["timestamp"])
        opening = clock.floor(interval)
        closing = opening + interval
        sides = {capture["price_type"]: row}
        if paired is not None:
            sides[paired["price_type"]] = paired["rows"][index]
            _require(all(sides["bid"][key] <= sides["ask"][key] for key in _OHLC),
                     "crossed paired bid/ask OHLC")
        if not start <= clock < end:
            quality["dropped_out_of_request"] += 1
            continue
        if opening < start or closing > cutoff:
            quality["dropped_partial_or_unclosed"] += 1
            continue
        zero = (row["bidVolume"] == 0 or row["askVolume"] == 0 if capture["timeframe"] == "tick"
                else any(side["volume"] == 0 for side in sides.values()))
        if zero:
            quality["dropped_zero_volume"] += 1
            continue
        if capture["timeframe"] == "tick":
            tick_groups.setdefault(opening, []).append(row)
        else:
            record = {"timestamps": opening.isoformat(), **{key: sides[price_basis][key] for key in _OHLC}}
            if paired is not None:
                record.update({f"{side}_{key}": sides[side][key] for side in ("bid", "ask") for key in _OHLC})
            records.append(record)
    for opening, ticks in tick_groups.items():
        # Midpoints are formed BEFORE extrema, preserving synchronous quote order.
        values = {"bid": [tick["bidPrice"] for tick in ticks], "ask": [tick["askPrice"] for tick in ticks]}
        values["mid"] = [bid / 2 + ask / 2 for bid, ask in zip(values["bid"], values["ask"])]
        record = {"timestamps": opening.isoformat(), **_ohlc(values[price_basis])}
        record.update({f"{side}_{key}": value for side in ("bid", "ask") for key, value in _ohlc(values[side]).items()})
        records.append(record)
    _require(bool(records), "no usable closed bars remain after quality exclusions")
    for previous, following in zip(records, records[1:]):
        left, right = pd.Timestamp(previous["timestamps"]), pd.Timestamp(following["timestamps"])
        missing = int((right - left) // interval) - 1
        if missing:
            quality["gap_intervals"] += missing
            quality["gap_ranges"].append({"first_open": (left + interval).isoformat(),
                                           "last_open": (right - interval).isoformat(), "count": missing})
    quality["output_bars"] = len(records)
    output = Path(os.path.abspath(Path(output_dir).expanduser()))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    csv_text = stream.getvalue()
    csv_hash = sha256(csv_text.encode("utf-8")).hexdigest()
    xau = capture["instrument"] == "xauusd"
    contract = {"instrument": "XAUUSD" if xau else capture["instrument"],
                "provider_instrument": capture["instrument"], "market_type": "cfd" if xau else "provider_defined",
                "feed": "Dukascopy quote feed via dukascopy-node 1.51.0",
                "quote_convention": price_basis, "price_unit": "USD per troy ounce" if xau else "provider-native quote units; classification not inferred",
                "timezone": "UTC", "bar_timestamp": "open", "bar_interval": str(interval),
                "volume": "absent", "amount": "absent", "missing_feature_encoding": "zero_sentinel",
                "source": "dukascopy", "rights_reference": capture["rights_reference"], "expected_sha256": csv_hash}
    data = {"path": str(output / "bars.csv"), "synthetic": capture["synthetic"],
            "as_of": as_of_time.isoformat(), "contract": contract}
    data_text = _json(data)
    manifest = {"schema_version": 1, "provider": "dukascopy", "instrument": capture["instrument"],
                "synthetic": capture["synthetic"], "rights_reference": capture["rights_reference"],
                "rights_status": _RIGHTS_STATUS, "as_of": as_of_time.isoformat(),
                "closed_through": cutoff.isoformat(), "price_basis": price_basis,
                "bar_interval": str(interval), "sources": sources, "quality": quality,
                "coverage": {"first_open": records[0]["timestamps"], "last_open": records[-1]["timestamps"],
                             "calendar_completeness": "unknown", "provider_history_completeness": "unknown",
                             "intrabar_tick_completeness": "unknown" if capture["timeframe"] == "tick" else "not_applicable"},
                "limitations": ["Rights are caller declarations, not independently verified permission.",
                                "Provider quote liquidity is not traded volume or tick-count volume; volume and amount are absent.",
                                "No bars are fabricated or forward-filled; missing intervals do not establish market closure.",
                                "Paired candle extrema cannot prove intrabar synchronous spreads; mid requires ticks.",
                                "Provider instrument identity does not identify an exchange security or enable non-XAU research."],
                "files": {"bars.csv": {"sha256": csv_hash, "rows": len(records)},
                          "data.json": {"sha256": sha256(data_text.encode("utf-8")).hexdigest()}},
                "data": data}
    manifest["manifest_hash"] = hash_mapping(manifest)
    texts = [("bars.csv", csv_text), ("data.json", data_text), ("import_manifest.json", _json(manifest))]
    if snapshot_directory_nofollow(output, max_entries=1) is not None:
        raise FileExistsError(f"output directory must be absent: {output}")
    created = []
    try:
        for name, text in texts:
            token = atomic_create_text(output / name, text)
            created.append(token)
            if len(created) == 1 and not any(item.path == output for item in token.created_directories):
                raise FileExistsError(f"output directory appeared during publication: {output}")
            if token.parent_identities != created[0].parent_identities:
                raise OSError("output directory changed during publication")
    except BaseException as error:
        try:
            rollback_created_files(created)
        except OSError as rollback_error:
            raise CrossResourceRollbackError("Dukascopy import", error, rollback_error) from error
        raise
    release_created_files(created)
    return manifest
