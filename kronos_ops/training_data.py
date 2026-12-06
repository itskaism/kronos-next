"""Immutable closed-bar curation for the managed, pretrained-only training workflow."""
from __future__ import annotations

import math
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from finetune.utils.exact_resume import file_digest, json_digest
from finetune_csv.preprocessing import FEATURES, validate_data_contract, load_managed_ohlc
from finetune_csv.multitimeframe import VALIDATION_POLICY_V2, build_validation_cohort, expected_window_counts, validate_schema3_manifest
from .qdm_dataset import get_qdm_dataset, resolve_qdm_file
from .local_io import scan_regular_file_nofollow
from model.timeframes import TIMEFRAME_NAMES, TIMEFRAME_IDS, validate_timeframes

TIMEFRAMES = dict(zip(TIMEFRAME_NAMES, ("1min", "5min", "15min", "30min", "1h", "4h", "1d", "7d", "calendar_month")))
BOUNDS = {"epochs": [1, 100], "batch_size": [1, 256], "lookback": [16, 512],
          "horizon": [1, 128], "seed": [0, 4294967295],
          "windows_per_timeframe": [32, 8192], "evaluation_origins_per_timeframe": [1, 256],
          "max_replays_per_window": [1, 4], "validation_windows_per_timeframe": [1, 8192],
          "validation_origins_per_timeframe": [32, 1024], "early_stopping_patience": [0, 20],
          "validation_interval_steps": [0, 100000], "trainable_layers": [0, 64]}
FLOAT_BOUNDS = {"learning_rate": [1e-7, 1e-3], "early_stopping_min_delta": [0.0, 1.0],
                "max_validation_regression": [0.0, 1.0]}
LR_SCHEDULES = ("onecycle", "constant")
DEFAULTS = {"source": "M1", "timeframes": list(TIMEFRAME_NAMES), "mode": "full", "epochs": 1,
            "batch_size": 32, "lookback": 128, "horizon": 6, "seed": 17,
            "windows_per_timeframe": 2048, "evaluation_origins_per_timeframe": 32,
            "max_replays_per_window": 1, "validation_windows_per_timeframe": 2048,
            "validation_origins_per_timeframe": 256, "learning_rate": 1e-5, "lr_schedule": "onecycle",
            "validation_interval_steps": 0, "trainable_layers": 0,
            "early_stopping_patience": 3, "early_stopping_min_delta": 0.0,
            "max_validation_regression": 0.05, "evaluate_test": False,
            "train_end": "2024-12-31T23:59:59Z", "validation_end": "2025-12-31T23:59:59Z"}


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def scan_public_csv(path):
    """Bind lookup metadata to the shared scanner's fully verified byte stream."""
    columns = ["timestamps", *FEATURES[:4]]
    records = []
    rows, minimum, maximum = 0, math.inf, -math.inf
    first_timestamp = last_timestamp = None
    pending = b""
    offset = file_bytes = 0
    header_bytes = None

    def consume_line(line):
        nonlocal rows, minimum, maximum, first_timestamp, last_timestamp, offset, header_bytes
        if len(line) > 4096:
            raise ValueError("Curated public CSV has an oversized noncanonical row")
        fields = line.rstrip(b"\r\n").split(b",")
        if header_bytes is None:
            if [field.decode("ascii") for field in fields] != columns:
                raise ValueError("Curated public CSV has unexpected columns")
            header_bytes = len(line)
            offset += len(line)
            return
        # Generated timestamps and numeric OHLC contain no quoted commas or
        # embedded newlines. Retain their actual emitted timestamp spelling.
        if len(fields) != len(columns):
            raise ValueError("Curated public CSV has a noncanonical row")
        timestamp = fields[0].decode("ascii")
        values = [float(value) for value in fields[1:]]
        if not timestamp or not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError("Curated public CSV has invalid OHLC or timestamp")
        if first_timestamp is None:
            first_timestamp = timestamp
        last_timestamp = timestamp
        minimum = min(minimum, *values)
        maximum = max(maximum, *values)
        if rows % 4096 == 0:
            records.append({"row": rows, "offset": offset, "timestamp": timestamp})
        offset += len(line)
        rows += 1

    def consume(chunk_offset, chunk):
        nonlocal pending, file_bytes
        if chunk_offset != file_bytes:
            raise ValueError("Curated public CSV scanner supplied discontinuous bytes")
        file_bytes += len(chunk)
        lines = (pending + chunk).split(b"\n")
        pending = lines.pop()
        for line in lines:
            consume_line(line + b"\n")
        if len(pending) > 4096:
            raise ValueError("Curated public CSV has an oversized noncanonical row")

    # Callback state is private and unpublished until all ancestor, namespace,
    # inode, link-count, size and content-stability checks have succeeded.
    digest = scan_regular_file_nofollow(path, consume)
    if pending:
        consume_line(pending)
    if not rows:
        raise ValueError("Curated public CSV must contain bars")
    return {"sha256": digest,
            "summary": {"rows": rows, "columns": columns, "start_date": first_timestamp,
                        "end_date": last_timestamp, "price_range": {"min": minimum, "max": maximum},
                        "prediction_columns": FEATURES[:4]},
            "byte_index": {"stride": 4096, "header_bytes": header_bytes, "file_bytes": file_bytes,
                           "records": records}}


def utc_stamp(value, name):
    if not isinstance(value, str) or not value or len(value) > 64:
        raise ValueError(f"{name} must be an explicit UTC timestamp")
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None or stamp.utcoffset().total_seconds() != 0:
        raise ValueError(f"{name} must be an explicit UTC timestamp")
    return stamp.tz_convert("UTC")


def validate_settings(payload):
    if not isinstance(payload, dict):
        raise ValueError("Training settings must be a JSON object")
    allowed = set(DEFAULTS) | {"source_file_id", "test_end"}
    if set(payload) - allowed:
        raise ValueError("Unknown training settings; paths, devices and model names are server controlled")
    settings = dict(DEFAULTS, **payload)
    if settings["source"] not in ("M1", "tick"):
        raise ValueError("Select one registered M1/tick source")
    selected = validate_timeframes(settings["timeframes"])
    if not selected:
        raise ValueError("Select at least one timeframe")
    settings["timeframes"] = [name for name in TIMEFRAME_NAMES if name in selected]
    if settings["mode"] not in ("lora", "full"):
        raise ValueError("Training requires a pretrained model in lora or full mode")
    for name, (low, high) in BOUNDS.items():
        if type(settings[name]) is not int or not low <= settings[name] <= high:
            raise ValueError(f"{name} must be an integer between {low} and {high}")
    for name, (low, high) in FLOAT_BOUNDS.items():
        value = settings[name]
        if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number between {low} and {high}")
    if type(settings["evaluate_test"]) is not bool:
        raise ValueError("evaluate_test must be a boolean")
    if settings["lr_schedule"] not in LR_SCHEDULES:
        raise ValueError("lr_schedule must be 'onecycle' or 'constant'")
    if settings["mode"] == "lora" and settings["trainable_layers"]:
        raise ValueError("trainable_layers applies to full mode only; LoRA already limits the trained parameters")
    if settings["lookback"] + settings["horizon"] > 512:
        raise ValueError("lookback + horizon must not exceed the pretrained context limit of 512")
    identifier = settings.get("source_file_id")
    if not isinstance(identifier, str) or len(identifier) > 160:
        raise ValueError("Select a registered source_file_id")
    boundaries = [utc_stamp(settings.get(key), key) for key in ("train_end", "validation_end", "test_end")]
    if not boundaries[0] < boundaries[1] < boundaries[2]:
        raise ValueError("Require train_end < validation_end < test_end")
    if boundaries[2] > pd.Timestamp.now(tz="UTC"):
        raise ValueError("test_end cannot be in the future")
    for key, stamp in zip(("train_end", "validation_end", "test_end"), boundaries):
        settings[key] = stamp.isoformat()
    return settings


def validate_source_contract(contract):
    validate_data_contract(contract)
    if (contract["timezone"] != "UTC" or contract["bar_interval"] != "1min"
            or contract["volume"] != "absent" or contract["amount"] != "absent"):
        raise ValueError("Managed source requires documented UTC M1 and explicitly absent volume/amount")
    for key in ("source", "rights_reference", "evidence_reference"):
        if not isinstance(contract.get(key), str) or not contract[key].strip():
            raise ValueError(f"Source contract requires {key}")
    return dict(contract)


def source_choices(data_dir, source_contract):
    if not isinstance(source_contract, dict):
        source_contract = None
    reasons = []
    try:
        validate_source_contract(source_contract)
    except (ValueError, TypeError):
        reasons.append("Source quote/instrument/timestamp evidence has not been configured")
    sources = []
    for source in ("M1", "tick"):
        try:
            if source == "M1":
                summary = get_qdm_dataset(Path(data_dir))
            else:
                from .qdm_dataset import get_qdm_tick_dataset
                summary = get_qdm_tick_dataset(Path(data_dir))
        except (ImportError, OSError, ValueError):
            summary = None
        if summary is None:
            continue
        item_reasons = list(reasons)
        if isinstance(source_contract, dict) and source_contract.get("expected_sha256", summary.get("sha256")) != summary.get("sha256"):
            item_reasons.append("Configured source SHA-256 does not match this registered generation")
        if source == "M1" and isinstance(source_contract, dict) and summary.get("timestamp_semantics") != "bar_" + str(source_contract.get("bar_timestamp")):
            item_reasons.append("Configured timestamp semantics contradict the registered M1 generation")
        available = summary.get("end_date")
        if available and source == "M1" and source_contract and source_contract.get("bar_timestamp") == "open":
            available = (pd.Timestamp(available) + pd.Timedelta(minutes=1)).isoformat()
        sources.append({"source": source, "file_id": summary["file_id"], "rows": summary["rows"],
                        "first_timestamp": summary.get("start_date"), "last_timestamp": summary.get("end_date"),
                        "available_through": available,
                        "sha256": summary.get("sha256"), "ready": not item_reasons, "reasons": item_reasons,
                        "quote_basis": source_contract.get("quote_convention") if source_contract else None,
                        "volume_semantics": "absent; zero sentinel, not observed zero liquidity"})
    return sources


def _tick_minutes(data_dir, file_id, contract):
    from math import isfinite
    from .qdm_dataset import get_qdm_tick_dataset, iter_qdm_ticks
    summary = get_qdm_tick_dataset(Path(data_dir))
    if summary is None or summary["file_id"] != file_id:
        raise ValueError("Tick source is no longer the registered immutable generation")
    if contract.get("expected_sha256", summary["sha256"]) != summary["sha256"]:
        raise ValueError("Configured source SHA-256 does not match the registered tick generation")
    quote = {"bid": 0, "ask": 1, "mid": 2}[contract["quote_convention"]]
    rows, current, values, previous = [], None, None, None
    chunks = []

    def flush_minutes():
        if rows:
            block = pd.DataFrame(rows, columns=["timestamps", *FEATURES])
            block["timestamps"] = pd.to_datetime(block.timestamps, utc=True) + pd.Timedelta(minutes=1)
            chunks.append(block)
            rows.clear()

    # Publication guarantees fixed-width UTC millisecond ISO strings and the
    # iterator guards the immutable generation. Their lexical order is time
    # order; parse only the occupied minutes, not every native tick.
    for tick in iter_qdm_ticks(Path(data_dir), file_id):
        stamp = tick["timestamps"]
        if previous is not None and stamp < previous:
            raise ValueError("Tick timestamps must be nondecreasing")
        previous = stamp
        bid, ask = tick["bid"], tick["ask"]
        if not isfinite(bid) or not isfinite(ask) or bid <= 0 or ask < bid:
            raise ValueError("Tick source contains invalid bid/ask quotes")
        price = bid if quote == 0 else ask if quote == 1 else (bid + ask) / 2
        minute = stamp[:16]
        if minute != current:
            if current is not None:
                rows.append([current, *values, 0., 0.])
                if len(rows) >= 131072:
                    flush_minutes()
            current, values = minute, [price, price, price, price]
        else:
            if price > values[1]:
                values[1] = price
            if price < values[2]:
                values[2] = price
            values[3] = price
    if current is not None:
        rows.append([current, *values, 0., 0.])
    # Boundary minute completeness is unknown from first/last events. Exclude
    # both rather than implying that an event proves complete capture coverage.
    flush_minutes()
    frame = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=["timestamps", *FEATURES])
    boundary_count = min(2, len(frame))
    frame = frame.iloc[1:-1].reset_index(drop=True)
    frame["timestamps"] = pd.to_datetime(frame.timestamps, utc=True)
    return frame, {"sha256": summary["sha256"], "file_id": file_id,
                   "raw_tick_rows": summary["rows"], "boundary_minutes_excluded": boundary_count,
                   "quote_policy": contract["quote_convention"],
                   "coverage_policy": "Only occupied interior minutes; no event-free minute filling. Capture gaps remain unknown."}


def capped_indices(count, cap):
    """Even chronological coverage without allocating an exhaustive origin list."""
    size = min(count, cap)
    if size <= 0:
        return []
    if size == 1:
        return [count // 2]
    return [index * (count - 1) // (size - 1) for index in range(size)]


def aggregate_timeframe(source, name, cutoff):
    """Aggregate observed UTC closes with bounded diagnostics, never fill gaps."""
    stamps = pd.DatetimeIndex(source.timestamps).astype("datetime64[ns, UTC]")
    if not len(stamps):
        raise ValueError(f"{name}: source has no observed bars")
    if name == "M1":
        # No groupby/hash table per minute for multi-million-row source files.
        closed = stamps <= cutoff
        frame = source.loc[closed, ["timestamps", "open", "high", "low", "close"]].reset_index(drop=True)
        empty = int(np.maximum(np.diff(stamps.asi8) // pd.Timedelta(minutes=1).value - 1, 0).sum())
        return frame, {"coverage_policy": "Observed closed UTC M1 bars only; missing minutes retained without filling.",
                       "source_bars": len(source), "output_bars": len(frame), "empty_bins": empty,
                       "dropped_bin_count": int((~closed).sum()) + empty, "excluded_partial_bins": 0,
                       "excluded_unclosed_bins": int((~closed).sum()), "source_count_min": int(bool(len(frame))),
                       "source_count_max": int(bool(len(frame))), "observed_source_bars_used": len(frame),
                       "calendar_anchor": "UTC epoch"}
    calendar = name in ("D1", "W1", "MN1")
    if calendar:
        # A close exactly on a boundary belongs to the preceding period.
        inside = (stamps - pd.Timedelta(nanoseconds=1)).tz_localize(None)
        period = inside.to_period({"D1": "D", "W1": "W-SUN", "MN1": "M"}[name])
        opens = period.start_time.tz_localize("UTC")
        labels = (period + 1).start_time.tz_localize("UTC")
        ordinals = period.asi8
    else:
        delta = pd.Timedelta(TIMEFRAMES[name])
        labels = stamps.ceil(delta)
        opens = labels - delta
        ordinals = labels.asi8 // delta.value
    # Vectorized reductions avoid one Python record per source minute.
    grouped = source.groupby(labels, sort=True, observed=True)
    bars = grouped.agg(open=("open", "first"), high=("high", "max"),
                       low=("low", "min"), close=("close", "last"),
                       source_count=("timestamps", "size"))
    unique = ~labels.duplicated()
    bin_opens = opens[unique]
    occupied_ordinals = ordinals[unique]
    closed = (bars.index <= cutoff) & (bars.index <= stamps[-1])
    if calendar:
        complete = bin_opens >= stamps[0] - pd.Timedelta(minutes=1)
        policy = ("UTC calendar closed bins, observed M1 OHLC only; first/last partial coverage excluded. "
                  "Session/weekend and internal source gaps retained; no exchange-calendar completeness claim.")
    else:
        expected = int(pd.Timedelta(TIMEFRAMES[name]) / pd.Timedelta(minutes=1))
        complete = bars.source_count.to_numpy() == expected
        policy = "UTC epoch-aligned closed bins; every M1 constituent required; missing bins excluded without filling."
    keep = closed & complete
    counts = bars.loc[keep, "source_count"]
    empty = int(np.maximum(np.diff(occupied_ordinals) - 1, 0).sum())
    diagnostic = {"coverage_policy": policy, "source_bars": len(source), "output_bars": int(keep.sum()),
                  "dropped_bin_count": int((~keep).sum()) + empty, "empty_bins": empty,
                  "excluded_partial_bins": int((~complete & closed).sum()),
                  "excluded_unclosed_bins": int((~closed).sum()),
                  "source_count_min": int(counts.min()) if len(counts) else 0,
                  "source_count_max": int(counts.max()) if len(counts) else 0,
                  "observed_source_bars_used": int(counts.sum()),
                  "calendar_anchor": {"W1": "ISO Monday 00:00 UTC", "MN1": "calendar month start 00:00 UTC",
                                      "D1": "00:00 UTC"}.get(name, "UTC epoch")}
    if calendar:
        diagnostic["source_counts_by_output_bar"] = counts.astype(int).tolist()
    else:
        diagnostic["source_count_per_output_bar"] = expected
    frame = bars.loc[keep, ["open", "high", "low", "close"]].rename_axis("timestamps").reset_index()
    return frame, diagnostic


def curate_data(data_dir, job_dir, job_id, settings, source_contract):
    """Read one source and freeze every selected timeframe before fitting."""
    contract = validate_source_contract(source_contract)
    if settings["source"] == "M1":
        summary = get_qdm_dataset(Path(data_dir))
        if summary is None or summary["file_id"] != settings["source_file_id"]:
            raise ValueError("Source is no longer the registered immutable M1 generation")
        if summary.get("timestamp_semantics") != "bar_" + contract["bar_timestamp"]:
            raise ValueError("Configured timestamp semantics contradict the registered M1 generation")
        if contract.get("expected_sha256", summary["sha256"]) != summary["sha256"]:
            raise ValueError("Configured source SHA-256 does not match the registered M1 generation")
        source_path = resolve_qdm_file(settings["source_file_id"], Path(data_dir))
        contract["expected_sha256"] = summary["sha256"]
        source = load_managed_ohlc(source_path, contract)
        provenance = {"sha256": source.attrs["validation_manifest"]["sha256"], "file_id": settings["source_file_id"],
                      "filename": Path(source_path).name, "source": contract["source"],
                      "rights_reference": contract["rights_reference"],
                      "rights_status": "caller_declared_not_independently_verified"}
        # Recheck the managed generation after reading its frozen bytes.
        if get_qdm_dataset(Path(data_dir)) != summary:
            raise ValueError("M1 source changed during preparation")
    else:
        source, provenance = _tick_minutes(data_dir, settings["source_file_id"], contract)
    train_end, validation_end, test_end = (utc_stamp(settings[k], k) for k in ("train_end", "validation_end", "test_end"))
    job_dir = Path(job_dir)
    public_root = Path(data_dir) / "training" / job_id
    frames = {}
    problems = []
    for name in settings["timeframes"]:
        frame, diagnostic = aggregate_timeframe(source, name, test_end)
        lookback = min(settings["lookback"], {"MN1": 12, "W1": 52}.get(name, settings["lookback"]))
        horizon = settings["horizon"]
        stamps = pd.DatetimeIndex(frame.timestamps)
        counts = {"train": int((stamps <= train_end).sum()),
                  "validation": int(((stamps > train_end) & (stamps <= validation_end)).sum()),
                  "test": int(((stamps > validation_end) & (stamps <= test_end)).sum())}
        train_unique = max(0, counts["train"] - lookback - horizon + 1)
        validation_unique = counts["validation"] // horizon if counts["train"] >= lookback else 0
        test_unique = counts["test"] // horizon if counts["train"] + counts["validation"] >= lookback else 0
        if not train_unique or not validation_unique or not test_unique:
            problems.append(f"{name}: insufficient observed bars (splits={counts}, effective lookback={lookback}, "
                            f"horizon={horizon}, train windows={train_unique}, validation={validation_unique}, test={test_unique})")
            continue
        frame_contract = {key: contract[key] for key in (
            "instrument", "market_type", "feed", "quote_convention", "price_unit",
            "volume", "amount", "missing_feature_encoding")}
        frame_contract.update(timezone="UTC", bar_timestamp="close", bar_interval=TIMEFRAMES[name])
        public_dir = public_root / name
        public_dir.mkdir(parents=True, exist_ok=False)
        fit_dir = job_dir / "fit"
        fit_dir.mkdir(exist_ok=True)
        public_path, fit_path = public_dir / "bars.csv", fit_dir / f"{name}.csv"
        frame.to_csv(public_path, index=False)
        frame.iloc[:counts["train"] + counts["validation"]].to_csv(fit_path, index=False)
        for path in (public_path, fit_path):
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
        publication = scan_public_csv(public_path)
        if publication["summary"]["rows"] != len(frame):
            raise ValueError(f"{name}: public CSV row count changed during publication")
        first_test = counts["train"] + counts["validation"]
        frames[name] = {"timeframe": name, "timeframe_id": TIMEFRAME_IDS[name],
                        "file_id": f"training/{job_id}/{name}/bars.csv", **publication,
                        "fit_file": f"fit/{name}.csv", "fit_sha256": file_digest(fit_path),
                        "contract": frame_contract, "rows": len(frame), "split_counts": counts,
                        "lookback": lookback, "horizon": horizon,
                        "excluded_bins": diagnostic["dropped_bin_count"], "aggregation": diagnostic,
                        "evaluation_origins": [first_test - 1 + index * horizon for index in
                                               capped_indices(test_unique, settings["evaluation_origins_per_timeframe"])],
                        "evaluation_eligible_origins": test_unique, "evaluation_sample_count": 8,
                        "sampling": {}}
        frames[name]["sampling"] = expected_window_counts(frames[name], settings, 3)
    if problems:
        raise ValueError("Selected timeframes cannot be silently omitted: " + "; ".join(problems))
    # Caller declarations are retained by the private job, not exposed as paths.
    provenance = {key: value for key, value in provenance.items()
                  if key not in ("source", "rights_reference", "evidence_reference")}
    provenance["declarations_sha256"] = json_digest({key: contract[key]
                                                     for key in ("source", "rights_reference", "evidence_reference")})
    manifest = {"schema_version": 3, "timeframes": list(settings["timeframes"]), "frames": frames,
                "source_sha256": provenance["sha256"], "source_file_id": settings["source_file_id"],
                "source": provenance, "quote_basis": contract["quote_convention"],
                "rows": sum(item["rows"] for item in frames.values()),
                "sampling": {"seed": settings["seed"], "windows_per_timeframe": settings["windows_per_timeframe"],
                             "max_replays_per_window": settings["max_replays_per_window"],
                             "validation_windows_per_timeframe": settings["validation_windows_per_timeframe"],
                             "validation_origins_per_timeframe": settings["validation_origins_per_timeframe"],
                             "evaluation_origins_per_timeframe": settings["evaluation_origins_per_timeframe"],
                             "requested_lookback": settings["lookback"], "horizon": settings["horizon"],
                             "train_end": settings["train_end"], "validation_end": settings["validation_end"],
                             "test_end": settings["test_end"],
                             "policy": "capped-stratified-rotation-v2; homogeneous batches; independent unique horizon-stride validation",
                             "evaluation_policy": "bounded evenly spaced unique horizon-stride origins frozen before fit",
                             "validation_policy": VALIDATION_POLICY_V2},
                "window_policy": "Ordered observed bars; gaps retained, no fills. Horizons count observed bars, not elapsed time.",
                "overlap_policy": "Training windows may have overlapping targets; unique starts are not independent observations.",
                "test_labels_used_for_training": False, "automatic_promotion": False,
                "pretraining_overlap": "Paper reports pretraining through June 2024; exact checkpoint corpus membership is not audited."}
    manifest["validation_cohort"] = build_validation_cohort(manifest)
    manifest["identity"] = json_digest(manifest)
    atomic_json(job_dir / "data.json", manifest)
    atomic_json(public_root / "provenance.json", manifest)
    for name, metadata in frames.items():
        public_manifest = dict(metadata, schema_version=3, parent_identity=manifest["identity"],
                               source_sha256=manifest["source_sha256"], quote_basis=manifest["quote_basis"],
                               test_labels_used_for_training=False, automatic_promotion=False)
        public_manifest["identity"] = json_digest(public_manifest)
        atomic_json(public_root / name / "provenance.json", public_manifest)
    return manifest


def verify_data(data_dir, job_dir, manifest):
    expected = dict(manifest)
    identity = expected.pop("identity")
    if json_digest(expected) != identity:
        raise ValueError("Curated data manifest identity changed")
    if manifest.get("schema_version") in (2, 3):
        if manifest["schema_version"] == 3:
            validate_schema3_manifest(manifest)
        names = validate_timeframes(manifest["timeframes"])
        if not names or set(names) != set(manifest["frames"]):
            raise ValueError("Curated manifest timeframe registry changed")
        result = {}
        for name in names:
            frame = manifest["frames"][name]
            public = Path(data_dir) / frame["file_id"]
            fit = Path(job_dir) / frame["fit_file"]
            if (frame["fit_file"] != f"fit/{name}.csv"
                    or not fit.resolve().is_relative_to(Path(job_dir).resolve())
                    or not public.resolve().is_relative_to(Path(data_dir).resolve())
                    or frame["timeframe"] != name or frame["timeframe_id"] != TIMEFRAME_IDS[name]):
                raise ValueError(f"{name}: curated paths or timeframe identity changed")
            if public.is_symlink() or file_digest(public) != frame["sha256"]:
                raise ValueError(f"{name}: curated dataset bytes changed")
            if fit.is_symlink() or file_digest(fit) != frame["fit_sha256"]:
                raise ValueError(f"{name}: immutable training partition bytes changed")
            result[name] = public
        return result
    public = Path(data_dir) / manifest["file_id"]
    if public.is_symlink() or file_digest(public) != manifest["sha256"]:
        raise ValueError("Curated dataset bytes changed")
    if file_digest(Path(job_dir) / "fit.csv") != manifest["fit_sha256"]:
        raise ValueError("Immutable training partition bytes changed")
    return public
