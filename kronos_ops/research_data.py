"""Point-in-time XAUUSD research data, without downloads or invented bars.

``prepare_research_data(path, contract, timeframes, *, as_of, context,
factor_sources=None)`` reads each local CSV once through stable no-follow IO.
The existing ``finetune_csv.preprocessing`` contract is required, extended by
nonempty ``source`` and ``rights_reference`` (caller declarations, NOT license
verification), and optional ``expected_sha256`` of the exact source bytes.
Price columns: timestamps, open/high/low/close, declared volume/amount, and
optionally ALL bid_open/high/low/close and ask_open/high/low/close. Absent
channels must be absent in the CSV and declared zero_sentinel. A declared
``available_at_col`` must equal each bar's close: delayed historical OHLC cannot
be treated as known at close. Naive price clocks use the contract IANA timezone;
ambiguous/nonexistent local clocks fail. ``as_of`` must be timezone-aware.

Timeframes are M5/M15/H1/H4. Bins are UTC epoch-aligned, right-closed,
right-labelled, and contain every source close in (bin_open, bin_close]. Open
source timestamps are shifted by the source interval FIRST. Partial first,
last, gapped, or unclosed bins are dropped and reported, never filled. Source
interval must divide each target; no upsampling. No feed calendar is inferred
from XAUUSD, and session labels never alter completeness rules.

Context keys (all thresholds fixed, never fitted on future data):
* rolling_window: integer >=2, default 20; trend is close / close.shift(window)
  minus one; volatility is rolling population std of window simple returns.
* trend_threshold: nonnegative fractional return, default .001;
  high_volatility_threshold: nonnegative return std, default .02.
* sessions: [{name, timezone, open:'HH:MM', close:'HH:MM', weekdays:[0..6]}].
  Labels use local decision time, open inclusive/close exclusive; overnight
  weekdays refer to the session OPEN date; equal open/close means 24 hours.
* session_transition_cooldown_bars: integer >=0, default 0; a changed session
  label starts a causal decision veto for that many bars. First row is not a transition.
* liquidity_spread_threshold_bps: positive, default 5; observed bid/ask CLOSE
  spread only. Labels normal_spread/wide_spread/unknown are quote proxies, not depth.
  require_observed_liquidity (default False) vetoes unknown or wide quotes when True.
* confirmation: {lower_timeframe: higher_timeframe}, both requested;
  confirmation_max_age_seconds: optional {lower_timeframe: seconds}, default
  higher interval. Latest closed higher bar only; stale/warmup is not ready.
  No mapping means neutral confirmation=0, confirmation_ready=True.
* required_factors: [numeric names]; absent/stale factors block context_ready.
* event_blackout_minutes: {before:30, after:15}, inclusive boundaries.

Each factor source is {path,name,kind:'numeric'|'events',source,
rights_reference,expected_sha256?}; numeric sources additionally REQUIRE
positive max_age_seconds, measured from event_time, not revision arrival.
Names are Python identifiers. Numeric CSV columns: event_time,available_at,value.
Both timestamps must carry offsets; an observation is eligible only after BOTH
clocks. Pick greatest eligible event_time then latest available_at revision;
an old observation revised later cannot replace a newer observation. Duplicate
(event_time,available_at) is rejected. Event CSV columns:
event_id,event_time,available_at; choose latest known revision per event_id.
A future scheduled event can black out a decision only after its available_at.
Duplicate (event_id,available_at) is rejected. Event sources are announcement
lists, not independently verified complete calendars; absence is not proof
that no unscheduled event can occur. No numeric result is inferred from them.

Outputs include factor_<name> (NaN if missing/stale), factor_<name>_available,
_missing, _stale, _event_time, _available_at, _age_seconds, plus context_missing
(pipe-separated warmup / missing_factor:<name> / stale_factor:<name> reasons).
Each frame has UTC close timestamps, RangeIndex, data_contract and absent_features
attrs. Manifest binds exact bytes, declarations, context, derived contracts,
aggregation diagnostics, and a deterministic manifest_hash.
"""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from finetune_csv.preprocessing import validate_data_contract
from .config_hash import hash_mapping
from .data_contract import parse_research_timestamps
from .local_io import read_regular_bytes_nofollow

__all__ = ["prepare_research_data"]

_INTERVALS = {"M5": "5min", "M15": "15min", "H1": "1h", "H4": "4h"}
_OHLC = ("open", "high", "low", "close")
_QUOTES = tuple(f"{side}_{column}" for side in ("bid", "ask") for column in _OHLC)


def _number(value, name, *, positive=False):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not np.isfinite(result) or (result <= 0 if positive else result < 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return result


def _snapshot(path, declaration):
    for key in ("source", "rights_reference"):
        if not isinstance(declaration.get(key), str) or not declaration[key].strip():
            raise ValueError(f"explicit {key} declaration required")
    path = Path(path).expanduser()
    payload = read_regular_bytes_nofollow(path)
    if payload is None:
        raise FileNotFoundError(path)
    digest = sha256(payload).hexdigest()
    if declaration.get("expected_sha256", digest) != digest:
        raise ValueError("source SHA-256 does not match expected_sha256")
    frame = pd.read_csv(BytesIO(payload), compression=pd.io.common.infer_compression(str(path), "infer"))
    return frame, {"filename": path.name, "sha256": digest, "size_bytes": len(payload),
                   "source": declaration["source"], "rights_reference": declaration["rights_reference"],
                   "rights_status": "caller_declared_not_independently_verified"}


def _aware(values, *, timezone=None):
    stamps = parse_research_timestamps(values, source_timezone=timezone)
    if stamps.tz is None:
        if len(stamps) == 0:
            return stamps.tz_localize("UTC")
        raise ValueError("timestamps must be timezone-aware")
    return stamps.tz_convert("UTC").astype("datetime64[ns, UTC]")


def _prices(path, contract):
    validate_data_contract(contract)
    frame, provenance = _snapshot(path, contract)
    required = ["timestamps", *_OHLC]
    if any(column not in frame for column in required) or frame.empty:
        raise ValueError("nonempty OHLC CSV with timestamps required")
    times = _aware(frame.timestamps, timezone=contract["timezone"])
    if not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("source timestamps must be strictly increasing and unique")
    interval = pd.Timedelta(contract["bar_interval"])
    if contract["bar_timestamp"] == "open":
        times = times + interval
    if (times.asi8 % interval.value != 0).any():
        raise ValueError("source closes must align to the UTC epoch interval grid")
    frame["timestamps"] = times
    available = contract.get("available_at_col")
    if available:
        if available not in frame:
            raise ValueError("missing declared OHLC availability column")
        if not _aware(frame[available], timezone=contract["timezone"]).equals(times):
            raise ValueError("OHLC availability must equal bar close; delayed bars are not close-time observations")
    absent = []
    for column in ("volume", "amount"):
        if contract[column] == "absent":
            if column in frame:
                raise ValueError(f"CSV contains {column} declared absent")
            frame[column] = 0.0
            absent.append(column)
        elif column not in frame:
            raise ValueError(f"missing declared {column}")
    quotes = any(column in frame for column in _QUOTES)
    if quotes and not all(column in frame for column in _QUOTES):
        raise ValueError("observed bid/ask requires all eight OHLC quote columns")
    columns = [*_OHLC, "volume", "amount", *(_QUOTES if quotes else ())]
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
    values = frame[columns].to_numpy()
    if not np.isfinite(values).all() or (np.abs(values) > np.finfo(np.float32).max).any():
        raise ValueError("market features must be finite and fit float32")
    for prefix in (("", "bid_", "ask_") if quotes else ("",)):
        o, h, l, c = (frame[prefix + column] for column in _OHLC)
        if ((l <= 0) | (h < l) | (h < np.maximum(o, c)) | (l > np.minimum(o, c))).any():
            raise ValueError("positive consistent OHLC required")
    if quotes and any((frame[f"bid_{column}"] > frame[f"ask_{column}"]).any() for column in _OHLC):
        raise ValueError("bid quote cannot exceed ask quote")
    if (frame[["volume", "amount"]] < 0).any().any():
        raise ValueError("volume and amount must be nonnegative")
    if contract["volume"] == "tick_count" and (frame.volume != np.floor(frame.volume)).any():
        raise ValueError("tick_count volume must be integer")
    return frame[["timestamps", *columns]], provenance, absent, interval


def _aggregate(source, interval, target, cutoff):
    if target < interval or target.value % interval.value:
        raise ValueError("no upsampling: target interval must be an integer multiple of source interval")
    labels = source.timestamps.dt.ceil(target)
    count_expected = target.value // interval.value
    records, dropped = [], []
    empty_ranges = []
    occupied = pd.DatetimeIndex(labels.unique())
    for previous, following in zip(occupied[:-1], occupied[1:]):
        missing_count = int((following - previous) // target) - 1
        if missing_count:
            empty_ranges.append({"first_close": (previous + target).isoformat(),
                                 "last_close": (following - target).isoformat(),
                                 "count": missing_count, "reason": "missing_all_constituents"})
    for close, group in source.groupby(labels, sort=True):
        expected = pd.date_range(close - target + interval, close, freq=interval)
        complete = len(group) == count_expected and pd.DatetimeIndex(group.timestamps).equals(expected)
        if not complete or close > cutoff:
            dropped.append({"close": close.isoformat(), "observed_bars": len(group),
                            "expected_bars": int(count_expected),
                            "reason": "not_closed" if close > cutoff else "incomplete_constituents"})
            continue
        record = {"timestamps": close}
        for column in source.columns:
            if column == "timestamps":
                continue
            suffix = column.rsplit("_", 1)[-1]
            if suffix == "open":
                record[column] = float(group[column].iloc[0])
            elif suffix == "close":
                record[column] = float(group[column].iloc[-1])
            elif suffix == "high":
                record[column] = float(group[column].max())
            elif suffix == "low":
                record[column] = float(group[column].min())
            else:
                record[column] = float(group[column].sum())
        records.append(record)
    result = pd.DataFrame(records, columns=source.columns)
    result["timestamps"] = pd.to_datetime(result.timestamps, utc=True)
    for column in result.columns.drop("timestamps"):
        result[column] = result[column].astype(float)
    empty_count = sum(item["count"] for item in empty_ranges)
    return result, {"output_bars": len(result), "dropped_bins": dropped,
                    "empty_bin_ranges": empty_ranges,
                    "dropped_bin_count": len(dropped) + empty_count,
                    "expected_constituents": int(count_expected)}


def _sessions(specs):
    result, names = [], set()
    for spec in specs:
        name = spec.get("name")
        if not isinstance(name, str) or not name or "|" in name or name in names:
            raise ValueError("session names must be nonempty, unique and contain no pipe")
        names.add(name)
        clocks = []
        for field in ("open", "close"):
            value = spec[field]
            if not isinstance(value, str) or not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value):
                raise ValueError("session clocks require HH:MM")
            hour, minute = map(int, value.split(":"))
            clocks.append(hour * 60 + minute)
        days = spec["weekdays"]
        if not days or any(type(day) is not int or day not in range(7) for day in days):
            raise ValueError("session weekdays require integers 0..6")
        result.append((name, ZoneInfo(spec["timezone"]), *clocks, set(days)))
    return result


def _session_label(stamp, sessions):
    active = []
    for name, zone, start, end, days in sessions:
        local = stamp.tz_convert(zone)
        minute = local.hour * 60 + local.minute
        if start < end:
            inside, weekday = start <= minute < end, local.weekday()
        else:
            inside = start == end or minute >= start or minute < end
            weekday = (local.weekday() - (minute < start)) % 7
        if inside and weekday in days:
            active.append(name)
    return "|".join(active)


def _factor_sources(specs):
    sources, manifests, names = [], [], set()
    for spec in specs:
        name, kind = spec.get("name"), spec.get("kind")
        if not isinstance(name, str) or not name.isidentifier() or name in names:
            raise ValueError("factor names must be unique identifiers")
        if kind not in {"numeric", "events"}:
            raise ValueError("factor kind must be numeric or events")
        names.add(name)
        frame, provenance = _snapshot(spec["path"], spec)
        required = ["event_time", "available_at", "value" if kind == "numeric" else "event_id"]
        if any(column not in frame for column in required):
            raise ValueError(f"factor {name} missing required columns {required}")
        for column in ("event_time", "available_at"):
            frame[column] = _aware(frame[column])
        identity = "event_time" if kind == "numeric" else "event_id"
        if frame.duplicated([identity, "available_at"]).any():
            raise ValueError("duplicate factor revision identity")
        max_age = None
        if kind == "numeric":
            max_age = _number(spec["max_age_seconds"], "max_age_seconds", positive=True)
            frame["value"] = pd.to_numeric(frame.value, errors="raise").astype(float)
            if not np.isfinite(frame.value).all():
                raise ValueError("factor values must be finite")
        elif frame.event_id.isna().any() or frame.event_id.astype(str).str.strip().eq("").any():
            raise ValueError("event_id must be nonempty")
        sources.append((name, kind, frame, max_age))
        manifests.append({**provenance, "name": name, "kind": kind,
                          "max_age_seconds": max_age, "rows": len(frame)})
    return sources, manifests


def _attach_factors(frame, sources, required, before, after):
    numeric = {name for name, kind, _, _ in sources if kind == "numeric"}
    missing = [[] for _ in range(len(frame))]
    blackout = np.zeros(len(frame), dtype=bool)
    for name, kind, observations, max_age in sources:
        if kind == "events":
            # Each revision controls only its own availability interval. Map
            # those intervals onto decision indices without scanning every
            # calendar record again at every bar.
            times = pd.DatetimeIndex(frame.timestamps)
            changes = np.zeros(len(frame) + 1, dtype=np.int64)
            for _, revisions in observations.groupby("event_id", sort=False):
                rows = list(revisions.sort_values("available_at").itertuples(index=False))
                for revision_index, row in enumerate(rows):
                    start = max(row.available_at, row.event_time - before)
                    left = times.searchsorted(start, side="left")
                    right = times.searchsorted(row.event_time + after, side="right")
                    if revision_index + 1 < len(rows):
                        right = min(right, times.searchsorted(rows[revision_index + 1].available_at, side="left"))
                    if left < right:
                        changes[left] += 1
                        changes[right] -= 1
            blackout |= np.cumsum(changes[:-1]) > 0
            continue
        values, event_times, availability, ages, stale_flags, missing_flags = [], [], [], [], [], []
        releases = iter(sorted(observations.itertuples(index=False),
                               key=lambda item: max(item.event_time, item.available_at)))
        pending = next(releases, None)
        row = None
        for index, stamp in enumerate(frame.timestamps):
            while pending is not None and max(pending.event_time, pending.available_at) <= stamp:
                if row is None or (pending.event_time, pending.available_at) > (row.event_time, row.available_at):
                    row = pending
                pending = next(releases, None)
            age = np.nan if row is None else (stamp - row.event_time).total_seconds()
            stale = row is not None and age > max_age
            values.append(np.nan if row is None or stale else float(row.value))
            event_times.append(pd.NaT if row is None else row.event_time)
            availability.append(pd.NaT if row is None else row.available_at)
            ages.append(age)
            stale_flags.append(stale)
            missing_flags.append(row is None)
            if name in required and (row is None or stale):
                missing[index].append(f"{'missing' if row is None else 'stale'}_factor:{name}")
        prefix = f"factor_{name}"
        frame[prefix] = values
        frame[prefix + "_missing"] = np.asarray(missing_flags, dtype=bool)
        frame[prefix + "_stale"] = np.asarray(stale_flags, dtype=bool)
        frame[prefix + "_available"] = ~(np.asarray(missing_flags, dtype=bool) | np.asarray(stale_flags, dtype=bool))
        frame[prefix + "_event_time"] = pd.to_datetime(event_times, utc=True)
        frame[prefix + "_available_at"] = pd.to_datetime(availability, utc=True)
        frame[prefix + "_age_seconds"] = ages
    for name in sorted(set(required) - numeric):
        prefix = f"factor_{name}"
        frame[prefix] = np.nan
        frame[prefix + "_missing"] = True
        frame[prefix + "_stale"] = False
        frame[prefix + "_available"] = False
        frame[prefix + "_event_time"] = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
        frame[prefix + "_available_at"] = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
        frame[prefix + "_age_seconds"] = np.nan
        for reasons in missing:
            reasons.append(f"missing_factor:{name}")
    frame["event_blackout"] = blackout
    return missing


def prepare_research_data(csv_path, contract, timeframes, *, as_of, context, factor_sources=None):
    """Return frames, derived contracts, and a source-bound research manifest."""
    cutoff = _aware([as_of])[0]
    if not timeframes or len(set(timeframes)) != len(timeframes) or any(key not in _INTERVALS for key in timeframes):
        raise ValueError("timeframes must be unique M5/M15/H1/H4 names")
    window = context.get("rolling_window", 20)
    if type(window) is not int or window < 2:
        raise ValueError("rolling_window must be an integer >=2")
    threshold = _number(context.get("trend_threshold", .001), "trend_threshold")
    vol_threshold = _number(context.get("high_volatility_threshold", .02), "high_volatility_threshold")
    sessions = _sessions(context.get("sessions", []))
    cooldown = context.get("session_transition_cooldown_bars", 0)
    if type(cooldown) is not int or cooldown < 0:
        raise ValueError("session_transition_cooldown_bars must be an integer >=0")
    liquidity_limit = _number(context.get("liquidity_spread_threshold_bps", 5), "liquidity_spread_threshold_bps", positive=True)
    require_liquidity = context.get("require_observed_liquidity", False)
    if type(require_liquidity) is not bool:
        raise ValueError("require_observed_liquidity must be boolean")
    required = context.get("required_factors", [])
    if not isinstance(required, list) or any(not isinstance(name, str) or not name.isidentifier() for name in required):
        raise ValueError("required_factors must be a list of identifiers")
    blackout = context.get("event_blackout_minutes", {})
    before = pd.Timedelta(minutes=_number(blackout.get("before", 30), "blackout before"))
    after = pd.Timedelta(minutes=_number(blackout.get("after", 15), "blackout after"))
    confirmations = context.get("confirmation", {})
    for low, high in confirmations.items():
        if low not in timeframes or high not in timeframes or pd.Timedelta(_INTERVALS[high]) <= pd.Timedelta(_INTERVALS[low]):
            raise ValueError("confirmation requires requested strictly higher timeframe")
    source, source_manifest, absent, interval = _prices(csv_path, contract)
    factors, factor_manifests = _factor_sources(factor_sources or [])
    factor_names = set(required) | {name for name, kind, _, _ in factors if kind == "numeric"}
    occupied = set()
    suffixes = ("", "_missing", "_stale", "_available", "_event_time", "_available_at", "_age_seconds")
    for name in sorted(factor_names):
        columns = {f"factor_{name}{suffix}" for suffix in suffixes}
        if occupied & columns:
            raise ValueError("factor names collide with generated factor metadata columns")
        occupied.update(columns)
    frames, contracts, diagnostics = {}, {}, {}
    for key in timeframes:
        duration = pd.Timedelta(_INTERVALS[key])
        frame, diagnostic = _aggregate(source, interval, duration, cutoff)
        contracts[key] = {**contract, "timezone": "UTC", "bar_timestamp": "close", "bar_interval": _INTERVALS[key]}
        contracts[key].pop("available_at_col", None)
        contracts[key].pop("expected_sha256", None)
        frame["trend"] = frame.close / frame.close.shift(window) - 1
        frame["volatility"] = frame.close.pct_change(fill_method=None).rolling(window, min_periods=window).std(ddof=0)
        ready = frame.trend.notna() & frame.volatility.notna()
        frame["regime"] = np.select(
            [~ready, frame.volatility >= vol_threshold, frame.trend > threshold, frame.trend < -threshold],
            ["insufficient_history", "high_volatility", "trend_up", "trend_down"], default="range")
        frame["sessions"] = [_session_label(stamp, sessions) for stamp in frame.timestamps]
        transition = frame.sessions.ne(frame.sessions.shift(1))
        if len(transition):
            transition.iloc[0] = False
        frame["session_transition"] = transition
        frame["session_transition_blackout"] = transition.rolling(cooldown, min_periods=1).max().astype(bool) if cooldown else False
        spread = ((frame.ask_close - frame.bid_close) / ((frame.ask_close + frame.bid_close) / 2) * 10000
                  if "bid_close" in frame else pd.Series(np.nan, index=frame.index))
        frame["observed_spread_bps"] = spread
        frame["liquidity"] = np.select([spread.isna(), spread > liquidity_limit], ["unknown", "wide_spread"], default="normal_spread")
        frame["liquidity_veto"] = require_liquidity & frame.liquidity.ne("normal_spread")
        reasons = _attach_factors(frame, factors, required, before, after)
        for index, is_ready in enumerate(ready):
            if not is_ready:
                reasons[index].insert(0, "warmup")
            if frame.session_transition_blackout.iloc[index]:
                reasons[index].append("session_transition")
            if frame.liquidity_veto.iloc[index]:
                reasons[index].append("missing_liquidity" if frame.liquidity.iloc[index] == "unknown" else "wide_spread")
        frame["context_missing"] = ["|".join(items) for items in reasons]
        frame["context_ready"] = np.asarray([not items for items in reasons], dtype=bool)
        frame["confirmation"] = 0
        frame["confirmation_ready"] = True
        frame["confirmation_timestamp"] = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
        frame.attrs["data_contract"] = contracts[key]
        frame.attrs["absent_features"] = absent.copy()
        frames[key], diagnostics[key] = frame, diagnostic
    for low, high in confirmations.items():
        frame, higher = frames[low], frames[high]
        max_age = _number(context.get("confirmation_max_age_seconds", {}).get(low, pd.Timedelta(_INTERVALS[high]).total_seconds()), "confirmation_max_age_seconds", positive=True)
        positions = pd.DatetimeIndex(higher.timestamps).searchsorted(pd.DatetimeIndex(frame.timestamps), side="right") - 1
        for index, position in enumerate(positions):
            valid = position >= 0
            if valid:
                row = higher.iloc[position]
                valid = bool(row.context_ready and (frame.timestamps.iloc[index] - row.timestamps).total_seconds() <= max_age)
                frame.at[index, "confirmation_timestamp"] = row.timestamps
            frame.at[index, "confirmation_ready"] = valid
            frame.at[index, "confirmation"] = (1 if row.trend > threshold else -1 if row.trend < -threshold else 0) if valid else 0
    manifest = {"schema_version": 1, "as_of": cutoff.isoformat(), "source": source_manifest,
                "source_contract": dict(contract), "source_contract_hash": hash_mapping(contract),
                "source_bars": len(source), "source_bars_after_as_of": int((source.timestamps > cutoff).sum()),
                "factor_sources": factor_manifests, "context": dict(context), "contracts": contracts,
                "aggregation": diagnostics, "absent_features": absent,
                "context_coverage": {key: {"liquidity": {label: int(count) for label, count in frame.liquidity.value_counts().items()},
                                          "session_transitions": int(frame.session_transition.sum()),
                                          "unavailable_context_bars": int((~frame.context_ready).sum())}
                                     for key, frame in frames.items()},
                "limitations": ["Rights and provenance are caller declarations, not independently verified licenses.",
                                "Event sources describe known announcements, not a guaranteed complete calendar.",
                                "UTC epoch-aligned full bins only; no inferred XAUUSD feed trading calendar."]}
    manifest["manifest_hash"] = hash_mapping(manifest)
    return {"frames": frames, "contracts": contracts, "manifest": manifest}
