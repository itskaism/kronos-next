"""Shared preprocessing helpers for custom CSV fine-tuning."""

from __future__ import annotations

import hashlib
import io
import os
import stat
import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo
from kronos_ops.data_contract import load_market_csv, parse_research_timestamps
from finetune_csv.instrument_contract import declared_instrument


FEATURES = ["open", "high", "low", "close", "volume", "amount"]


def validate_data_contract(contract):
    """Validate declared feed semantics without guessing them from a symbol."""
    if not isinstance(contract, dict):
        raise ValueError("data.contract must declare the source and feature semantics")
    required = ("instrument", "market_type", "feed", "quote_convention", "price_unit",
                "timezone", "bar_timestamp", "bar_interval", "volume", "amount")
    for key in required:
        if not isinstance(contract.get(key), str) or not contract[key].strip():
            raise ValueError(f"Set data.contract.{key} from the actual feed documentation")
    instrument = declared_instrument(contract)
    if instrument is None:
        if contract["instrument"] != "XAUUSD":
            raise ValueError("This training contract requires instrument XAUUSD; use schema_version 2 for another asset")
        if contract["market_type"] not in ("otc_spot", "cfd"):
            raise ValueError("XAUUSD market_type must be otc_spot or cfd, not GC futures")
    quotes = ("bid", "ask", "mid") if instrument is None or instrument.asset_class.value == "forex" else ("bid", "ask", "mid", "trade")
    if contract["quote_convention"] not in quotes:
        raise ValueError(f"quote_convention must be one of {quotes} from the source")
    if contract["bar_timestamp"] not in ("open", "close"):
        raise ValueError("bar_timestamp must declare open or close")
    try:
        ZoneInfo(contract["timezone"])
    except (KeyError, ValueError) as exc:
        raise ValueError("timezone must be a documented IANA timezone (for example UTC)") from exc
    if contract["bar_interval"] == "calendar_month":
        if contract["bar_timestamp"] != "close" or contract["timezone"] != "UTC":
            raise ValueError("calendar_month requires close-labelled UTC bars")
    else:
        try:
            interval = pd.Timedelta(contract["bar_interval"])
        except ValueError as exc:
            raise ValueError("bar_interval must be a fixed duration or calendar_month") from exc
        if pd.isna(interval) or interval <= pd.Timedelta(0):
            raise ValueError("bar_interval must be positive")
    if contract["volume"] not in ("absent", "tick_count", "real_volume"):
        raise ValueError("volume must be absent, tick_count, or real_volume")
    if contract["amount"] not in ("absent", "observed_turnover"):
        raise ValueError("amount must be absent or observed_turnover; never OHLC * tick volume")
    if contract["volume"] == "real_volume" and not contract.get("volume_unit"):
        raise ValueError("Declare volume_unit for real_volume")
    if contract["amount"] == "observed_turnover" and not contract.get("amount_unit"):
        raise ValueError("Declare amount_unit for observed_turnover")
    if "absent" in (contract["volume"], contract["amount"]):
        if contract.get("missing_feature_encoding") != "zero_sentinel":
            raise ValueError("Absent features require missing_feature_encoding: zero_sentinel")


def load_csv_frame(data_path, contract=None):
    """Load bars; missing channels are explicit model sentinels, not observations."""
    if contract is not None:
        validate_data_contract(contract)
    semantics = contract or {}
    df, manifest = load_market_csv(
        data_path,
        timestamp_semantics=semantics.get("bar_timestamp", "close"),
        bar_duration=None if semantics.get("bar_interval") == "calendar_month" else semantics.get("bar_interval"),
        source_timezone=semantics.get("timezone"),
        as_of=semantics.get("as_of"),
        available_at_col=semantics.get("available_at_col"),
    )
    if semantics.get("expected_sha256", manifest["sha256"]) != manifest["sha256"]:
        raise ValueError("source SHA-256 does not match expected_sha256")
    if contract is None:
        df["timestamps"] = pd.to_datetime(df["timestamps"])
    else:
        timestamps = parse_research_timestamps(df["timestamps"], source_timezone=contract["timezone"])
        df["timestamps"] = timestamps.tz_convert(contract["timezone"])
        if contract["bar_interval"] == "calendar_month":
            stamps = pd.DatetimeIndex(df["timestamps"])
            if not ((stamps.day == 1) & (stamps == stamps.normalize())).all():
                raise ValueError("calendar_month closes must lie on UTC month-start boundaries")
    absent = []
    for feature in FEATURES[4:]:
        feature_semantics = contract.get(feature) if contract is not None else None
        if feature_semantics == "absent":
            if feature in df:
                raise ValueError(f"CSV contains {feature}, but data.contract declares it absent; remove it or correct the declaration")
            df[feature] = 0.0
            absent.append(feature)
        elif feature not in df:
            raise ValueError(f"CSV has no {feature}; declare its absence in data.contract instead of inventing values")
    values = df[FEATURES].to_numpy(dtype=np.float64)
    if (np.abs(values) > np.finfo(np.float32).max).any():
        raise ValueError("CSV features exceed float32 range")
    if contract is not None and (values[:, :4] <= 0).any():
        raise ValueError(f"{contract['instrument']} OHLC prices must be positive")
    if contract is not None and contract["volume"] == "tick_count":
        if (values[:, 4] != np.floor(values[:, 4])).any():
            raise ValueError("tick_count volume must contain integer counts")
    df.attrs["data_contract"] = contract
    df.attrs["absent_features"] = absent
    df.attrs["validation_manifest"] = manifest
    if contract is not None:
        instrument = declared_instrument(contract)
        if instrument is not None:
            df.attrs["instrument_spec"] = instrument.to_dict()
    return df


def load_managed_ohlc(data_path, contract, *, chunksize=131072):
    """Read/hash immutable UTC OHLC once, bounding parser/object working memory."""
    validate_data_contract(contract)
    if contract["timezone"] != "UTC" or any(contract[key] != "absent" for key in FEATURES[4:]):
        raise ValueError("Managed OHLC requires UTC and absent volume/amount")
    digest = hashlib.sha256()

    class DigestReader(io.RawIOBase):
        def readable(self):
            return True

        def readinto(self, buffer):
            size = source.readinto(buffer)
            if size:
                digest.update(memoryview(buffer)[:size])
            return size

    fd = os.open(data_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    chunks, previous = [], None
    with os.fdopen(fd, "rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Managed OHLC input must be a regular file")
        with io.BufferedReader(DigestReader()) as stream:
            for chunk in pd.read_csv(stream, chunksize=chunksize):
                required = ["timestamps", *FEATURES[:4]]
                if any(key not in chunk for key in required) or any(key in chunk for key in FEATURES[4:]):
                    raise ValueError("Managed OHLC requires timestamps/OHLC and physically absent volume/amount")
                stamps = pd.DatetimeIndex(pd.to_datetime(chunk.timestamps, utc=True, errors="raise", format="mixed")).astype("datetime64[ns, UTC]")
                if (stamps.hasnans or not stamps.is_unique or not stamps.is_monotonic_increasing
                        or (previous is not None and len(stamps) and stamps[0] <= previous)):
                    raise ValueError("Managed OHLC timestamps must be strictly increasing and unique")
                if not len(stamps):
                    continue
                previous = stamps[-1]
                if contract["bar_timestamp"] == "open":
                    stamps = stamps + pd.Timedelta(contract["bar_interval"])
                if contract["bar_interval"] == "calendar_month":
                    if not ((stamps.day == 1) & (stamps == stamps.normalize())).all():
                        raise ValueError("calendar_month closes must lie on UTC month-start boundaries")
                elif contract["bar_interval"] == "1min" and (stamps.asi8 % pd.Timedelta(minutes=1).value).any():
                    raise ValueError("M1 source closes must align to the UTC minute grid")
                available = contract.get("available_at_col")
                if available:
                    if available not in chunk or not pd.DatetimeIndex(
                            pd.to_datetime(chunk[available], utc=True, errors="raise", format="mixed")).equals(stamps):
                        raise ValueError("OHLC availability must equal bar close")
                values = chunk[FEATURES[:4]].to_numpy(dtype=np.float64)
                if (not np.isfinite(values).all() or (values <= 0).any()
                        or (values > np.finfo(np.float32).max).any()
                        or (values[:, 1] < values.max(axis=1)).any()
                        or (values[:, 2] > values.min(axis=1)).any()):
                    raise ValueError("Managed OHLC requires finite positive consistent float32-compatible prices")
                clean = pd.DataFrame(values, columns=FEATURES[:4])
                clean.insert(0, "timestamps", stamps)
                chunks.append(clean)
        after = os.fstat(source.fileno())
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise ValueError("Managed OHLC source changed during read")
    if contract.get("expected_sha256", digest.hexdigest()) != digest.hexdigest():
        raise ValueError("source SHA-256 does not match expected_sha256")
    if not chunks:
        raise ValueError("Managed OHLC source has no rows")
    result = pd.concat(chunks, ignore_index=True, copy=False)
    result.attrs["validation_manifest"] = {"sha256": digest.hexdigest(), "rows": len(result)}
    return result


def normalize_window_with_past_stats(
    values: np.ndarray,
    lookback_window: int,
    clip: float = 5.0,
    eps: float = 1e-5,
) -> np.ndarray:
    """Normalize a full training window using only historical lookback rows.

    The custom CSV dataset contains both historical context and future target
    rows in one window. Using statistics from the entire window leaks future
    information into training/validation. This helper mirrors the Qlib dataset
    behavior by computing mean/std strictly from the lookback segment, then
    applying those statistics to the full window.
    """
    x = np.asarray(values, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"values must be a 2D array, got shape {x.shape}")
    if lookback_window <= 0:
        raise ValueError("lookback_window must be positive")
    if lookback_window > x.shape[0]:
        raise ValueError(
            f"lookback_window={lookback_window} exceeds window length={x.shape[0]}"
        )

    past_x = x[:lookback_window]
    x_mean = np.mean(past_x, axis=0)
    x_std = np.std(past_x, axis=0)
    normalized = (x - x_mean) / (x_std + eps)
    return np.clip(normalized, -clip, clip).astype(np.float32, copy=False)
