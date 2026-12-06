from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data_contract import file_sha256, parse_research_timestamps, require_same_clock
from .config_hash import hash_mapping


def _iso(ts: pd.Timestamp) -> str | None:
    if pd.isna(ts):
        return None
    return pd.Timestamp(ts).to_pydatetime().isoformat()


def _split_summary(timestamps: pd.Series, mask: pd.Series, window: int) -> dict:
    split_ts = timestamps[mask]
    rows = int(len(split_ts))
    return {
        "start": _iso(split_ts.iloc[0]) if rows else None,
        "end": _iso(split_ts.iloc[-1]) if rows else None,
        "rows": rows,
        "samples": max(0, rows - window + 1),
    }


def build_time_split_manifest(
    data_path: str | Path,
    *,
    train_end: str,
    val_end: str,
    lookback_window: int,
    predict_window: int,
    timestamp_col: str = "timestamps",
    test_end: str | None = None,
    label_end_col: str | None = None,
    source_timezone: str | None = None,
) -> dict:
    """Build a deterministic timestamp-based split manifest for market data.

    Split boundaries are inclusive at their end timestamps and exclusive at the
    next split's start, so train/validation/test windows cannot overlap by row.
    """
    if lookback_window <= 0:
        raise ValueError("lookback_window must be positive")
    if predict_window <= 0:
        raise ValueError("predict_window must be positive")

    path = Path(data_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Market data file not found: {path}")
    source_hash = file_sha256(path)

    df = pd.read_csv(path)
    if timestamp_col not in df.columns:
        raise ValueError(f"Missing timestamp column: {timestamp_col}")
    timestamps = pd.Series(parse_research_timestamps(df[timestamp_col], source_timezone=source_timezone), index=df.index)
    if timestamps.isna().any():
        raise ValueError(f"Column {timestamp_col!r} contains invalid timestamps")
    if timestamps.duplicated().any():
        raise ValueError(f"Column {timestamp_col!r} contains duplicate timestamps")
    if not timestamps.is_monotonic_increasing:
        raise ValueError(f"Column {timestamp_col!r} must be strictly increasing")

    boundaries = parse_research_timestamps([train_end, val_end] + ([test_end] if test_end is not None else []), source_timezone=source_timezone)
    require_same_clock(timestamps, boundaries)
    train_end_ts, val_end_ts = boundaries[:2]
    test_end_ts = boundaries[2] if test_end is not None else None
    if pd.isna(train_end_ts) or pd.isna(val_end_ts) or (test_end_ts is not None and pd.isna(test_end_ts)):
        raise ValueError("split boundaries must be valid timestamps")
    if train_end_ts >= val_end_ts:
        raise ValueError("train_end must be before val_end")
    if test_end_ts is not None and val_end_ts >= test_end_ts:
        raise ValueError("val_end must be before test_end")

    window = lookback_window + predict_window + 1
    train_mask = timestamps <= train_end_ts
    val_mask = (timestamps > train_end_ts) & (timestamps <= val_end_ts)
    test_mask = timestamps > val_end_ts
    if test_end_ts is not None:
        test_mask = test_mask & (timestamps <= test_end_ts)

    splits = {
        "train": _split_summary(timestamps, train_mask, window),
        "val": _split_summary(timestamps, val_mask, window),
        "test": _split_summary(timestamps, test_mask, window),
    }
    labels = timestamps.shift(-predict_window)
    if label_end_col is not None:
        if label_end_col not in df:
            raise ValueError(f"Missing label end column: {label_end_col}")
        declared = pd.Series(parse_research_timestamps(df[label_end_col], source_timezone=source_timezone), index=df.index)
        require_same_clock(timestamps, declared)
        if declared.isna().any() or (declared < timestamps).any():
            raise ValueError("label ends must be valid and at or after origins")
        labels = pd.concat([labels, declared], axis=1).max(axis=1)
    for name, mask, boundary in (
        ("train", train_mask, train_end_ts),
        ("val", val_mask, val_end_ts),
        ("test", test_mask, test_end_ts or timestamps.iloc[-1]),
    ):
        positions = list(df.index[mask])
        candidates = positions[lookback_window:len(positions) - predict_window] if len(positions) >= window else []
        eligible = [int(i) for i in candidates if labels.iloc[i] <= boundary]
        splits[name]["origin_indices"] = eligible
        splits[name]["purged_label_overlap"] = len(candidates) - len(eligible)
        splits[name]["samples"] = len(eligible)
        splits[name]["origin_label_hash"] = hash_mapping({
            "pairs": [[_iso(timestamps.iloc[i]), _iso(labels.iloc[i])] for i in eligible]
        })
    if splits["train"]["rows"] == 0:
        raise ValueError("Time split produced an empty train split")
    if splits["val"]["rows"] == 0:
        raise ValueError("Time split produced an empty validation split")
    if splits["train"]["samples"] == 0:
        raise ValueError("train split has no usable windowed samples")
    if splits["val"]["samples"] == 0:
        raise ValueError("validation split has no usable windowed samples")
    if file_sha256(path) != source_hash:
        raise ValueError("source changed during split planning")

    return {
        "path": str(path),
        "sha256": source_hash,
        "rows": int(len(df)),
        "timestamp_col": timestamp_col,
        "timestamp_timezone": str(timestamps.dt.tz) if timestamps.dt.tz is not None else "floating_unknown",
        "source_timezone": source_timezone,
        "lookback_window": lookback_window,
        "predict_window": predict_window,
        "window": window,
        "splits": splits,
        "label_end_col": label_end_col,
        "label_policy": "max(explicit_label_end, forecast_horizon_end) within split",
    }
