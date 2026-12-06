from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from .asset_metadata import AssetClass, InstrumentSpec, validate_instrument_metadata
from .local_io import file_sha256, read_regular_bytes_nofollow
from .config_hash import hash_mapping

__all__ = ["file_sha256", "load_market_csv", "validate_market_csv"]

DEFAULT_REQUIRED_COLUMNS = ["timestamps", "open", "high", "low", "close"]
NON_NEGATIVE_COLUMNS = ["volume", "amount"]


def _resolve_instrument_spec(
    instrument_spec: InstrumentSpec | None,
    asset_class: AssetClass | str | None,
    instrument_id: str | None,
    calendar_id: str | None,
    metadata: Mapping[str, Any] | None,
) -> InstrumentSpec | None:
    kwargs_present = any(
        value is not None for value in (asset_class, instrument_id, calendar_id, metadata)
    )
    if instrument_spec is not None:
        if kwargs_present:
            raise ValueError(
                "validate_market_csv: instrument_spec conflicts with asset_class/"
                "instrument_id/calendar_id/metadata kwargs; pass one or the other"
            )
        return instrument_spec
    if not kwargs_present:
        return None
    missing = [
        name
        for name, value in (
            ("asset_class", asset_class),
            ("instrument_id", instrument_id),
            ("calendar_id", calendar_id),
        )
        if value is None
    ]
    if missing:
        raise ValueError(
            f"validate_market_csv: asset metadata kwargs missing required fields: {missing}"
        )
    return InstrumentSpec(
        instrument_id=str(instrument_id),
        asset_class=asset_class,
        calendar_id=str(calendar_id),
        metadata=dict(metadata or {}),
    )


def _parse_expected_delta(expected_freq: str | None) -> pd.Timedelta | None:
    if expected_freq is None:
        return None
    try:
        return pd.Timedelta(pd.tseries.frequencies.to_offset(expected_freq))
    except ValueError as exc:
        raise ValueError(f"Invalid expected frequency: {expected_freq!r}") from exc


def _iso(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).to_pydatetime().isoformat()

def parse_research_timestamps(values: Iterable, *, source_timezone: str | None = None) -> pd.DatetimeIndex:
    """Preserve floating clocks; normalize only aware or explicitly localized time."""
    if (isinstance(values, (pd.Series, pd.DatetimeIndex))
            and isinstance(values.dtype, pd.DatetimeTZDtype) and len(values)):
        index = pd.DatetimeIndex(values)
        if index.hasnans:
            raise ValueError("contains invalid timestamps")
        return pd.DatetimeIndex(index.as_unit("ns").asi8, tz="UTC")
    try:
        stamps = [pd.Timestamp(value) for value in values]
    except (ValueError, TypeError) as exc:
        raise ValueError("contains invalid timestamps") from exc
    if any(pd.isna(stamp) for stamp in stamps):
        raise ValueError("contains invalid timestamps")
    awareness = {stamp.tzinfo is not None for stamp in stamps}
    if len(awareness) > 1:
        raise ValueError("mixed naive/aware timestamps are not permitted")
    if awareness == {True}:
        return pd.DatetimeIndex([stamp.tz_convert("UTC") for stamp in stamps])
    index = pd.DatetimeIndex(stamps)
    if source_timezone is not None:
        return index.tz_localize(source_timezone, ambiguous="raise", nonexistent="raise").tz_convert("UTC")
    return index


def require_same_clock(*values: Iterable) -> None:
    clocks = {pd.DatetimeIndex(value).tz is not None for value in values if len(value)}
    if len(clocks) > 1:
        raise ValueError("cannot compare floating naive timestamps with timezone-aware timestamps")



def load_market_csv(
    path: str | Path,
    *,
    timestamp_col: str = "timestamps",
    required_columns: Iterable[str] | None = None,
    expected_freq: str | None = None,
    instrument_spec: InstrumentSpec | None = None,
    asset_class: AssetClass | str | None = None,
    instrument_id: str | None = None,
    calendar_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    as_of: str | None = None,
    timestamp_semantics: str = "close",
    bar_duration: str | None = None,
    available_at_col: str | None = None,
    expected_timestamps: Iterable[str] | None = None,
    gap_policy: str = "reject",
    source_timezone: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Load a stable OHLC CSV snapshot and return its frame and data manifest.

    This is intentionally CPU-only and dependency-light so bad datasets are
    rejected before any GPU work starts.

    Optional asset metadata may be supplied either as a fully-formed
    ``InstrumentSpec`` or as flat ``asset_class``/``instrument_id``/
    ``calendar_id``/``metadata`` kwargs. When provided, per-asset-class
    required fields are enforced and the resulting manifest records
    ``asset_class``, ``instrument_id``, ``calendar_id``, and ``metadata``.
    Closed-bar/PIT checks are opt-in via ``as_of``; their absence is recorded
    as unknown, never presented as proven. No rows are silently filtered.
    """
    spec = _resolve_instrument_spec(
        instrument_spec=instrument_spec,
        asset_class=asset_class,
        instrument_id=instrument_id,
        calendar_id=calendar_id,
        metadata=metadata,
    )
    if spec is not None:
        validate_instrument_metadata(spec)

    csv_path = Path(path).expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"Market data file not found: {csv_path}")
    payload = read_regular_bytes_nofollow(csv_path)
    if payload is None:
        raise FileNotFoundError(f"Market data file not found: {csv_path}")
    source_hash = sha256(payload).hexdigest()

    required = list(required_columns or DEFAULT_REQUIRED_COLUMNS)
    if timestamp_col not in required:
        required = [timestamp_col] + required

    with BytesIO(payload) as snapshot:
        df = pd.read_csv(snapshot, compression=pd.io.common.infer_compression(str(csv_path), "infer"))
    del payload
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df.empty:
        raise ValueError("Market data CSV is empty")
    if timestamp_semantics not in {"open", "close"}:
        raise ValueError("timestamp_semantics must be open or close")
    if gap_policy not in {"reject", "report"}:
        raise ValueError("gap_policy must be reject or report")

    timestamps = pd.Series(parse_research_timestamps(df[timestamp_col], source_timezone=source_timezone), index=df.index)
    if timestamps.isna().any():
        raise ValueError(f"Column {timestamp_col!r} contains invalid timestamps")
    if timestamps.duplicated().any():
        duplicate_rows = df.assign(_timestamp=timestamps)
        for _, group in duplicate_rows.groupby("_timestamp"):
            if len(group) > 1 and len(group.drop(columns=[timestamp_col]).drop_duplicates()) > 1:
                raise ValueError(f"Column {timestamp_col!r} contains contradictory duplicate timestamps")
        raise ValueError(f"Column {timestamp_col!r} contains duplicate timestamps")
    if not timestamps.is_monotonic_increasing:
        raise ValueError(f"Column {timestamp_col!r} must be strictly increasing")
    cutoff = parse_research_timestamps([as_of], source_timezone=source_timezone)[0] if as_of is not None else None
    if cutoff is not None:
        require_same_clock(timestamps, [cutoff])
    close_times = timestamps
    if timestamp_semantics == "open":
        if bar_duration is None:
            raise ValueError("open timestamps require explicit bar_duration")
        duration = pd.Timedelta(bar_duration)
        if pd.isna(duration) or duration <= pd.Timedelta(0):
            raise ValueError("bar_duration must be positive")
        close_times = timestamps + duration
    if cutoff is not None and (close_times > cutoff).any():
        raise ValueError("closed-bar cutoff violated: source contains unclosed bars")
    if available_at_col is not None:
        if available_at_col not in df:
            raise ValueError(f"Missing availability column: {available_at_col}")
        availability = pd.Series(parse_research_timestamps(df[available_at_col], source_timezone=source_timezone), index=df.index)
        require_same_clock(timestamps, availability)
        if availability.isna().any() or (availability < close_times).any():
            raise ValueError("availability must be valid and no earlier than bar close")
        if cutoff is not None and (availability > cutoff).any():
            raise ValueError("point-in-time cutoff violated: data unavailable at as_of")

    numeric_columns = [column for column in required if column != timestamp_col]
    numeric_df = df[numeric_columns].apply(pd.to_numeric, errors="coerce")
    if numeric_df.isna().any().any():
        raise ValueError("Required numeric market columns contain NaN or non-numeric values")
    if not np.isfinite(numeric_df.to_numpy(dtype=float)).all():
        raise ValueError("Required numeric market columns contain non-finite values")

    open_values = numeric_df["open"]
    high_values = numeric_df["high"]
    low_values = numeric_df["low"]
    close_values = numeric_df["close"]
    invalid_range = high_values < low_values
    if invalid_range.any():
        first_bad = int(invalid_range[invalid_range].index[0])
        raise ValueError(f"OHLC invariant failed at row {first_bad}: high is below low")

    invalid_ohlc = (high_values < pd.concat([open_values, close_values], axis=1).max(axis=1)) | (
        low_values > pd.concat([open_values, close_values], axis=1).min(axis=1)
    )
    if invalid_ohlc.any():
        first_bad = int(invalid_ohlc[invalid_ohlc].index[0])
        raise ValueError(f"OHLC invariant failed at row {first_bad}")

    for column in NON_NEGATIVE_COLUMNS:
        if column in df.columns:
            values = pd.to_numeric(df[column], errors="coerce")
            if values.isna().any():
                raise ValueError(f"Column {column!r} contains NaN or non-numeric values")
            if not np.isfinite(values.to_numpy(dtype=float)).all():
                raise ValueError(f"Column {column!r} contains non-finite values")
            if (values < 0).any():
                first_bad = int(values[values < 0].index[0])
                raise ValueError(f"Column {column!r} must be non-negative; failed at row {first_bad}")

    expected_delta = _parse_expected_delta(expected_freq)
    if expected_delta is not None and expected_delta <= pd.Timedelta(0):
        raise ValueError("expected_freq must be positive")
    gaps = []
    missing_timestamps: list[str] = []
    unexpected_timestamps: list[str] = []
    if expected_timestamps is not None:
        schedule = parse_research_timestamps(expected_timestamps, source_timezone=source_timezone)
        require_same_clock(timestamps, schedule)
        if schedule.empty or schedule.hasnans or not schedule.is_unique or not schedule.is_monotonic_increasing:
            raise ValueError("expected_timestamps must be a nonempty ordered unique calendar schedule")
        observed = pd.DatetimeIndex(timestamps)
        missing_timestamps = [ts.isoformat() for ts in schedule.difference(observed)]
        unexpected_timestamps = [ts.isoformat() for ts in observed.difference(schedule)]
    elif expected_delta is not None:
        for row in range(1, len(timestamps)):
            delta = timestamps.iloc[row] - timestamps.iloc[row - 1]
            if delta != expected_delta:
                gaps.append({"previous": _iso(timestamps.iloc[row - 1]), "next": _iso(timestamps.iloc[row]), "delta": str(delta)})
    gap_count = len(gaps) + len(missing_timestamps) + len(unexpected_timestamps)
    if gap_count and gap_policy == "reject":
        raise ValueError(f"Timestamp gap detected: {gap_count} calendar/frequency discrepancies")
    canonical = df.copy()
    canonical[timestamp_col] = timestamps.map(lambda ts: ts.isoformat())
    content_hash = sha256(canonical.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()
    quality = {
        "schema_version": 1, "content_hash": content_hash,
        "as_of": cutoff.isoformat() if cutoff is not None else None,
        "timestamp_semantics": timestamp_semantics, "bar_duration": bar_duration,
        "timestamp_timezone": str(timestamps.dt.tz) if timestamps.dt.tz is not None else "floating_unknown",
        "source_timezone": source_timezone,
        "closed_bar_status": "verified" if cutoff is not None and timestamps.dt.tz is not None else "unknown",
        "availability_status": "verified" if cutoff is not None and available_at_col is not None and timestamps.dt.tz is not None else "unknown",
        "available_at_col": available_at_col,
        "calendar_status": "explicit_schedule" if expected_timestamps is not None else ("fixed_frequency" if expected_delta is not None else "unknown"),
        "calendar_id": spec.calendar_id if spec is not None else None,
        "expected_schedule_hash": hash_mapping({"timestamps": [ts.isoformat() for ts in schedule]}) if expected_timestamps is not None else None,
        "gap_policy": gap_policy, "gaps": gaps, "missing_timestamps": missing_timestamps,
        "unexpected_timestamps": unexpected_timestamps, "gap_count": gap_count,
        "status": "issues" if gap_count else "no_detected_issues",
    }
    quality["report_hash"] = hash_mapping(quality)
    if file_sha256(csv_path) != source_hash:
        raise ValueError("source changed during validation")

    manifest: dict[str, Any] = {
        "path": str(csv_path),
        "sha256": source_hash,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "timestamp_col": timestamp_col,
        "timestamp_timezone": quality["timestamp_timezone"],
        "source_timezone": source_timezone,
        "timestamp_start": _iso(timestamps.iloc[0]),
        "timestamp_end": _iso(timestamps.iloc[-1]),
        "expected_freq": expected_freq,
        "gap_count": gap_count,
        "content_hash": content_hash,
        "quality_report": quality,
    }
    if spec is not None:
        manifest["asset_class"] = spec.asset_class.value
        manifest["instrument_id"] = spec.instrument_id
        manifest["calendar_id"] = spec.calendar_id
        manifest["metadata"] = dict(spec.metadata)
    return df, manifest


def validate_market_csv(path: str | Path, **validation_options: Any) -> dict:
    """Validate one stable CSV snapshot and return only its reproducible manifest."""
    _, manifest = load_market_csv(path, **validation_options)
    return manifest
