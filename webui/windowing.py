"""Prediction-window helpers for Kronos Web UI.

Keeping this logic separate makes it testable without loading Flask or model
weights, and avoids mixing historical backtest windows with true latest-data
future forecasts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


MAX_LOOKBACK = 2048
MAX_PRED_LEN = 4096
MAX_SAMPLE_COUNT = 5
MAX_SAMPLE_POINTS = 16384


def validate_prediction_size(lookback: int, pred_len: int, sample_count: int = 1) -> None:
    """Bound request work before timestamp or model buffers are allocated."""
    for name, value, maximum in (
        ("lookback", lookback, MAX_LOOKBACK),
        ("pred_len", pred_len, MAX_PRED_LEN),
        ("sample_count", sample_count, MAX_SAMPLE_COUNT),
    ):
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"{name} must be an integer between 1 and {maximum}")
    if sample_count * (lookback + pred_len) > MAX_SAMPLE_POINTS:
        raise ValueError(
            f"sample_count * (lookback + pred_len) must not exceed {MAX_SAMPLE_POINTS}"
        )

@dataclass
class PredictionWindow:
    x_df: pd.DataFrame
    x_timestamp: pd.Series
    y_timestamp: pd.Series
    prediction_type: str
    historical_start_idx: int
    actual_df: pd.DataFrame | None
    actual_data: list[dict]


def get_required_feature_columns(df: pd.DataFrame) -> list[str]:
    required = ["open", "high", "low", "close"]
    optional = [col for col in ["volume", "amount"] if col in df.columns]
    return required + optional


def _serialize_actual_rows(actual_df: pd.DataFrame | None) -> list[dict]:
    if actual_df is None or len(actual_df) == 0:
        return []
    actual_data = []
    for _, row in actual_df.iterrows():
        actual_data.append(
            {
                "timestamp": row["timestamps"].isoformat(),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]) if "volume" in row else None,
                "amount": float(row["amount"]) if "amount" in row else None,
            }
        )
    return actual_data


def infer_time_delta(timestamps: pd.Series) -> pd.Timedelta:
    if len(timestamps) < 2:
        return pd.Timedelta(hours=1)
    delta = timestamps.iloc[-1] - timestamps.iloc[-2]
    if pd.isna(delta) or delta <= pd.Timedelta(0):
        return pd.Timedelta(hours=1)
    return delta


WEEK_MINUTES = 7 * 24 * 60


def _week_place(index: pd.DatetimeIndex, step_minutes: int) -> np.ndarray:
    """Place of each stamp in the week on the series' own clock, in bars since Monday 00:00."""
    minutes = index.weekday.to_numpy() * 1440 + index.hour.to_numpy() * 60 + index.minute.to_numpy()
    return (minutes // step_minutes) % (WEEK_MINUTES // step_minutes)


def closed_week_places(timestamps: pd.Series, step_minutes: int) -> np.ndarray:
    """Places in the week the series passed without ever holding a bar (True = closed).

    A place is judged only if the series' span covers it; a series shorter than a week leaves the
    places outside its span open. A holiday does not close a place that traded in another week.
    """
    index = pd.DatetimeIndex(timestamps)
    places = WEEK_MINUTES // step_minutes
    traded = np.zeros(places, dtype=bool)
    traded[_week_place(index, step_minutes)] = True
    if index[-1] - index[0] >= pd.Timedelta(days=7):
        passed = np.ones(places, dtype=bool)
    else:
        first, last = _week_place(index[[0, -1]], step_minutes)
        position = np.arange(places)
        passed = (position >= first) & (position <= last) if first <= last else (position >= first) | (position <= last)
    return passed & ~traded


def future_timestamps(timestamps: pd.Series, pred_len: int, verified_timeframe: str | None = None) -> pd.Series:
    """Stamps of the next ``pred_len`` bars, on the verified bar cadence and the series' own trading week.

    The stamps are model input, so they must not name hours the series never trades. Rule: walk
    forward on the bar grid and skip every place in the week (weekday and time of day, on the series'
    own clock) that the series passed without ever holding a bar; see ``closed_week_places``. A series
    that trades around the clock, or one too short to show a closure, gets the plain cadence. This is
    the series' observed week, not an exchange calendar: it knows no future holiday. Cadences above
    one day (weekly, monthly) and cadences that do not divide the week are not filtered.
    """
    frequencies = {
        "M1": "1min", "M5": "5min", "M15": "15min", "M30": "30min",
        "H1": "1h", "H4": "4h", "D1": "1D", "W1": "7D",
        "1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min",
        "1h": "1h", "4h": "4h", "1d": "1D", "1w": "7D",
    }
    if verified_timeframe in {"MN1", "calendar_month"}:
        cadence = pd.offsets.MonthBegin(1)
    elif verified_timeframe in frequencies:
        cadence = pd.tseries.frequencies.to_offset(frequencies[verified_timeframe])
    else:
        cadence = infer_time_delta(timestamps)
    start = timestamps.iloc[-1] + cadence
    plain = pd.Series(pd.date_range(start=start, periods=pred_len, freq=cadence), name="timestamps")

    if isinstance(cadence, pd.offsets.MonthBegin):
        return plain
    step = pd.Timedelta(cadence)
    step_minutes = step // pd.Timedelta(minutes=1)
    if (step > pd.Timedelta(days=1) or step_minutes < 1 or step != pd.Timedelta(minutes=step_minutes)
            or WEEK_MINUTES % step_minutes or len(timestamps) < 2):
        return plain
    closed = closed_week_places(timestamps, int(step_minutes))
    if not closed.any():
        return plain

    kept, count = [], 0
    block = max(pred_len, 64)
    for _ in range(pred_len * len(closed) // block + 2):  # at least one place of every week is open
        candidates = pd.date_range(start=start, periods=block, freq=cadence)
        candidates = candidates[~closed[_week_place(candidates, int(step_minutes))]]
        kept.append(candidates)
        count += len(candidates)
        if count >= pred_len:
            break
        start = start + block * step
    stamps = kept[0].append(kept[1:])[:pred_len]
    return pd.Series(stamps, name="timestamps")


def normalize_start_date(start_date: str, timestamps: pd.Series) -> pd.Timestamp:
    """Interpret naive request dates as UTC, matching aware and naive inputs."""
    start = pd.Timestamp(start_date)
    if pd.isna(start):
        raise ValueError("Invalid prediction start date")
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    else:
        start = start.tz_convert("UTC")
    timezone = timestamps.dt.tz
    return start.tz_localize(None) if timezone is None else start.tz_convert(timezone)


def select_prediction_window(
    df: pd.DataFrame,
    lookback: int,
    pred_len: int,
    start_date: str | None = None,
    required_cols: Sequence[str] | None = None,
) -> PredictionWindow:
    """Select model input and target timestamps for Web UI prediction.

    If start_date is provided, the function returns a historical comparison
    window: first lookback rows after start_date are context and the next
    pred_len rows are actual comparison targets.

    If start_date is not provided, the function returns a true latest-data
    forecast window: last lookback rows are context and y_timestamp is generated
    after the final observed row. No actual_data is returned because the future
    is not present in the file.
    """
    validate_prediction_size(lookback, pred_len)
    if "timestamps" not in df.columns:
        raise ValueError("DataFrame must contain a timestamps column")
    if len(df) < lookback:
        raise ValueError(f"Insufficient data length, need at least {lookback} rows")

    required_cols = list(required_cols or get_required_feature_columns(df))

    if start_date:
        start_dt = normalize_start_date(start_date, df["timestamps"])
        start_mask = df["timestamps"] >= start_dt
        time_range_df = df.loc[start_mask]
        if len(time_range_df) < lookback + pred_len:
            raise ValueError(
                f"Insufficient data from start time {start_dt.strftime('%Y-%m-%d %H:%M')}, "
                f"need at least {lookback + pred_len} data points, currently only {len(time_range_df)} available"
            )
        x_slice = time_range_df.iloc[:lookback]
        actual_df = time_range_df.iloc[lookback : lookback + pred_len]
        y_timestamp = actual_df["timestamps"].reset_index(drop=True)
        historical_start_idx = int(start_mask.to_numpy().argmax())
        start_timestamp = time_range_df["timestamps"].iloc[0]
        end_timestamp = time_range_df["timestamps"].iloc[lookback + pred_len - 1]
        time_span = end_timestamp - start_timestamp
        prediction_type = (
            f"Kronos model prediction (historical comparison window: first {lookback} data points "
            f"for prediction, next {pred_len} data points for comparison, time span: {time_span})"
        )
    else:
        x_slice = df.iloc[-lookback:]
        actual_df = None
        y_timestamp = future_timestamps(
            df["timestamps"], pred_len,
            df.attrs.get("conditioning_timeframe") or df.attrs.get("timeframe"),
        )
        historical_start_idx = len(df) - lookback
        prediction_type = f"Kronos model prediction (latest {lookback} data points, future forecast)"

    return PredictionWindow(
        x_df=x_slice[required_cols],
        x_timestamp=x_slice["timestamps"].reset_index(drop=True),
        y_timestamp=y_timestamp,
        prediction_type=prediction_type,
        historical_start_idx=historical_start_idx,
        actual_df=actual_df,
        actual_data=_serialize_actual_rows(actual_df),
    )
