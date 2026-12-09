"""Exact-byte, explicit-session input for the experimental variance pilot."""
from __future__ import annotations

import csv
from hashlib import sha256
from io import StringIO
import math
import re

import numpy as np

SESSION_LIMIT = 2_000_000
BAR_LIMIT = 64_000_000
MANIFEST_FIELDS = frozenset({
    "instrument_id", "asset_class", "calendar_id", "source", "rights_reference",
    "price_basis", "availability_basis", "data_kind", "interval_seconds",
    "aggregation_delay_seconds", "zero_policy", "sessions_sha256", "bars_sha256",
})


def _integer(text):
    if not re.fullmatch(r"-?[0-9]{1,12}", text):
        raise ValueError("timestamps must be integer UTC epoch seconds")
    return int(text)


def _rows(data, expected, digest, limit):
    if not isinstance(data, bytes) or not 0 < len(data) <= limit:
        raise ValueError("CSV bytes are absent or exceed the input budget")
    if sha256(data).hexdigest() != digest:
        raise ValueError("CSV SHA-256 mismatch")
    reader = csv.reader(StringIO(data.decode("utf-8"), newline=""), strict=True)
    if next(reader, None) != list(expected):
        raise ValueError(f"expected CSV header {expected}")
    for row in reader:
        if len(row) != len(expected):
            raise ValueError("CSV row does not match its header")
        yield row


def build_session_variance(sessions_csv, bars_csv, *, manifest):
    """Construct within-session realized variance from a complete declared grid.

    The manifest records caller declarations, not independent rights/calendar
    or availability verification. Each contiguous session starts with the
    first bar's open and then uses its scheduled bar closes. No overnight
    return, missing bar filling, or historical arrival inference is performed.
    The same input bytes are both hashed and parsed.
    """
    if not isinstance(manifest, dict) or set(manifest) != MANIFEST_FIELDS:
        raise ValueError("manifest fields do not match the session variance contract")
    for name in MANIFEST_FIELDS - {"interval_seconds", "aggregation_delay_seconds"}:
        if not isinstance(manifest[name], str) or not manifest[name].strip():
            raise ValueError(f"manifest {name} must be a nonempty string")
    interval, delay = manifest["interval_seconds"], manifest["aggregation_delay_seconds"]
    if type(interval) is not int or not 1 <= interval <= 86400:
        raise ValueError("interval_seconds must be a positive integer <= 86400")
    if type(delay) is not int or not 0 <= delay <= 86400:
        raise ValueError("aggregation_delay_seconds must be in [0, 86400]")
    if manifest["availability_basis"] not in ("observed", "assumed"):
        raise ValueError("availability_basis must distinguish observed and assumed clocks")
    if manifest["data_kind"] not in ("market", "synthetic") or manifest["zero_policy"] not in ("reject", "missing"):
        raise ValueError("data_kind and zero_policy must be explicit")
    sessions, expected = [], set()
    for row in _rows(sessions_csv, ("open_at", "close_at", "decision_at"),
                     manifest["sessions_sha256"], SESSION_LIMIT):
        start, close, decision = map(_integer, row)
        length = close - start
        if (length <= 0 or length % interval or decision < close
                or (sessions and (start < sessions[-1][1] or decision <= sessions[-1][2]
                                   or sessions[-1][2] >= close))):
            raise ValueError("sessions must be ordered non-overlapping aligned intervals")
        if len(expected) + length // interval > 1_000_000 or len(sessions) >= 10000:
            raise ValueError("declared session grid exceeds pilot budget")
        sessions.append((start, close, decision))
        expected.update(range(start + interval, close + 1, interval))
    if not sessions:
        raise ValueError("at least one declared session is required")
    bars = {}
    previous = None
    for row in _rows(bars_csv, ("close_at", "available_at", "open", "high", "low", "close"),
                     manifest["bars_sha256"], BAR_LIMIT):
        close, ready = map(_integer, row[:2])
        if close not in expected or (previous is not None and close <= previous) or ready < close:
            raise ValueError("bars must be ordered, unique, on-grid and delivered after close")
        o, h, l, c = map(float, row[2:])
        if not all(math.isfinite(v) and v > 0 for v in (o, h, l, c)) or h < max(o, c) or l > min(o, c):
            raise ValueError("invalid positive OHLC bar")
        bars[close] = (ready, o, c)
        previous = close
    variances, ready_times, reasons = [], [], []
    for start, close, decision in sessions:
        grid = range(start + interval, close + 1, interval)
        if any(t not in bars for t in grid):
            variances.append(float("nan"))
            ready_times.append(close)  # ignored for missing variance
            reasons.append("missing_bar")
            continue
        first = bars[start + interval][1]
        prices = np.array([first, *(bars[t][2] for t in grid)], dtype=np.float64)
        rv = float(np.square(np.diff(np.log(prices))).sum())
        if not math.isfinite(rv):
            raise ValueError("realized variance is nonfinite")
        if rv == 0 and manifest["zero_policy"] == "reject":
            raise ValueError("zero realized variance violates the registered policy")
        variances.append(rv if rv > 0 else float("nan"))
        ready_times.append(max(bars[t][0] for t in grid) + delay)
        reasons.append("observed" if rv > 0 else "zero_variance")
    return {"manifest": dict(manifest), "close_at": np.array([x[1] for x in sessions], dtype=np.int64),
            "decision_at": np.array([x[2] for x in sessions], dtype=np.int64),
            "available_at": np.array(ready_times, dtype=np.int64),
            "variance": np.array(variances), "session_status": reasons,
            "target_unit": "sum_squared_intraday_log_returns"}
