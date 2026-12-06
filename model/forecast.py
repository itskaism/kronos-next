"""Canonical path-level forecast representation; summaries never repair raw data."""
from dataclasses import dataclass
import json

import numpy as np
import pandas as pd

COLUMNS = ("open", "high", "low", "close", "volume", "amount")


def json_safe(value):
    """Reject non-JSON labels, NaN and infinity rather than stringifying them."""
    return json.loads(json.dumps(value, allow_nan=False, sort_keys=True))


@dataclass
class ForecastResult:
    raw_paths: np.ndarray
    repaired_paths: np.ndarray
    timestamps: tuple
    metadata: dict

    def __post_init__(self):
        self.raw_paths = np.asarray(self.raw_paths)
        self.repaired_paths = np.asarray(self.repaired_paths)
        shape = self.raw_paths.shape
        if len(shape) != 4 or shape[-1] != 6 or any(n <= 0 for n in shape):
            raise ValueError("Forecast paths must have shape [B,N,H,6] with positive dimensions.")
        if self.repaired_paths.shape != shape:
            raise ValueError("Raw and repaired path shapes differ.")
        for paths in (self.raw_paths, self.repaired_paths):
            if paths.dtype.kind not in "fi" or not np.isfinite(paths).all():
                raise ValueError("Forecast paths must be finite numeric arrays.")
        raw, repaired = self.raw_paths, self.repaired_paths
        if (not np.array_equal(repaired[..., (0, 3)], raw[..., (0, 3)])
                or not np.array_equal(repaired[..., 1], np.maximum.reduce([raw[..., 1], raw[..., 0], raw[..., 3]]))
                or not np.array_equal(repaired[..., 2], np.minimum.reduce([raw[..., 2], raw[..., 0], raw[..., 3]]))
                or not np.array_equal(repaired[..., 4:], np.maximum(raw[..., 4:], 0))):
            raise ValueError("Repaired paths must equal the per-path OHLC/nonnegative projection.")
        self.timestamps = tuple(pd.DatetimeIndex(t) for t in self.timestamps)
        if len(self.timestamps) != shape[0] or any(len(t) != shape[2] or t.hasnans or not t.is_unique
                or not t.is_monotonic_increasing for t in self.timestamps):
            raise ValueError("Timestamps must have exactly B ordered unique horizon indexes.")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dictionary.")
        self.metadata = json_safe(self.metadata)
        zones = [str(index.tz) if index.tz is not None else None for index in self.timestamps]
        if "forecast_timestamp_timezones" in self.metadata and self.metadata["forecast_timestamp_timezones"] != zones:
            raise ValueError("Timestamp timezone metadata does not match the actual indexes.")
        self.metadata["forecast_timestamp_timezones"] = zones

    def _paths(self, kind):
        if kind not in ("raw", "repaired"):
            raise ValueError("kind must be 'raw' or 'repaired'.")
        return self.raw_paths if kind == "raw" else self.repaired_paths

    def _batch(self, batch_index):
        if isinstance(batch_index, bool) or not isinstance(batch_index, (int, np.integer)) or not 0 <= batch_index < len(self.timestamps):
            raise ValueError("batch_index is out of range.")
        return int(batch_index)

    def mean_frame(self, batch_index=0, *, kind="repaired"):
        batch_index = self._batch(batch_index)
        return pd.DataFrame(self._paths(kind)[batch_index].mean(axis=0),
                            index=self.timestamps[batch_index], columns=COLUMNS)

    def quantile_frame(self, q, batch_index=0, *, kind="raw"):
        if not np.isscalar(q) or not np.isfinite(q) or not 0 <= q <= 1:
            raise ValueError("q must be a finite scalar in [0, 1].")
        batch_index = self._batch(batch_index)
        return pd.DataFrame(np.quantile(self._paths(kind)[batch_index], q, axis=0),
                            index=self.timestamps[batch_index], columns=COLUMNS)

    def volatility(self, *, kind="raw"):
        """Per-path population std of adjacent simple close returns (not annualized).

        A one-row horizon has no observed return and reports NaN, not zero risk.
        Nonpositive closes cannot support meaningful fractional-return volatility.
        """
        close = self._paths(kind)[..., 3].astype(np.float64)
        if np.any(close <= 0):
            raise ValueError("Volatility requires strictly positive closes.")
        if close.shape[-1] < 2:
            return np.full(close.shape[:2], np.nan)
        return np.std(close[..., 1:] / close[..., :-1] - 1, axis=-1)

    def _level(self, value, name):
        value = np.asarray(value, dtype=np.float64)
        if value.ndim == 0:
            value = np.full((self.raw_paths.shape[0], 1, 1), float(value))
        elif value.shape == (self.raw_paths.shape[0],):
            value = value[:, None, None]
        else:
            raise ValueError(f"{name} must be a scalar or one value per batch series.")
        if not np.isfinite(value).all():
            raise ValueError(f"{name} must be finite.")
        return value

    def first_touch(self, lower, upper, *, kind="repaired"):
        """First bar touching either barrier; OHLC cannot order a both-touch bar."""
        lower, upper = self._level(lower, "lower"), self._level(upper, "upper")
        if np.any(lower >= upper):
            raise ValueError("lower must be strictly below upper.")
        paths = self._paths(kind)
        down, up = paths[..., 2] <= lower, paths[..., 1] >= upper
        touched = down | up
        step = touched.argmax(axis=-1)
        exists = touched.any(axis=-1)
        first_down = np.take_along_axis(down, step[..., None], axis=-1)[..., 0]
        first_up = np.take_along_axis(up, step[..., None], axis=-1)[..., 0]
        outcome = np.where(first_down & first_up, "both", np.where(first_down, "lower", "upper"))
        return {"outcome": np.where(exists, outcome, "neither"), "step": np.where(exists, step, -1)}

    def excursions(self, reference, *, kind="repaired"):
        """Long-direction fractional MFE >=0 and MAE <=0 on each path."""
        reference = self._level(reference, "reference")
        if np.any(reference <= 0):
            raise ValueError("reference must be positive.")
        paths = self._paths(kind)
        return {"favorable": np.maximum((paths[..., 1] / reference - 1).max(axis=-1), 0),
                "adverse": np.minimum((paths[..., 2] / reference - 1).min(axis=-1), 0)}

    def to_dict(self):
        return json_safe({"schema_version": 1, "columns": list(COLUMNS),
                          "raw_paths": self.raw_paths.tolist(), "repaired_paths": self.repaired_paths.tolist(),
                          "timestamps": [[t.isoformat() for t in index] for index in self.timestamps],
                          "metadata": self.metadata})

    @classmethod
    def from_dict(cls, payload):
        keys = {"schema_version", "columns", "raw_paths", "repaired_paths", "timestamps", "metadata"}
        if not isinstance(payload, dict) or set(payload) != keys:
            raise ValueError("Invalid forecast payload fields.")
        if type(payload["schema_version"]) is not int or payload["schema_version"] != 1 or payload["columns"] != list(COLUMNS):
            raise ValueError("Unsupported forecast schema or columns.")
        payload = json_safe(payload)
        for name in ("raw_paths", "repaired_paths"):
            pending = [payload[name]]
            while pending:
                value = pending.pop()
                if isinstance(value, list):
                    pending.extend(value)
                elif type(value) not in (int, float):
                    raise ValueError("Forecast path leaves must be numbers, not booleans or other JSON types.")
        timestamps = payload["timestamps"]
        if not isinstance(timestamps, list) or any(not isinstance(row, list) or any(not isinstance(t, str) for t in row) for row in timestamps):
            raise ValueError("timestamps must be lists of ISO8601 strings.")
        metadata = payload["metadata"]
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be a dictionary.")
        zones = metadata.get("forecast_timestamp_timezones")
        if not isinstance(zones, list) or len(zones) != len(timestamps):
            raise ValueError("Canonical timestamp timezone metadata is required.")
        indexes = []
        for row, zone in zip(timestamps, zones):
            if zone is None:
                indexes.append(pd.DatetimeIndex(row))
            elif isinstance(zone, str):
                indexes.append(pd.DatetimeIndex(pd.to_datetime(row, utc=True)).tz_convert(zone))
            else:
                raise ValueError("Timestamp timezone must be a string or null.")
        result = cls(np.asarray(payload["raw_paths"]), np.asarray(payload["repaired_paths"]),
                     tuple(indexes), metadata)
        if result.to_dict() != payload:
            raise ValueError("Forecast payload is not canonical.")
        return result
