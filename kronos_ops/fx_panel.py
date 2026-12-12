"""Daily reference-price panel and purged cohorts for the FX risk experiment."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .local_io import read_regular_text_nofollow

TRAIN_CURRENCIES = ("Australia", "Canada", "Euro", "United Kingdom", "Japan", "Norway", "Brazil", "Mexico")
TRANSFER_CURRENCIES = ("New Zealand", "Sweden", "South Africa")
ALL_CURRENCIES = TRAIN_CURRENCIES + TRANSFER_CURRENCIES
EXCLUDED_CURRENCIES = (
    "Hong Kong", "China", "Malaysia", "Denmark", "Singapore", "Switzerland", "India",
    "Taiwan", "Thailand", "South Korea", "Venezuela",
)
HORIZONS = (1, 5, 22)
HISTORY = 22
BRENT_LAG = 5
DEFAULT_VARIANCE_FLOOR = 1e-6
SENSITIVITY_FLOORS = (1e-8, 1e-4)
CUTOFF_DATE = "2025-12-31"
FEATURE_CHANNELS = ("return", "abs_return", "log_v", "log_mean_v5", "log_mean_v22")
SPLIT_BOUNDS = {
    "baseline_bootstrap": ("2000-01-01", "2004-12-31"),
    "baseline_fit": ("2000-01-01", "2019-12-31"),
    "train": ("2005-01-01", "2019-12-31"),
    "val": ("2020-01-01", "2022-12-31"),
    "audit_in_universe": ("2023-01-01", CUTOFF_DATE),
    "audit_transfer": ("2023-01-01", CUTOFF_DATE),
    "transfer_adaptation_fit": ("2000-01-01", "2019-12-31"),
}


def _check_date(value):
    if not isinstance(value, str) or len(value) != 10 or date.fromisoformat(value).isoformat() != value:
        raise ValueError("expected a YYYY-MM-DD date")


def filter_csv_by_max_date(path_or_text, max_date=CUTOFF_DATE, *, date_column="Date"):
    """Filter the leading ISO date before parsing any CSV records, preserving line endings."""
    _check_date(max_date)
    if max_date > CUTOFF_DATE:
        raise ValueError(f"max_date exceeds the frozen cutoff {CUTOFF_DATE}")
    if isinstance(path_or_text, str) and ("\n" in path_or_text or "\r" in path_or_text):
        text = path_or_text
    else:
        text = read_regular_text_nofollow(Path(path_or_text))
        if text is None:
            raise FileNotFoundError(path_or_text)
    lines = StringIO(text, newline="")
    header = lines.readline()
    if not header.startswith(date_column + ","):
        raise ValueError(f"expected leading CSV column {date_column!r}")
    kept = [header]
    excluded = 0
    for line in lines:
        stamp = line[:10]
        _check_date(stamp)
        if line[10:11] != ",":
            raise ValueError("expected leading YYYY-MM-DD field")
        if stamp <= max_date:
            kept.append(line)
        else:
            excluded += 1
    filtered = "".join(kept)
    stats = {"kept_rows": len(kept) - 1, "excluded_rows": excluded}
    return filtered, sha256(filtered.encode("utf-8")).hexdigest(), stats


def _read_prices(source, max_date, currencies=None):
    text, digest, stats = filter_csv_by_max_date(source, max_date)
    frame = pd.read_csv(StringIO(text), dtype=str, na_filter=False)
    field = "Price" if currencies is None else "Exchange rate"
    keys = ["Date"] if currencies is None else ["Date", "Country"]
    if not isinstance(frame.index, pd.RangeIndex) or not set(keys + [field]).issubset(frame.columns):
        raise ValueError(f"expected CSV columns {keys + [field]}")
    if frame.duplicated(keys).any():
        raise ValueError(f"duplicate {keys} price")
    if currencies is not None:
        if not frame["Country"].isin(ALL_CURRENCIES + EXCLUDED_CURRENCIES).all():
            raise ValueError("unknown FX currency")
        frame = frame.loc[frame["Country"].isin(currencies)]
    frame = frame.loc[frame[field] != ""]
    prices = frame.set_index(keys)[field].astype(np.float64)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError(f"{field} must be positive and finite")
    return prices, {"sha256": digest, **stats}


def _features(prices, multiplier, floor):
    returns = multiplier * np.diff(np.log(prices), axis=0, prepend=np.nan)
    variance = np.square(returns) + floor
    features = np.full((*returns.shape, len(FEATURE_CHANNELS)), np.nan)
    features[..., 0] = returns
    features[..., 1] = np.abs(returns)
    features[..., 2] = np.log(variance)
    for channel, width in ((3, 5), (4, HISTORY)):
        if len(variance) >= width:
            means = sliding_window_view(variance, width, axis=0).mean(axis=-1)
            features[width - 1:, ..., channel] = np.log(means)
    return features, variance


def _lagged_brent(prices, dates, lag, floor):
    prices = prices.sort_index()
    raw, _ = _features(prices.to_numpy(), 100.0, floor)
    aligned = np.full((len(dates), len(FEATURE_CHANNELS)), np.nan)
    if lag < len(dates):
        source = prices.index.get_indexer(dates[:len(dates) - lag])
        available = source >= 0
        aligned[lag:][available] = raw[source[available]]
    return aligned


def _standardize(features, training):
    observed = np.isfinite(features)
    sample = training.reshape(-1, len(FEATURE_CHANNELS))
    if not np.isfinite(sample).any(axis=0).all():
        raise ValueError("each channel needs observed training sessions for standardization")
    mean = np.nanmean(sample, axis=0)
    std = np.nanstd(sample, axis=0)
    std[std == 0] = 1.0
    grid = ((features - mean) / std).astype(np.float32)
    grid[~observed] = 0.0
    return grid, observed, {"mean": mean, "std": std}


def _global_factor(har, n_train, sessions, instruments):
    """Use contemporaneous observed peers, regardless of their future label availability."""
    train = har[:, :n_train]
    factor = np.full((len(sessions), 3), np.nan)
    for i in range(n_train + 1):
        rows = instruments == i if i < n_train else instruments >= n_train
        if not rows.any():
            continue
        available = np.isfinite(train[..., -1])
        if i < n_train:
            available[:, i] = False
        count = available.sum(axis=1, keepdims=True)
        total = train.sum(axis=1, where=available[..., None])
        means = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
        factor[rows] = means[sessions[rows]]
    return factor


def _windows(clock, currencies, n_train, features, variance):
    # A complete final channel certifies the other four channels on that session.
    complete = np.isfinite(features[..., -1])
    valid = np.zeros_like(complete)
    longest = HORIZONS[-1]
    if len(clock) >= HISTORY + longest:
        history = sliding_window_view(complete, HISTORY, axis=0).all(axis=-1)
        future = sliding_window_view(np.isfinite(variance), longest, axis=0).all(axis=-1)
        valid[HISTORY - 1:-longest] = history[:-longest] & future[HISTORY:]
    t, i = np.nonzero(valid)
    ahead = t[:, None] + np.arange(1, longest + 1)
    path = np.cumsum(features[ahead, i[:, None], 0], axis=1)
    future_v = variance[ahead, i[:, None]]
    actual = np.column_stack([future_v[:, :h].mean(axis=1) for h in HORIZONS])
    ref_range = np.column_stack([
        path[:, :h].max(axis=1, initial=0) - path[:, :h].min(axis=1, initial=0)
        for h in HORIZONS
    ])
    horizons = np.asarray(HORIZONS)
    cumulative = path[:, horizons - 1]
    har = features[..., 2:]
    scale = np.sqrt(np.exp(har[t, i, -1:]) * horizons)
    return {
        "session_index": t, "currency_index": i, "currency": np.asarray(currencies)[i],
        "origin": clock[t], "label_ends": clock[t[:, None] + horizons],
        "har_features": har[t, i], "global_factor": _global_factor(har, n_train, t, i),
        "variance": actual, "cum_return": cumulative, "causal_scale": scale,
        "norm_return": cumulative / scale, "downside": (cumulative < -scale).astype(np.float64),
        "ref_range": ref_range,
    }


def _epoch(stamp):
    return np.datetime64(stamp, "s").astype(np.int64)


def _split_windows(rows, n_train, n_transfer):
    splits, metadata = {}, {}
    is_transfer = rows["currency_index"] >= n_train
    for name, (start, end) in SPLIT_BOUNDS.items():
        transfer = name in ("transfer_adaptation_fit", "audit_transfer")
        eligible = ((is_transfer == transfer) & (rows["origin"] >= _epoch(start))
                    & (rows["label_ends"][:, -1] <= _epoch(end)))
        indices = np.flatnonzero(eligible)
        if name in ("val", "audit_in_universe", "audit_transfer"):
            dates = rows["session_index"][indices]
            expected = n_transfer if transfer else n_train
            balanced = np.bincount(dates)[dates] == expected
            indices = indices[balanced]
        splits[name] = {key: values[indices] for key, values in rows.items()}
        metadata[name] = {
            "rows": len(indices), "dropped_incomplete_date_rows": int(eligible.sum()) - len(indices),
        }
    return splits, metadata


def load_fx_panel(fx_source, brent_source, *, max_date=CUTOFF_DATE, variance_floor=DEFAULT_VARIANCE_FLOOR,
                  train_currencies=TRAIN_CURRENCIES, transfer_currencies=TRANSFER_CURRENCIES,
                  brent_lag=BRENT_LAG):
    """Load time-major FX [session, currency, channel] and Brent [session, channel] grids.

    Standardized float32 grids store zero at masked entries. Gather the 22 rows ending
    at each split's session_index; currency_index addresses the target stream. Only
    the validation and audit cohorts require every currency on the same date.
    """
    train, transfer = tuple(train_currencies), tuple(transfer_currencies)
    currencies = train + transfer
    if not train or len(set(currencies)) != len(currencies):
        raise ValueError("expected nonempty training set and no duplicate or overlapping currencies")
    if not set(train).issubset(TRAIN_CURRENCIES) or not set(transfer).issubset(TRANSFER_CURRENCIES):
        raise ValueError("unknown, excluded or wrong-cohort currency")
    if not np.isfinite(variance_floor) or variance_floor <= 0:
        raise ValueError("variance_floor must be positive and finite")
    if type(brent_lag) is not int or brent_lag < 0:
        raise ValueError("brent_lag must be a nonnegative integer")
    fx, fx_stats = _read_prices(fx_source, max_date, currencies)
    brent, brent_stats = _read_prices(brent_source, max_date)
    marks = fx.unstack("Country").reindex(columns=currencies).sort_index()
    marks = marks.loc[SPLIT_BOUNDS["baseline_fit"][0]:].dropna(subset=list(train), how="all")
    clock = marks.index.to_numpy(dtype="datetime64[s]").astype(np.int64)
    features, variance = _features(marks.to_numpy(), -100.0, variance_floor)
    oil = _lagged_brent(brent, marks.index, brent_lag, variance_floor)
    start, end = SPLIT_BOUNDS["train"]
    training = (clock >= _epoch(start)) & (clock <= _epoch(end))
    fx_grid, fx_mask, fx_scaler = _standardize(features, features[training, :len(train)])
    oil_grid, oil_mask, oil_scaler = _standardize(oil, oil[training])
    rows = _windows(clock, currencies, len(train), features, variance)
    splits, metadata = _split_windows(rows, len(train), len(transfer))
    return {
        "currencies": currencies, "train_currencies": train, "transfer_currencies": transfer,
        "sessions": clock, "horizons": HORIZONS, "variance_floor": variance_floor,
        "brent_lag": brent_lag, "max_date": max_date,
        "sources": {"fx": fx_stats, "brent": brent_stats},
        "fx_features": features, "variance_grid": variance, "brent_features": oil,
        "fx_std_grid": fx_grid, "fx_obs_grid": fx_mask, "fx_scaler": fx_scaler,
        "brent_std_grid": oil_grid, "brent_obs_grid": oil_mask, "brent_scaler": oil_scaler,
        "splits": splits, "split_metadata": metadata,
    }
