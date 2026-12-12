"""Causal five-minute microstructure, next-session risk and daily carry cohorts."""
from __future__ import annotations

import csv
from datetime import date
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import islice
from pathlib import Path
import re

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

from .intraday_rv_panel import (
    CORE_BARS, CORE_END_SEC, CORE_START_SEC, CUTOFF_DATE, CUTOFF_EPOCH, HISTORY, NATIVE_BARS,
    _coverage_audit, _ewma, _origin_rows, _purged_index, compute_session_metrics,
)
from .local_io import parse_json_strict, read_regular_bytes_nofollow

CRYPTO_INSTRUMENTS = (
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "LTCUSDT", "ADAUSDT",
    "LINKUSDT", "DOGEUSDT", "AVAXUSDT", "DOTUSDT", "UNIUSDT", "ATOMUSDT", "NEARUSDT",
)
GOLD_INSTRUMENT = "XAUUSD"
E4_RISK_GOLD_SPLITS = {
    "fit": ("2013-01-01", "2018-12-31"), "neural_fit": ("2015-01-01", "2018-12-31"),
    "val": ("2019-01-01", "2019-12-31"), "pre_audit": ("2013-01-01", "2019-12-31"),
    "audit": ("2020-01-01", CUTOFF_DATE),
}
E4_RISK_CRYPTO_SPLITS = {
    "fit": ("2021-01-01", "2022-12-31"), "neural_fit": ("2021-01-01", "2022-12-31"),
    "val": ("2023-01-01", "2023-06-30"), "pre_audit": ("2021-01-01", "2023-06-30"),
    "audit": ("2023-07-01", CUTOFF_DATE),
}
E4_ALPHA_SPLITS = {
    "fit": ("2022-01-01", "2023-12-31"), "val": ("2024-01-01", "2024-06-30"),
    "pre_audit": ("2022-01-01", "2024-06-30"), "audit": ("2024-07-01", CUTOFF_DATE),
}
GOLD_MICRO_FEATURES = (
    "d_rel_spread", "rel_spread_max_ratio", "rel_spread_close_ratio", "d_ticks", "d_rv_per_tick",
    "d_spread_over_vol", "zero_tick_min_frac", "rv_ask_minus_bid_asym",
)
CRYPTO_MICRO_FEATURES = (
    "last_funding", "abs_funding", "delta_funding", "prem_mean", "prem_abs_mean", "prem_std", "prem_close",
    "i_perp", "u_perp", "i_spot", "u_spot", "i_spot_minus_perp", "d_trades", "log_perp_spot_vol",
    "d_vol_per_trade",
)
ALPHA_FEATURE_NAMES = (
    "funding_24h", "funding_7d", "prem_24h", "prem_7d", "ofi_spot_minus_perp_24h",
    "ofi_spot_minus_perp_7d", "u_perp_24h", "d24h_log_oi", "d7d_log_oi", "funding_x_oi_growth",
    "log_perp_spot_vol", "ret_1d", "ret_7d", "log_rv22",
)

_DAY = 86400
_STEP = 300
_CSV_LIMIT = 512 * 1024 * 1024
_GOLD = ("close_at,mid_open,mid_high,mid_low,mid_close,bid_close,ask_close,ticks,spread_mean,spread_max,"
         "spread_close,zero_tick_mins")
_SPOT = "close_at,open,high,low,close,quote_volume,trades,taker_buy_quote_vol"
_PERP = _SPOT + ",mark_open,mark_close,prem_close"
_FUNDING = "calc_time,interval_hours,funding_rate,mark_price"
_METRICS = "date_epoch,snapshot_at,open_interest,open_interest_value,top_pos_ls_ratio,global_acct_ls_ratio,taker_ls_vol_ratio"
_OPTIONAL = tuple(_METRICS.split(",")[-3:])


def _csv_bytes(source):
    if isinstance(source, bytes):
        raw = source
    elif isinstance(source, str) and ("\n" in source or "\r" in source):
        raw = source.encode("utf-8")
    else:
        path = Path(source)
        if not path.name.endswith((".csv", ".csv.gz")):
            raise ValueError("expected a .csv or .csv.gz source")
        raw = read_regular_bytes_nofollow(path, max_bytes=_CSV_LIMIT)
        if raw is None:
            raise FileNotFoundError(path)
        if path.name.endswith(".gz"):
            with gzip.GzipFile(fileobj=BytesIO(raw)) as stream:
                raw = stream.read(_CSV_LIMIT + 1)
    if len(raw) > _CSV_LIMIT:
        raise ValueError("CSV exceeds the input budget")
    return raw


def _check_clock(stamps, key, step, end):
    if (stamps.ndim != 1 or stamps.dtype.kind not in "iu" or np.any(stamps > end)
            or np.any(stamps < -999_999_999_999) or np.any(stamps[1:] <= stamps[:-1])
            or (step > 1 and np.any(stamps % step))):
        raise ValueError(f"expected strictly increasing integer {key} on the {step}s grid within cutoff")


def _read_csv(source, max_epoch, header, step):
    if type(max_epoch) is not int or max_epoch > CUTOFF_EPOCH:
        raise ValueError("max_epoch must be an integer at or before the frozen cutoff")
    raw = _csv_bytes(source)
    if BytesIO(raw).readline(len(header) + 3).rstrip(b"\r\n") != header.encode():
        raise ValueError(f"expected CSV header {header}")
    fields = header.split(",")
    # Checking just the last line would let an out-of-order future row reach the numeric parser.
    stamps = np.asarray(re.findall(rb"\n(-?[0-9]{1,12}),", raw), dtype=np.int64)
    if len(stamps) != raw.count(b"\n") - int(raw.endswith(b"\n")):
        raise ValueError(f"expected integer {fields[0]} on every CSV row")
    _check_clock(stamps, fields[0], step, 999_999_999_999)
    n = int(np.searchsorted(stamps, max_epoch, side="right"))
    if n < len(stamps):
        raw = raw[:next(islice(re.finditer(b"\n", raw), n, None)).end()]
    if header == _METRICS:
        snapshots = np.asarray(re.findall(rb"\n-?[0-9]+,(-?[0-9]{1,12}),", raw), dtype=np.int64)
        if (len(snapshots) != n or np.any(snapshots > max_epoch) or np.any(snapshots < stamps[:n])
                or np.any(snapshots > stamps[:n] + _DAY - 900)):
            raise ValueError("snapshot_at must be on its UTC date by 23:45 and within cutoff")
    if b"\x00" in raw or re.search(rb"\r(?!\n)", raw) or raw.count(b",") != (n + 1) * (len(fields) - 1):
        raise ValueError("CSV row does not match its header")
    types = {key: np.int64 if key in (fields[0], "snapshot_at") else np.float64 for key in fields}
    frame = pd.read_csv(BytesIO(raw), dtype=types, quoting=csv.QUOTE_NONE, keep_default_na=False,
                        na_values={key: [""] for key in _OPTIONAL} if header == _METRICS else None)
    if not isinstance(frame.index, pd.RangeIndex) or len(frame) != n:
        raise ValueError("CSV row does not match its header")
    data = {key: frame[key].to_numpy(copy=False) for key in fields}
    for key, values in data.items():
        if np.isinf(values).any() or (key not in _OPTIONAL and np.isnan(values).any()):
            raise ValueError(f"expected finite {key}")
    return data, {"csv_sha256": sha256(raw).hexdigest(), "kept_rows": n,
                  "excluded_post_cutoff_rows": len(stamps) - n}


def _check_prices(data, prefix):
    o, h, l, c = (data[prefix + key] for key in ("open", "high", "low", "close"))
    if np.any(l <= 0) or np.any(l > np.minimum(o, c)) or np.any(h < np.maximum(o, c)):
        raise ValueError("invalid OHLC range or nonpositive price")


def read_gold_5m_csv(path_or_text, max_epoch=CUTOFF_EPOCH):
    bars, stats = _read_csv(path_or_text, max_epoch, _GOLD, _STEP)
    _check_prices(bars, "mid_")
    if (np.any(bars["bid_close"] <= 0) or np.any(bars["ask_close"] < bars["bid_close"])
            or np.any(bars["ticks"] < 0) or np.any(bars["spread_mean"] < 0)
            or np.any(bars["spread_max"] < bars["spread_mean"]) or np.any(bars["spread_close"] < 0)
            or np.any(bars["zero_tick_mins"] < 0) or np.any(bars["zero_tick_mins"] > 4)):
        raise ValueError("invalid gold quote, spread or tick count")
    return bars, stats


def _read_crypto_bars(source, max_epoch, header):
    bars, stats = _read_csv(source, max_epoch, header, _STEP)
    _check_prices(bars, "")
    if (np.any(bars["quote_volume"] < 0) or np.any(bars["trades"] < 0)
            or np.any(bars["taker_buy_quote_vol"] < 0)
            or np.any(bars["taker_buy_quote_vol"] > bars["quote_volume"] * (1 + 1e-9))):
        raise ValueError("invalid volume or trade count")
    if header == _PERP and (np.any(bars["mark_open"] <= 0) or np.any(bars["mark_close"] <= 0)):
        raise ValueError("expected positive mark prices")
    return bars, stats


def read_crypto_perp_5m_csv(path_or_text, max_epoch=CUTOFF_EPOCH):
    return _read_crypto_bars(path_or_text, max_epoch, _PERP)


def read_crypto_spot_5m_csv(path_or_text, max_epoch=CUTOFF_EPOCH):
    return _read_crypto_bars(path_or_text, max_epoch, _SPOT)


def _check_funding(funding):
    _check_clock(funding["calc_time"], "calc_time", 1, CUTOFF_EPOCH)
    for key in ("interval_hours", "funding_rate", "mark_price"):
        values = funding[key]
        if (values.shape != funding["calc_time"].shape or not np.isfinite(values).all()
                or (key != "funding_rate" and np.any(values <= 0))):
            raise ValueError(f"invalid funding {key}")


def read_crypto_funding_csv(path_or_text, max_epoch=CUTOFF_EPOCH):
    funding, stats = _read_csv(path_or_text, max_epoch, _FUNDING, 1)
    _check_funding(funding)
    return funding, stats


def read_crypto_metrics_daily_csv(path_or_text, max_epoch=CUTOFF_EPOCH):
    metrics, stats = _read_csv(path_or_text, max_epoch, _METRICS, _DAY)
    if np.any(metrics["open_interest"] <= 0) or np.any(metrics["open_interest_value"] <= 0):
        raise ValueError("expected positive open interest and notional")
    return metrics, stats


def _trailing(values, window, *, total=False):
    result = np.full(len(values), np.nan)
    if len(values) >= window:
        windows = sliding_window_view(values, window)
        result[window - 1:] = windows.sum(axis=1) if total else windows.mean(axis=1)
    return result


def _deviation(log_values):
    result = np.full(len(log_values), np.nan)
    result[1:] = log_values[1:] - _trailing(log_values[:-1], HISTORY)
    return result


def _finish_sessions(sessions, good, reason):
    valid = sessions["valid"]
    reasons = np.array(sessions["missing_reason"], dtype=object)
    reasons[valid & ~good] = reason
    valid &= good
    sessions["missing_reason"] = reasons.tolist()
    for key in ("ret", "rv", "bv", "rs_neg", "jump", "rq", "parkinson", "gk", "rv10", "rv15", "profile"):
        sessions[key][~valid] = np.nan
    sessions["c"] = sessions["rv"] - sessions["jump"]
    sessions["ewma_094"] = _ewma(sessions["rv"], valid)
    del sessions["coverage_stats"]


def compute_gold_sessions(bars, *, require_full=True):
    """Measure observed weekday 09:00–17:00 UTC sessions on mid quotes."""
    mids = {key: bars["mid_" + key] for key in ("open", "high", "low", "close")}
    stamps = bars["close_at"]
    sessions = compute_session_metrics({**mids, "close_at": stamps, "volume": bars["ticks"]},
                                       require_full=require_full)
    days, seconds = np.divmod(stamps - _STEP, _DAY)
    keep = ((days + 3) % 7 < 5) & (seconds >= CORE_START_SEC) & (seconds < CORE_END_SEC)
    count = sessions["bar_count"]
    first = np.cumsum(count) - count
    last = first + count - 1
    mid = mids["close"][keep]

    def total(values):
        return np.add.reduceat(values, first)

    def quote_rv(key):
        prices = np.log(bars[key][keep])
        returns = np.diff(prices, prepend=0.0)
        returns[first] = 0.0
        return total(returns ** 2)

    bid, ask = quote_rv("bid_close"), quote_rv("ask_close")
    spread = total(bars["spread_mean"][keep] / mid) / count
    maximum = np.maximum.reduceat(bars["spread_max"][keep] / mid, first)
    closing = bars["spread_close"][keep][last] / mid[last]
    ticks = total(bars["ticks"][keep])
    zero_frac = total(bars["zero_tick_mins"][keep]) / (5 * CORE_BARS)
    _finish_sessions(sessions, (spread > 0) & (ticks > 0) & (ask + bid > 0), "invalid_microstructure")
    valid = sessions["valid"]
    s = np.where(valid, spread, np.nan)
    log_s, log_ticks, log_rv = np.log(s), np.log(np.where(valid, ticks, np.nan)), np.log(sessions["rv"])
    asymmetry = (ask - bid) / np.where(valid, ask + bid, np.nan)
    micro = np.column_stack((_deviation(log_s), maximum / s, closing / s, _deviation(log_ticks),
                             _deviation(log_rv - log_ticks), _deviation(log_s - 0.5 * log_rv),
                             zero_frac, asymmetry))
    sessions.update(rv_bid=bid, rv_ask=ask, rel_spread=spread, rel_spread_max=maximum,
                    rel_spread_close=closing, ticks_total=ticks, zero_tick_min_frac=zero_frac,
                    micro_features=micro, micro_feature_names=GOLD_MICRO_FEATURES)
    return sessions


def _dense_days(sessions):
    # A missing UTC day breaks both the rolling history and the next-day target.
    dates = sessions["date_epoch"]
    if len(dates) < 2 or np.all(np.diff(dates) == _DAY):
        return
    grid = np.arange(dates[0], dates[-1] + _DAY, _DAY)
    idx = np.searchsorted(grid, dates)
    for key, values in sessions.items():
        if isinstance(values, np.ndarray):
            expanded = np.full((len(grid), *values.shape[1:]), np.nan if values.dtype.kind == "f" else 0,
                               dtype=values.dtype)
            expanded[idx] = values
            sessions[key] = expanded
    reasons = np.full(len(grid), "incomplete_bars", dtype=object)
    reasons[idx] = sessions["missing_reason"]
    sessions.update(date_epoch=grid, close_at=grid + _DAY, missing_reason=reasons.tolist())


def _flow(bars, dates):
    clock = bars["close_at"]
    lo, hi = np.searchsorted(clock, (dates[0], dates[-1] + _DAY), side="right") if len(dates) else (0, 0)
    day = (clock[lo:hi] - _STEP) // _DAY
    if len(day):
        day -= dates[0] // _DAY
    volume = bars["quote_volume"][lo:hi]
    imbalance = 2 * bars["taker_buy_quote_vol"][lo:hi] - volume

    def total(x):
        return np.bincount(day, weights=x, minlength=len(dates))

    qvol = total(volume)
    denominator = np.where(qvol > 0, qvol, np.nan)
    return np.bincount(day, minlength=len(dates)), qvol, total(imbalance) / denominator, total(abs(imbalance)) / denominator


def compute_crypto_sessions(perp_bars, spot_bars, funding, *, require_full=True):
    """Align both venues on UTC days; exclude settlements exactly at the risk close."""
    _check_funding(funding)
    _check_clock(spot_bars["close_at"], "close_at", _STEP, CUTOFF_EPOCH)
    prices = {key: perp_bars[key] for key in ("close_at", "open", "high", "low", "close")}
    required = NATIVE_BARS if require_full else NATIVE_BARS * 95 // 100
    sessions = compute_session_metrics({**prices, "volume": perp_bars["quote_volume"]},
                                       session_mode="native_247", min_bars=required, require_full=require_full)
    _dense_days(sessions)
    dates, close = sessions["date_epoch"], sessions["close_at"]
    count, perp_vol, i_perp, u_perp = _flow(perp_bars, dates)
    spot_count, spot_vol, i_spot, u_spot = _flow(spot_bars, dates)
    day = (perp_bars["close_at"] - _STEP) // _DAY
    if len(day):
        day -= dates[0] // _DAY

    def total(x):
        return np.bincount(day, weights=x, minlength=len(dates))

    trades = total(perp_bars["trades"])
    sessions["is_full"] &= spot_count == NATIVE_BARS
    good = (spot_count >= required) & (trades > 0) & (perp_vol > 0) & (spot_vol > 0)
    _finish_sessions(sessions, good, "incomplete_spot_or_flow")
    valid = sessions["valid"]
    denominator = np.where(valid, count, np.nan)
    premium = perp_bars["prem_close"]
    mean = total(premium) / denominator
    abs_mean = total(abs(premium)) / denominator
    std = np.sqrt(total((premium - mean[day]) ** 2) / denominator)
    closing = np.full(len(dates), np.nan)
    closing[valid] = premium[np.cumsum(count)[valid] - 1]
    index = np.searchsorted(funding["calc_time"], close, side="left") - 1
    last = np.full(len(dates), np.nan)
    known = index >= 0
    last[known] = funding["funding_rate"][index[known]]
    delta = np.full(len(dates), np.nan)
    delta[1:] = np.diff(last)
    log_trades = np.log(np.where(valid, trades, np.nan))
    log_volume = np.log(np.where(valid, perp_vol, np.nan))
    ratio = log_volume - np.log(np.where(valid, spot_vol, np.nan))
    micro = np.column_stack((last, abs(last), delta, mean, abs_mean, std, closing,
                             i_perp, u_perp, i_spot, u_spot, i_spot - i_perp, _deviation(log_trades),
                             ratio, _deviation(log_volume - log_trades)))
    sessions.update(prem_mean=mean, i_perp=i_perp, u_perp=u_perp, i_spot=i_spot, u_spot=u_spot,
                    qvol_perp=perp_vol, qvol_spot=spot_vol, trades_perp=trades, log_perp_spot_vol=ratio,
                    micro_features=micro, micro_feature_names=CRYPTO_MICRO_FEATURES)
    return sessions


def _epochs(split_bounds):
    epochs = {}
    for name, (start, end) in split_bounds.items():
        if (date.fromisoformat(start).isoformat() != start or date.fromisoformat(end).isoformat() != end
                or not start <= end <= CUTOFF_DATE):
            raise ValueError(f"invalid split bounds: {name}")
        epochs[name] = (int(np.datetime64(start, "s").astype(np.int64)),
                        int(np.datetime64(end, "s").astype(np.int64)) + _DAY - 1)
    return epochs


def _risk_rows(sessions, symbol, domain):
    rows = _origin_rows(sessions, symbol, 0, domain)
    t = rows["session_index"]
    idx = np.flatnonzero((t + 1 < len(sessions["valid"])) & np.isfinite(sessions["micro_features"][t]).all(axis=1))
    idx = idx[sessions["valid"][t[idx] + 1]]
    t = t[idx]
    keys = ("instrument", "asset_class", "session_index", "origin_date", "origin_close", "a22",
            "har_std_features", "har_cjq_features")
    result = {key: rows[key][idx] for key in keys}
    result.update(label_end=sessions["close_at"][t + 1], target_rv=sessions["rv"][t + 1],
                  target_jump_ratio=sessions["jump"][t + 1] / result["a22"],
                  micro_features=sessions["micro_features"][t])
    return result


def build_risk_cohort(sessions_by_sym, domain, *, split_bounds, min_audit_rate, min_audit_count):
    """Pool in time order, centering the HAR interaction once on purged fit origins."""
    if not 0 <= min_audit_rate <= 1 or type(min_audit_count) is not int or min_audit_count < 0:
        raise ValueError("invalid risk coverage thresholds")
    bounds = _epochs(split_bounds)
    records = [_risk_rows(sessions, symbol, domain) for symbol, sessions in sessions_by_sym.items()]
    order = np.argsort(np.concatenate([r["origin_close"] for r in records]), kind="stable")
    rows = {key: np.concatenate([r[key] for r in records])[order] for key in records[0]}
    x = rows["har_cjq_features"]
    fit = x[_purged_index(rows, bounds["fit"]), 11]
    if len(x) and not len(fit):
        raise ValueError(f"{domain} requires purged fit rows to center q1")
    q1_mean = float(fit.mean()) if len(fit) else None
    if len(x):
        x[:, 14] = x[:, 0] * (x[:, 11] - q1_mean)
    rows["full_features"] = np.column_stack((x, rows["micro_features"]))
    splits = {}
    for name, interval in bounds.items():
        idx = _purged_index(rows, interval)
        splits[name] = {key: values[idx] for key, values in rows.items()}
    coverage = _coverage_audit(sessions_by_sym, splits["audit"], bounds["audit"], min_audit_rate, min_audit_count)
    return {"sessions": sessions_by_sym, "splits": splits, "split_bounds": split_bounds, "q1_mean": q1_mean,
            "coverage": coverage, "coverage_gate_passed": all(s["coverage_gate_passed"] for s in coverage.values())}


def _lookup(clock, values, requested, *, missing=np.nan):
    idx = np.searchsorted(clock, requested)
    hit = np.flatnonzero(idx < len(clock))
    hit = hit[clock[idx[hit]] == requested[hit]]
    result = np.full(len(requested), missing)
    result[hit] = values[idx[hit]]
    return result


def _settled(funding, boundaries, *, cash):
    positions = np.searchsorted(funding["calc_time"], boundaries, side="right")
    values = funding["funding_rate"]
    if cash:
        values = values * funding["mark_price"]
    counts = np.diff(positions)
    sums = np.zeros(len(counts))
    active = counts > 0
    if active.any():
        sums[active] = np.add.reduceat(values[:positions[-1]], positions[:-1][active])
    return sums, counts


def _alpha_inputs(dates, sessions, funding, metrics):
    _check_funding(funding)
    _check_clock(metrics["date_epoch"], "date_epoch", _DAY, CUTOFF_EPOCH)
    if (np.any(metrics["snapshot_at"] < metrics["date_epoch"])
            or np.any(metrics["snapshot_at"] > metrics["date_epoch"] + _DAY - 900)):
        raise ValueError("snapshot_at must be on its UTC date by 23:45")
    previous = dates - _DAY
    snapshot = _lookup(metrics["date_epoch"], metrics["snapshot_at"], previous, missing=-1)
    oi = metrics["open_interest"]
    if np.any(oi <= 0) or not np.isfinite(oi).all():
        raise ValueError("expected positive finite open interest")
    log_oi = np.log(oi)
    current = _lookup(metrics["date_epoch"], log_oi, previous)
    growth = current - _lookup(metrics["date_epoch"], log_oi, previous - _DAY)
    weekly = current - _lookup(metrics["date_epoch"], log_oi, previous - 7 * _DAY)
    top, accounts = metrics["top_pos_ls_ratio"], metrics["global_acct_ls_ratio"]
    available = (top > 0) & (accounts > 0) & np.isfinite(top) & np.isfinite(accounts)
    ratio = np.full(len(top), np.nan)
    ratio[available] = np.log(top[available] / accounts[available])
    ls = _lookup(metrics["date_epoch"], ratio, previous)
    boundaries = np.arange(dates[0] - 7 * _DAY, dates[-1] + _DAY, _DAY)
    settled, _ = _settled(funding, boundaries, cash=False)
    daily = settled[6:]

    def at_close(values):
        return _lookup(sessions["close_at"], values, dates)

    prem, flow = sessions["prem_mean"], sessions["i_spot"] - sessions["i_perp"]
    rv22 = at_close(_trailing(sessions["rv"], HISTORY))
    features = np.column_stack((daily, _trailing(settled, 7)[6:], at_close(prem), at_close(_trailing(prem, 7)),
                                at_close(flow), at_close(_trailing(flow, 7)), at_close(sessions["u_perp"]),
                                growth, weekly, daily * growth, at_close(sessions["log_perp_spot_vol"]),
                                at_close(sessions["ret"]), at_close(_trailing(sessions["ret"], 7, total=True)),
                                np.log(rv22)))
    return features, rv22, snapshot, ls


def _standardize(values, mask):
    result = np.full_like(values, np.nan)
    for t, row in enumerate(mask):
        if not row.any():
            continue
        x = values[t, row]
        std = x.std(axis=0)
        active = (std > 0) & (np.ptp(x, axis=0) > 0)
        result[t, row] = np.divide(x - x.mean(axis=0), std, out=np.zeros_like(x), where=active)
    return result


def build_alpha_cohort(perp_bars_by_sym, spot_bars_by_sym, funding_by_sym, metrics_by_sym, crypto_sessions_by_sym,
                       *, split_bounds=E4_ALPHA_SPLITS, min_alpha_audit_rate=0.90):
    """Use midnight information at 00:05 and trade the open of the bar ending at 00:15."""
    instruments = tuple(crypto_sessions_by_sym)
    if not instruments or any(set(group) != set(instruments) for group in (
            perp_bars_by_sym, spot_bars_by_sym, funding_by_sym, metrics_by_sym)):
        raise ValueError("expected matching nonempty crypto sources")
    if not 0 <= min_alpha_audit_rate <= 1:
        raise ValueError("invalid alpha coverage threshold")
    bounds = _epochs(split_bounds)
    start = min(a for a, _ in bounds.values())
    end = max(b for _, b in bounds.values())
    dates = np.arange(start, end - _DAY - 600 + 1, _DAY, dtype=np.int64)
    if not len(dates):
        raise ValueError("alpha requires at least one complete holding period")
    decision, fill = dates + _STEP, dates + 2 * _STEP
    next_fill = fill + _DAY
    shape = (len(dates), len(instruments))
    raw = np.empty((*shape, len(ALPHA_FEATURE_NAMES)))
    rv22, ls, cash = (np.empty(shape) for _ in range(3))
    counts = np.empty(shape, dtype=np.int32)
    snapshots = np.empty(shape, dtype=np.int64)
    fills = {market + suffix: np.empty(shape) for market in ("perp", "spot")
             for suffix in ("_fill_open", "_next_fill_open")}
    edges = np.append(fill, next_fill[-1])
    for j, symbol in enumerate(instruments):
        funding = funding_by_sym[symbol]
        raw[:, j], rv22[:, j], snapshots[:, j], ls[:, j] = _alpha_inputs(
            dates, crypto_sessions_by_sym[symbol], funding, metrics_by_sym[symbol])
        cash[:, j], counts[:, j] = _settled(funding, edges, cash=True)
        for market, bars in (("perp", perp_bars_by_sym[symbol]), ("spot", spot_bars_by_sym[symbol])):
            opens = _lookup(bars["close_at"], bars["open"], edges + _STEP)
            fills[market + "_fill_open"][:, j] = opens[:-1]
            fills[market + "_next_fill_open"][:, j] = opens[1:]
    # Ex-post fill availability cannot change the cross-section seen at decision time.
    observable = np.isfinite(raw).all(axis=2)
    standardized = _standardize(raw, observable)
    carry = -_standardize(raw[:, :, 0] + raw[:, :, 2], observable)
    valid = observable.copy()
    for values in fills.values():
        valid &= np.isfinite(values) & (values > 0)
    entry = fills["perp_fill_open"]
    total_return = (fills["perp_next_fill_open"] - entry - cash) / entry
    indices = {name: np.flatnonzero((decision >= left) & (next_fill <= right))
               for name, (left, right) in bounds.items()}
    audit = indices["audit"]
    coverage = {}
    for j, symbol in enumerate(instruments):
        count = int(valid[audit, j].sum())
        rate = count / len(audit) if len(audit) else 0.0
        coverage[symbol] = {"audit_count": count, "audit_dates": len(audit), "valid_rate": rate,
                            "coverage_gate_passed": rate >= min_alpha_audit_rate}
    cohort = {"dates": dates, "instruments": instruments, "decision_at": decision, "fill_at": fill,
              "next_fill_at": next_fill, "snapshot_at": snapshots, "valid": valid, "signal_valid": observable,
              **fills, "funding_cash_per_unit": cash, "funding_event_count": counts, "rv22": rv22,
              "total_return_24h": total_return, "ohlc_features": raw[:, :, 11:], "non_ohlc_features": raw[:, :, :11],
              "all_features": standardized, "naive_carry_score": carry, "ohlc_signal_features": standardized[:, :, 11:],
              "ls_ratio_feature": ls, "feature_names": ALPHA_FEATURE_NAMES, "split_indices": indices,
              "split_bounds": split_bounds, "exact_mark_accounting": True, "coverage": coverage,
              "coverage_gate_passed": all(s["coverage_gate_passed"] for s in coverage.values())}
    _validate_alpha(cohort)
    cohort["leakage_checks_passed"] = True
    return cohort


def _validate_alpha(alpha):
    decision, fill, end = (alpha[key] for key in ("decision_at", "fill_at", "next_fill_at"))
    if (np.any(decision != alpha["dates"] + _STEP) or np.any(fill != decision + _STEP)
            or np.any(end != fill + _DAY) or np.any(end > CUTOFF_EPOCH)
            or np.any(alpha["snapshot_at"] > decision[:, None] - 1200)
            or np.any(alpha["valid"] & (alpha["snapshot_at"] < alpha["dates"][:, None] - _DAY))):
        raise ValueError("alpha decision, snapshot or fill clock leakage")
    for name, (start, stop) in _epochs(alpha["split_bounds"]).items():
        expected = np.flatnonzero((decision >= start) & (end <= stop))
        if not np.array_equal(alpha["split_indices"][name], expected):
            raise ValueError(f"alpha {name} split leakage")


def validate_no_future_leakage(panel):
    """Reject unmatured targets and any decision using a late snapshot."""
    for domain, cohort in panel["risk"].items():
        for name, (start, stop) in _epochs(cohort["split_bounds"]).items():
            split = cohort["splits"][name]
            origin, end = split["origin_close"], split["label_end"]
            if not ((start <= origin) & (origin < end) & (end <= stop)).all():
                raise ValueError(f"risk {domain} {name} split leakage")
    _validate_alpha(panel["alpha"])
    return True


def _assemble_panel(gold, crypto, perp, spot, funding, metrics, *,
                    gold_split_bounds=E4_RISK_GOLD_SPLITS, crypto_split_bounds=E4_RISK_CRYPTO_SPLITS,
                    alpha_split_bounds=E4_ALPHA_SPLITS, min_gold_audit_rate=0.80, min_gold_audit_count=1000,
                    min_crypto_risk_audit_rate=0.85, min_crypto_risk_audit_count=600, min_alpha_audit_rate=0.90):
    risk = {"gold": build_risk_cohort(gold, "gold", split_bounds=gold_split_bounds,
                                      min_audit_rate=min_gold_audit_rate, min_audit_count=min_gold_audit_count),
            "crypto": build_risk_cohort(crypto, "crypto", split_bounds=crypto_split_bounds,
                                        min_audit_rate=min_crypto_risk_audit_rate, min_audit_count=min_crypto_risk_audit_count)}
    alpha = build_alpha_cohort(perp, spot, funding, metrics, crypto,
                               split_bounds=alpha_split_bounds, min_alpha_audit_rate=min_alpha_audit_rate)
    panel = {"risk": risk, "alpha": alpha}
    panel["leakage_checks_passed"] = validate_no_future_leakage(panel)
    return panel


def build_non_ohlc_panel(gold_bars, perp_bars_by_sym, spot_bars_by_sym, funding_by_sym, metrics_by_sym, **options):
    gold = {GOLD_INSTRUMENT: compute_gold_sessions(gold_bars)}
    crypto = {s: compute_crypto_sessions(perp_bars_by_sym[s], spot_bars_by_sym[s], funding_by_sym[s])
              for s in perp_bars_by_sym}
    return _assemble_panel(gold, crypto, perp_bars_by_sym, spot_bars_by_sym, funding_by_sym, metrics_by_sym, **options)


def _fill_bars(bars):
    keep = bars["close_at"] % _DAY == 3 * _STEP
    return {key: bars[key][keep] for key in ("close_at", "open")}


def load_non_ohlc_panel(data_dir, *, expected_manifest_sha256=None, crypto_instruments=CRYPTO_INSTRUMENTS, **options):
    """Bind every retained source to the local manifest before constructing either cohort."""
    root = Path(data_dir)
    raw = read_regular_bytes_nofollow(root / "manifest.json", max_bytes=4 * 1024 * 1024)
    if raw is None:
        raise ValueError("missing non-OHLC manifest")
    digest = sha256(raw).hexdigest()
    if expected_manifest_sha256 is not None and digest != expected_manifest_sha256:
        raise ValueError("manifest SHA-256 mismatch")
    manifest = parse_json_strict(raw.decode("utf-8"), label="non-OHLC manifest")
    if (not isinstance(manifest, dict) or manifest.get("cutoff_epoch") != CUTOFF_EPOCH
            or manifest.get("cutoff_date") != CUTOFF_DATE or not isinstance(manifest.get("files"), dict)):
        raise ValueError("invalid non-OHLC manifest or cutoff")
    sources = {}

    def read_source(key, reader):
        record = manifest["files"].get(key)
        if not isinstance(record, dict):
            raise ValueError(f"missing manifest record for {key}")
        try:
            data, stats = reader(root / (key + ".csv.gz"))
        except FileNotFoundError:
            data, stats = reader(root / (key + ".csv"))
        if (record.get("csv_sha256") != stats["csv_sha256"] or type(record.get("rows")) is not int
                or record["rows"] != stats["kept_rows"]):
            raise ValueError(f"manifest does not match retained CSV for {key}")
        sources[key] = stats
        return data

    symbols = tuple(crypto_instruments)
    if not symbols or len(set(symbols)) != len(symbols) or any(not re.fullmatch(r"[A-Z0-9]+", s) for s in symbols):
        raise ValueError("expected distinct crypto instrument names")
    gold = {GOLD_INSTRUMENT: compute_gold_sessions(read_source("xauusd_5m", read_gold_5m_csv))}
    crypto, perp, spot, funding, metrics = {}, {}, {}, {}, {}
    for symbol in symbols:
        prefix = "crypto/" + symbol
        p = read_source(prefix + "_perp_5m", read_crypto_perp_5m_csv)
        s = read_source(prefix + "_spot_5m", read_crypto_spot_5m_csv)
        funding[symbol] = read_source(prefix + "_funding", read_crypto_funding_csv)
        metrics[symbol] = read_source(prefix + "_metrics_daily", read_crypto_metrics_daily_csv)
        crypto[symbol] = compute_crypto_sessions(p, s, funding[symbol])
        perp[symbol], spot[symbol] = _fill_bars(p), _fill_bars(s)
        del p, s
    panel = _assemble_panel(gold, crypto, perp, spot, funding, metrics, **options)
    panel.update(sources=sources, manifest_sha256=digest)
    return panel
