"""Exact-clock five-minute bars, session measures and purged E3 cohorts."""
from __future__ import annotations

from collections import Counter
from datetime import date
import gzip
from hashlib import sha256
from io import BytesIO, TextIOWrapper
from pathlib import Path
import re

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .local_io import parse_json_strict, read_regular_bytes_nofollow

DEV_INSTRUMENTS = (
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "BRENTCMDUSD", "COPPERCMDUSD", "XAGUSD",
    "USA500IDXUSD", "DEUIDXEUR", "GBRIDXGBP",
)
UNSEEN_INSTRUMENTS = ("USDCAD", "NZDUSD", "LIGHTCMDUSD", "USATECHIDXUSD", "USA30IDXUSD")
UNSEEN_CLASS_INSTRUMENTS = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "LTCUSDT")
ALL_INSTRUMENTS = DEV_INSTRUMENTS + UNSEEN_INSTRUMENTS + UNSEEN_CLASS_INSTRUMENTS
ASSET_CLASS = {
    **dict.fromkeys(("EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "NZDUSD"), "fx"),
    **dict.fromkeys(("BRENTCMDUSD", "COPPERCMDUSD", "XAGUSD", "LIGHTCMDUSD"), "commodity"),
    **dict.fromkeys(("USA500IDXUSD", "DEUIDXEUR", "GBRIDXGBP", "USATECHIDXUSD", "USA30IDXUSD"), "index"),
    **dict.fromkeys(UNSEEN_CLASS_INSTRUMENTS, "crypto"),
}
CUTOFF_DATE = "2025-12-31"
CUTOFF_EPOCH = 1767225599
HISTORY = 22
HORIZONS = (1, 5, 22)
CORE_START_SEC = 9 * 3600
CORE_END_SEC = 17 * 3600
CORE_BARS = 96
CORE_MIN_BARS = 91
NATIVE_BARS = 288
SCALE_FREE_CHANNELS = (
    "log_rv_over_a22", "ret_over_sqrt_a22", "negative_ret_over_sqrt_a22", "rs_neg_over_rv",
    "bv_over_rv", "jump_over_rv", "sqrt_rq_over_rv", "parkinson_over_rv", "gk_over_rv",
)
PROFILE_CHANNELS = ("quarter_1", "quarter_2", "quarter_3", "quarter_4")
SCALE_CHANNEL = "log_a22"
TABULAR_FEATURES = (
    "z1", "z5", "j1", "j5", "j22", "s1", "s5", "s22", "l1", "l5", "l22",
    "q1", "q5", "q22", "z1_q1_int", "p1", "p5", "p22",
)
SPLIT_BOUNDS = {
    "anchor_burnin": ("2013-01-01", "2014-12-31"),
    "train": ("2015-01-01", "2018-12-31"),
    "baseline_fit": ("2013-01-01", "2018-12-31"),
    "val": ("2019-01-01", "2019-12-31"),
    "adapt_dev": ("2013-01-01", "2018-12-31"),
    "adapt_dev_pre_audit": ("2013-01-01", "2019-12-31"),
    "adapt_unseen_instruments": ("2013-01-01", "2019-12-31"),
    "adapt_unseen_class": ("2018-01-01", "2019-12-31"),
    "adapt_crypto_native": ("2018-01-01", "2019-12-31"),
    "audit_in_universe": ("2020-01-01", CUTOFF_DATE),
    "audit_unseen_instruments": ("2020-01-01", CUTOFF_DATE),
    "audit_unseen_class": ("2020-01-01", CUTOFF_DATE),
    "audit_crypto_native": ("2020-01-01", CUTOFF_DATE),
}

_DAY = 86400
_STEP = 300
_HEADER = "close_at,open,high,low,close,volume"
_FIELDS = tuple(_HEADER.split(","))
_OHLC = _FIELDS[1:5]
_STAMP = re.compile(r"-?[0-9]{1,12}")
_CSV_LIMIT = 512 * 1024 * 1024


def _check_bars(bars):
    stamps = np.asarray(bars["close_at"])
    if (stamps.ndim != 1 or stamps.dtype.kind not in "iu" or np.any(stamps > CUTOFF_EPOCH)
            or np.any(stamps < -999_999_999_999)):
        raise ValueError("close_at must be integer UTC seconds not exceeding the cutoff")
    if np.any(stamps[1:] <= stamps[:-1]) or np.any(stamps % _STEP):
        raise ValueError("close_at must be strictly increasing and divisible by 300")
    checked = {"close_at": stamps.astype(np.int64, copy=False)}
    for key in _FIELDS[1:]:
        values = np.asarray(bars[key])
        if values.shape != stamps.shape or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise ValueError(f"expected finite {key} for every bar")
        if np.any(values < 0) or (key != "volume" and np.any(values == 0)):
            raise ValueError("expected positive OHLC prices and nonnegative volume")
        checked[key] = values.astype(np.result_type(values.dtype, np.float64), copy=False)
    o, h, l, c = (checked[key] for key in _OHLC)
    if np.any(l > np.minimum(o, c)) or np.any(h < np.maximum(o, c)):
        raise ValueError("invalid OHLC range")
    return checked


def read_5m_bars_csv(path_or_text, max_epoch=CUTOFF_EPOCH):
    """Hash retained UTF-8 lines verbatim; never parse post-cutoff market values."""
    if type(max_epoch) is not int or max_epoch > CUTOFF_EPOCH:
        raise ValueError("max_epoch must be an integer at or before the frozen cutoff")
    compressed = False
    if isinstance(path_or_text, bytes):
        payload = path_or_text
    elif isinstance(path_or_text, str) and ("\n" in path_or_text or "\r" in path_or_text):
        payload = path_or_text.encode("utf-8")
    else:
        path = Path(path_or_text)
        if not path.name.endswith((".csv", ".csv.gz")):
            raise ValueError("expected a .csv or .csv.gz source")
        compressed = path.name.endswith(".gz")
        payload = read_regular_bytes_nofollow(path, max_bytes=_CSV_LIMIT)
        if payload is None:
            raise FileNotFoundError(path)
    digest = sha256()
    excluded = 0

    def rows(lines):
        nonlocal excluded
        header = lines.readline(128)
        if header.rstrip("\r\n") != _HEADER:
            raise ValueError(f"expected CSV header {_HEADER}")
        digest.update(header.encode("utf-8"))
        previous = None
        size = len(header)
        while line := lines.readline(4097):
            encoded = line.encode("utf-8")
            size += len(encoded)
            if len(encoded) > 4096 or size > _CSV_LIMIT:
                raise ValueError("five-minute CSV exceeds the input budget")
            stamp, comma, tail = line.partition(",")
            if not comma or not _STAMP.fullmatch(stamp):
                raise ValueError("expected integer close_at UTC epoch seconds")
            close_at = int(stamp)
            if close_at % _STEP or (previous is not None and close_at <= previous):
                raise ValueError("close_at must be strictly increasing and divisible by 300")
            previous = close_at
            if close_at > max_epoch:
                excluded += 1
                continue
            fields = tail.split(",")
            if len(fields) != 5:
                raise ValueError("CSV row does not match its header")
            digest.update(encoded)
            yield (close_at, *map(float, fields))

    raw = BytesIO(payload)
    stream = gzip.GzipFile(fileobj=raw, mode="rb") if compressed else raw
    dtype = [("close_at", np.int64), *((key, np.float64) for key in _FIELDS[1:])]
    with TextIOWrapper(stream, encoding="utf-8", newline="") as lines:
        data = np.fromiter(rows(lines), dtype=dtype)
    bars = _check_bars({key: data[key] for key in _FIELDS})
    return bars, {"csv_sha256": digest.hexdigest(), "kept_rows": len(data),
                  "excluded_post_cutoff_rows": excluded}


def rescale_bars_log_space(bars, factor):
    """Dilate log prices around the initial open, retaining precision for small returns."""
    if not isinstance(factor, (int, float, np.integer, np.floating)) or isinstance(factor, bool) or not (
        np.isfinite(factor) and factor > 0
    ):
        raise ValueError("factor must be a finite positive scalar")
    result = _check_bars(bars)
    if not len(result["open"]):
        raise ValueError("rescaling requires an initial open")
    p0 = np.log(np.longdouble(result["open"][0]))
    with np.errstate(over="raise", under="raise", invalid="raise"):
        for key in _OHLC:
            prices = np.log(result[key], dtype=np.longdouble)
            prices -= p0
            prices *= factor
            prices += p0
            result[key] = np.exp(prices, out=prices)
    return result


def _log_ratio(x, y):
    # log1p preserves small price changes even when the absolute price is large.
    with np.errstate(over="ignore"):
        change = (x - y) / y
    extreme = (change < -0.5) | ~np.isfinite(change)
    if extreme.any():
        change[extreme] = np.log(x[extreme]) - np.log(y[extreme])
        np.log1p(change, out=change, where=~extreme)
    else:
        np.log1p(change, out=change)
    return change.astype(np.float64, copy=False)


def _returns(closes, first, opening):
    previous = np.empty_like(closes)
    previous[1:] = closes[:-1]
    previous[first] = opening
    return _log_ratio(closes, previous)


def _coarse_rv(k, first, last, opening, closes, stride, required, size):
    buckets = k // stride
    final = np.ones(len(k), dtype=bool)
    final[:-1] = buckets[:-1] != buckets[1:]
    final[last] = True
    count = np.add.reduceat(final, first, dtype=np.int64)
    starts = np.cumsum(count) - count
    returns = _returns(closes[final], starts, opening)
    rv = np.add.reduceat(returns ** 2, starts)
    valid = ((buckets[first] == 0) & (buckets[last] == size // stride - 1)
             & (count >= (required + stride - 1) // stride) & (rv > 0) & np.isfinite(rv))
    return np.where(valid, rv, np.nan)


def _ewma(rv, valid):
    out = np.full(len(rv), np.nan)
    run = 0
    for i, good in enumerate(valid):
        run = run + 1 if good else 0
        if run == HISTORY:
            out[i] = rv[i + 1 - HISTORY:i + 1].mean()
        elif run > HISTORY:
            out[i] = 0.94 * out[i - 1] + 0.06 * rv[i]
    return out


def _coverage_stats(raw_days, days, reasons, full, core):
    def summary(start, stop):
        weekdays = int(np.busday_count(start, stop))
        expected = weekdays if core else int((stop - start).astype(int))
        lo, hi = np.searchsorted(days, (start.astype(int), stop.astype(int)))
        counts = Counter(reasons[lo:hi])
        good = counts.pop("observed", 0)
        return {"total_weekdays": weekdays, "zero_bar_holiday_days": expected - int(hi - lo),
                "observed_sessions": int(hi - lo), "full_sessions": int(full[lo:hi].sum()),
                "valid_sessions": good, "missing_reasons": dict(counts)}

    start = np.datetime64(int(raw_days[0]) if len(raw_days) else 0, "D")
    stop = np.datetime64(int(raw_days[-1]) + 1 if len(raw_days) else 0, "D")
    stats = summary(start, stop)
    stats["by_year"] = {}
    year = start.astype("datetime64[Y]")
    while year < stop:
        boundary = (year + 1).astype("datetime64[D]")
        stats["by_year"][str(year)] = summary(max(start, year.astype("datetime64[D]")), min(stop, boundary))
        year += 1
    return stats


def compute_session_metrics(bars, *, session_mode="matched_core", min_bars=CORE_MIN_BARS, require_full=False):
    """Measure observed open sessions only. Gaps span closes but never enter bipower pairs."""
    if session_mode not in ("matched_core", "native_247"):
        raise ValueError("unknown session mode")
    core = session_mode == "matched_core"
    size = CORE_BARS if core else NATIVE_BARS
    if type(min_bars) is not int or not 1 <= min_bars <= size or type(require_full) is not bool:
        raise ValueError("invalid session coverage parameters")
    required = size if require_full else min_bars
    bars = _check_bars(bars)
    stamps = bars["close_at"]
    raw_days = (stamps - _STEP) // _DAY
    seconds = stamps - raw_days * _DAY
    if core:
        keep = ((raw_days + 3) % 7 < 5) & (seconds > CORE_START_SEC) & (seconds <= CORE_END_SEC)
        days = raw_days[keep]
        k = (seconds[keep] - CORE_START_SEC) // _STEP - 1
        o, h, l, c = (bars[key][keep] for key in _OHLC)
    else:
        days = raw_days
        k = seconds // _STEP - 1
        o, h, l, c = (bars[key] for key in _OHLC)
    new_day = np.empty(len(days), dtype=bool)
    new_day[:1] = True
    new_day[1:] = days[:-1] != days[1:]
    first = np.flatnonzero(new_day)
    last = np.empty_like(first)
    last[:-1] = first[1:] - 1
    last[-1:] = len(days) - 1
    count = (last - first + 1).astype(np.int32)
    full = count == size
    opening = o[first]
    returns = _returns(c, first, opening)
    square = returns ** 2

    def total(values):
        return np.add.reduceat(values, first)

    rv = total(square)
    single = np.diff(k, prepend=-1) == 1
    single[first] = True
    pair = single.copy()
    pair[1:] &= single[:-1]
    pair[first] = False
    pairs = np.add.reduceat(pair, first, dtype=np.int64)
    products = np.zeros_like(returns)
    products[1:] = np.abs(returns[1:] * returns[:-1])
    bv = np.divide((np.pi / 2) * size * total(products * pair), pairs,
                   out=np.full_like(rv, np.nan), where=pairs > 0)
    complete = (count >= required) & (k[first] == 0) & (k[last] == size - 1)
    positive = np.isfinite(rv) & (rv > 0)
    valid = complete & positive & (pairs > 0)
    reasons = np.select([~complete, ~positive, pairs == 0],
                        ["incomplete_bars", "zero_variance", "no_adjacent_pairs"], default="observed").tolist()
    range_sq = _log_ratio(h, l) ** 2
    quarter = k // (size // 4)
    profile = np.column_stack([total(square * (quarter == q)) for q in range(4)])
    profile /= np.where(valid, rv, np.nan)[:, None]
    measures = {
        "rv": rv, "ret": total(returns), "bv": bv, "rs_neg": total(square * (returns < 0)),
        "jump": np.maximum(rv - bv, 0.0), "rq": (size / 3) * total(square ** 2),
        "parkinson": total(range_sq) / (4 * np.log(2)),
        "gk": total(0.5 * range_sq - (2 * np.log(2) - 1) * _log_ratio(c, o) ** 2),
        "rv10": _coarse_rv(k, first, last, opening, c, 2, required, size),
        "rv15": _coarse_rv(k, first, last, opening, c, 3, required, size),
    }
    for values in measures.values():
        values[~valid] = np.nan
    dates = days[first] * _DAY
    return {
        "date_epoch": dates, "close_at": dates + (CORE_END_SEC if core else _DAY), "valid": valid,
        **measures, "profile": profile, "bar_count": count, "is_full": full,
        "missing_reason": reasons, "ewma_094": _ewma(rv, valid),
        "coverage_stats": _coverage_stats(raw_days, days[first], reasons, full, core),
    }


def _origin_rows(sessions, symbol, index, asset_class):
    valid = sessions["valid"]
    t = (np.flatnonzero(sliding_window_view(valid, HISTORY).all(axis=1)) + HISTORY - 1
         if len(valid) >= HISTORY else np.empty(0, dtype=np.int64))
    history = t[:, None] + np.arange(1 - HISTORY, 1)
    v = sessions["rv"][history]
    a22 = v.mean(axis=1)
    root = np.sqrt(a22)[:, None]
    r = sessions["ret"][history]
    negative = np.minimum(r, 0.0)
    jump, downside, parkinson = (sessions[key][history] for key in ("jump", "rs_neg", "parkinson"))
    quarticity = np.sqrt(sessions["rq"][history])
    sequence = np.stack((np.log(v / a22[:, None]), r / root, negative / root, downside / v,
                         sessions["bv"][history] / v, jump / v, quarticity / v,
                         parkinson / v, sessions["gk"][history] / v), axis=-1)
    means = np.column_stack((v[:, -1], v[:, -5:].mean(axis=1), a22))
    tabular = np.empty((len(t), len(TABULAR_FEATURES)))
    tabular[:, :2] = np.log(means[:, :2] / a22[:, None])
    for i, width in enumerate((1, 5, HISTORY)):
        denominator = v[:, -width:].sum(axis=1)
        for column, feature in ((2, jump), (5, downside), (11, quarticity), (15, parkinson)):
            tabular[:, column + i] = feature[:, -width:].sum(axis=1) / denominator
        tabular[:, 8 + i] = negative[:, -width:].mean(axis=1) / root[:, 0]
    # The interaction is centered separately on each horizon's baseline-fit sample.
    tabular[:, 14] = np.nan
    return {
        "instrument": np.repeat(symbol, len(t)), "asset_class": np.repeat(asset_class, len(t)),
        "instrument_index": np.full(len(t), index, dtype=np.int64), "session_index": t,
        "origin_date": sessions["date_epoch"][t], "origin_close": sessions["close_at"][t],
        "history_full": sessions["is_full"][history].all(axis=1), "a22": a22,
        "har_std_features": np.log(means), "har_cjq_features": tabular,
        "rv_persistence": v[:, -1], "ewma_094": sessions["ewma_094"][t],
        "seq_scale_free": sequence, "seq_profile": sessions["profile"][history],
        "seq_log_a22": np.broadcast_to(np.log(a22)[:, None, None], (len(t), HISTORY, 1)),
    }


def _labels(sessions, t, horizon):
    available = np.flatnonzero(t + horizon < len(sessions["valid"]))
    future = t[available, None] + np.arange(1, horizon + 1)
    eligible = sessions["valid"][future].all(axis=1)
    future = future[eligible]
    return available[eligible], {
        "label_end": sessions["close_at"][future[:, -1]],
        "target_full": sessions["is_full"][future].all(axis=1),
        **{f"target_{key}": sessions[key][future].mean(axis=1) for key in ("rv", "rv10", "rv15")},
    }


def _pool_horizon(group, origins, horizon):
    selections, targets = [], []
    for symbol, sessions in group.items():
        indices, labels = _labels(sessions, origins[symbol]["session_index"], horizon)
        selections.append(indices)
        targets.append(labels)
    clocks = np.concatenate([rows["origin_close"][idx] for rows, idx in zip(origins.values(), selections)])
    order = np.argsort(clocks, kind="stable")
    pooled = {key: np.concatenate([rows[key] for rows in targets])[order] for key in targets[0]}
    # Scatter each asset directly into the time-major panel, avoiding a second full sequence grid.
    positions = np.empty_like(order)
    positions[order] = np.arange(len(order))
    for key, sample in next(iter(origins.values())).items():
        dtype = np.result_type(*(rows[key].dtype for rows in origins.values()))
        out = np.empty((len(order), *sample.shape[1:]), dtype=dtype)
        start = 0
        for rows, indices in zip(origins.values(), selections):
            stop = start + len(indices)
            out[positions[start:stop]] = rows[key][indices]
            start = stop
        pooled[key] = out
    return pooled


def _purged_index(rows, bounds):
    start, end = bounds
    lo, hi = np.searchsorted(rows["origin_close"], (start, end + 1))
    matured = rows["label_end"][lo:hi] <= end
    return slice(lo, hi) if matured.all() else lo + np.flatnonzero(matured)


def _split_epochs(bounds):
    epochs = {}
    for name, (start, end) in bounds.items():
        if (name not in SPLIT_BOUNDS or date.fromisoformat(start).isoformat() != start
                or date.fromisoformat(end).isoformat() != end or not start <= end <= CUTOFF_DATE):
            raise ValueError(f"invalid split bounds: {name}")
        epochs[name] = (int(np.datetime64(start, "s").astype(np.int64)),
                        int(np.datetime64(end, "s").astype(np.int64)) + _DAY - 1)
    return epochs


def _fit_scaler(values):
    sample = values.reshape(-1, values.shape[-1])
    if not len(sample) or not np.isfinite(sample).all():
        raise ValueError("scalers require finite dev h=1 training observations")
    mean = sample.mean(axis=0)
    std = sample.std(axis=0)
    active = (std > 0) & (np.ptp(sample, axis=0) > 0)
    mean[~active] = sample[0, ~active]
    std[~active] = 1.0
    return {"mean": mean, "std": std, "active_mask": active}


def _coverage_audit(group, audit, bounds, min_rate, min_count):
    start, end = bounds
    counts = Counter(audit["instrument"])
    coverage = {}
    for symbol, sessions in group.items():
        clock = sessions["close_at"]
        denominator = int(np.count_nonzero((clock[:-1] >= start) & (clock[1:] <= end)))
        n = counts[symbol]
        rate = n / denominator if denominator else 0.0
        coverage[symbol] = {"audit_h1_count": n, "observed_h1_count": denominator,
                            "eligible_h1_rate": rate, "coverage_gate_passed": rate >= min_rate and n >= min_count}
    return coverage


def build_intraday_rv_panel(bars_by_instrument, *, native_crypto_bars=None, dev_instruments=DEV_INSTRUMENTS,
                            unseen_instruments=UNSEEN_INSTRUMENTS, unseen_class_instruments=UNSEEN_CLASS_INSTRUMENTS,
                            asset_class_map=ASSET_CLASS, split_bounds=SPLIT_BOUNDS, min_bars=CORE_MIN_BARS,
                            horizons=HORIZONS, min_eligible_h1_rate=0.70, min_audit_h1_count=800):
    """Build independent, time-major cohorts. Only h=1 dev training rows fit the scalers."""
    dev, unseen, crypto = tuple(dev_instruments), tuple(unseen_instruments), tuple(unseen_class_instruments)
    instruments = dev + unseen + crypto
    if not dev or len(set(instruments)) != len(instruments) or set(instruments) != set(bars_by_instrument):
        raise ValueError("expected distinct cohorts with a nonempty dev set and one source per instrument")
    if not set(instruments).issubset(asset_class_map):
        raise ValueError("missing instrument asset class")
    native = {} if native_crypto_bars is None else native_crypto_bars
    if not set(native).issubset(crypto):
        raise ValueError("native bars must belong to the unseen class")
    horizons = tuple(horizons)
    if not horizons or len(set(horizons)) != len(horizons) or any(type(h) is not int or h < 1 for h in horizons):
        raise ValueError("expected distinct positive integer horizons")
    if not 0 <= min_eligible_h1_rate <= 1 or type(min_audit_h1_count) is not int or min_audit_h1_count < 0:
        raise ValueError("invalid coverage thresholds")
    bounds = _split_epochs({**SPLIT_BOUNDS, **split_bounds})
    matched = {s: compute_session_metrics(bars_by_instrument[s], min_bars=min_bars, require_full=s in crypto)
               for s in instruments}
    daily = {s: compute_session_metrics(native[s], session_mode="native_247", require_full=True)
             for s in crypto if s in native}
    groups = (
        ({s: matched[s] for s in dev}, "audit_in_universe",
         ("anchor_burnin", "train", "baseline_fit", "val", "adapt_dev", "adapt_dev_pre_audit")),
        ({s: matched[s] for s in unseen}, "audit_unseen_instruments", ("adapt_unseen_instruments",)),
        ({s: matched[s] for s in crypto}, "audit_unseen_class", ("adapt_unseen_class",)),
        (daily, "audit_crypto_native", ("adapt_crypto_native",)),
    )
    cohorts = {h: {} for h in dict.fromkeys((1, *horizons))}
    q1_mean, coverage = {}, {}
    for group, audit_name, splits in groups:
        if not group:
            continue
        origins = {s: _origin_rows(record, s, instruments.index(s), asset_class_map[s])
                   for s, record in group.items()}
        for horizon, splits_h in cohorts.items():
            rows = _pool_horizon(group, origins, horizon)
            x = rows["har_cjq_features"]
            if audit_name == "audit_in_universe":
                fit = x[_purged_index(rows, bounds["baseline_fit"]), 11]
                q1_mean[horizon] = float(fit.mean()) if len(fit) else None
            if len(x):
                if q1_mean[horizon] is None:
                    raise ValueError(f"h={horizon} requires dev baseline_fit rows to center q1")
                x[:, 14] = x[:, 0] * (x[:, 11] - q1_mean[horizon])
            by_bounds = {}
            for name in (*splits, audit_name):
                interval = bounds[name]
                if interval not in by_bounds:
                    index = _purged_index(rows, interval)
                    split = {key: values[index] for key, values in rows.items()}
                    tabular = split["har_cjq_features"]
                    split["har_sf_features"], split["har_cj_features"] = tabular[:, :2], tabular[:, :11]
                    by_bounds[interval] = split
                splits_h[name] = by_bounds[interval]
        if group is not daily:
            coverage.update(_coverage_audit(group, cohorts[1][audit_name], bounds[audit_name],
                                            min_eligible_h1_rate, min_audit_h1_count))
    scalers = {key: _fit_scaler(cohorts[1]["train"][key])
               for key in ("seq_scale_free", "seq_profile", "seq_log_a22", "har_cjq_features")}
    return {
        "instruments": instruments, "dev_instruments": dev, "unseen_instruments": unseen,
        "unseen_class_instruments": crypto, "horizons": horizons,
        "sessions": {"matched_core": matched, "native_247": daily}, "cohorts": {h: cohorts[h] for h in horizons},
        "scalers": scalers, "q1_mean": {h: q1_mean[h] for h in horizons}, "coverage": coverage,
        "coverage_gate_passed": all(stats["coverage_gate_passed"] for stats in coverage.values()),
    }


def load_intraday_rv_panel(data_dir, *, expected_manifest_sha256=None, dev_instruments=DEV_INSTRUMENTS,
                           unseen_instruments=UNSEEN_INSTRUMENTS, unseen_class_instruments=UNSEEN_CLASS_INSTRUMENTS,
                           **options):
    """Load local CSV sources and, when present, bind them to the retained-byte manifest."""
    root = Path(data_dir)
    raw = read_regular_bytes_nofollow(root / "manifest.json", max_bytes=4 * 1024 * 1024)
    manifest_sha = sha256(raw).hexdigest() if raw is not None else None
    if expected_manifest_sha256 is not None and expected_manifest_sha256 != manifest_sha:
        raise ValueError("manifest SHA-256 mismatch or missing manifest")
    files = None
    if raw is not None:
        manifest = parse_json_strict(raw.decode("utf-8"), label="intraday RV manifest")
        if (not isinstance(manifest, dict) or manifest.get("cutoff_epoch") != CUTOFF_EPOCH
                or manifest.get("cutoff_date") != CUTOFF_DATE or not isinstance(manifest.get("files"), dict)):
            raise ValueError("invalid intraday RV manifest or cutoff")
        files = manifest["files"]
    dev, unseen, crypto = tuple(dev_instruments), tuple(unseen_instruments), tuple(unseen_class_instruments)
    sources = {}

    def read_source(key, mode):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError("invalid instrument filename")
        for suffix in (".csv.gz", ".csv"):
            try:
                bars, stats = read_5m_bars_csv(root / (key + suffix))
                break
            except FileNotFoundError:
                continue
        else:
            if mode == "native_247" and (files is None or key not in files):
                return None
            raise FileNotFoundError(f"missing five-minute source for {key}")
        if files is not None:
            record = files.get(key)
            if (not isinstance(record, dict) or record.get("mode") != mode
                    or record.get("csv_sha256") != stats["csv_sha256"]
                    or record.get("rows_5m") != stats["kept_rows"]):
                raise ValueError(f"manifest does not match retained CSV for {key}")
        sources[key] = stats
        return bars

    matched = {s: read_source(s, "matched_core") for s in dev + unseen + crypto}
    native = {}
    for s in crypto:
        bars = read_source(s + "_native247", "native_247")
        if bars is not None:
            native[s] = bars
    panel = build_intraday_rv_panel(matched, native_crypto_bars=native, dev_instruments=dev,
                                    unseen_instruments=unseen, unseen_class_instruments=crypto, **options)
    panel.update(sources=sources, manifest_sha256=manifest_sha)
    return panel
