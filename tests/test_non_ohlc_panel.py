"""Synthetic controls for retained bytes, exact settlement clocks and causal E4 features."""
from __future__ import annotations

import gzip
from hashlib import sha256
import json

import numpy as np
import pytest

from kronos_ops.non_ohlc_panel import (
    ALPHA_FEATURE_NAMES, CRYPTO_MICRO_FEATURES, CUTOFF_DATE, CUTOFF_EPOCH, GOLD_MICRO_FEATURES,
    build_alpha_cohort, build_non_ohlc_panel, compute_crypto_sessions, compute_gold_sessions,
    load_non_ohlc_panel, read_crypto_funding_csv, read_crypto_metrics_daily_csv, read_crypto_perp_5m_csv,
    read_crypto_spot_5m_csv, read_gold_5m_csv, validate_no_future_leakage,
)

_DAY = 86400
_START = int(np.datetime64("2022-01-03", "s").astype(np.int64))
_DATES = _START + np.arange(80) * _DAY
_RISK = {"fit": ("2022-01-03", "2022-02-11"), "neural_fit": ("2022-01-03", "2022-02-11"),
         "val": ("2022-02-12", "2022-02-25"), "pre_audit": ("2022-01-03", "2022-02-25"),
         "audit": ("2022-02-26", "2022-03-23")}
_ALPHA = {"fit": ("2022-01-27", "2022-02-11"), "val": _RISK["val"],
          "pre_audit": ("2022-01-27", "2022-02-25"), "audit": _RISK["audit"]}
_OPTIONS = dict(gold_split_bounds=_RISK, crypto_split_bounds=_RISK, alpha_split_bounds=_ALPHA,
                min_gold_audit_count=10, min_crypto_risk_audit_count=10)


def _ohlc(dates, size, asset):
    day = np.repeat(np.arange(len(dates)), size)
    k = np.tile(np.arange(size), len(dates))
    price = (100 + asset + day * 0.1) * np.exp(0.003 * np.sin(k * 0.17 + asset + day * 0.2))
    close = price * np.exp(0.001 * np.cos(k * 0.23 + day * 0.07))
    high = np.maximum(price, close) * 1.0002
    low = np.minimum(price, close) * 0.9997
    stamps = dates[day] + 300 * (k + 1)
    return stamps, day, k, price, high, low, close


def _gold(dates=_DATES):
    dates = dates[np.is_busday(dates.astype("datetime64[s]").astype("datetime64[D]"))]
    stamps, day, k, o, h, l, c = _ohlc(dates, 96, 3)
    spread = c * (0.0001 + day * 1e-6 + k * 1e-7)
    return {"close_at": stamps + 9 * 3600, "mid_open": o, "mid_high": h, "mid_low": l, "mid_close": c,
            "bid_close": c - spread / 2, "ask_close": c + spread / 2, "ticks": 30 + day + k % 7,
            "spread_mean": spread, "spread_max": spread * 1.5, "spread_close": spread * 1.1,
            "zero_tick_mins": k % 5}


def _crypto(asset=0, dates=_DATES):
    stamps, day, k, o, h, l, c = _ohlc(dates, 288, asset)
    vol = 1000 + k + day * (3 + asset)
    spot_vol = 500 + k + day * (2 + asset)
    common = {"close_at": stamps, "open": o, "high": h, "low": l, "close": c}
    perp = {**common, "quote_volume": vol, "trades": 12 + day + k % 3,
            "taker_buy_quote_vol": vol * (0.39 + 0.2 * (k % 2) + asset * 0.01),
            "mark_open": o * 1.001, "mark_close": c * 1.001,
            "prem_close": np.sin(k * 0.07 + day + asset) * 0.0001 + asset * 0.00002}
    spot = {**common, "quote_volume": spot_vol, "trades": 20 + day + k % 5,
            "taker_buy_quote_vol": spot_vol * (0.45 + 0.3 * (k % 2) - asset * 0.01)}
    events = (dates[:, None] + np.arange(6) * 4 * 3600).ravel()
    i = np.arange(len(events))
    funding = {"calc_time": events, "interval_hours": np.full(len(events), 4),
               "funding_rate": (1 + asset + i % 11 - 4) * 1e-5, "mark_price": 105 + i * 0.03}
    n = np.arange(len(dates))
    metrics = {"date_epoch": dates, "snapshot_at": dates + _DAY - 900,
               "open_interest": 2000.0 + n ** 2 * (asset + 1), "open_interest_value": 3000 + n,
               "top_pos_ls_ratio": 1.2 + n * 0.03, "global_acct_ls_ratio": 1.1 + n * 0.02,
               "taker_ls_vol_ratio": 1.5 + n * 0.01}
    return perp, spot, funding, metrics


def _sources():
    groups = {symbol: _crypto(i) for i, symbol in enumerate(("BTCUSDT", "ETHUSDT", "BNBUSDT"))}
    return (_gold(), *({s: parts[j] for s, parts in groups.items()} for j in range(4)))


def _csv(data):
    rows = (",".join(map(str, values)) for values in zip(*data.values()))
    return (",".join(data) + "\r\n" + "\n".join(rows) + "\r\n").encode()


def _without(data, index):
    return {key: np.delete(values, index) for key, values in data.items()}


def _alpha(sources):
    _, perp, spot, funding, metrics = sources
    sessions = {s: compute_crypto_sessions(perp[s], spot[s], funding[s]) for s in perp}
    return build_alpha_cohort(perp, spot, funding, metrics, sessions, split_bounds=_ALPHA)


@pytest.mark.parametrize("reader,data", list(zip(
    (read_gold_5m_csv, read_crypto_perp_5m_csv, read_crypto_spot_5m_csv, read_crypto_funding_csv,
     read_crypto_metrics_daily_csv), (_gold(_DATES[:1]), *_crypto(dates=_DATES[:1])), strict=True)),
    ids=("gold", "perp", "spot", "funding", "metrics"))
def test_exact_retained_hash_before_numeric_parse(reader, data, tmp_path):
    kept = _csv(data)
    raw = kept + b"1767225600,not,a,number,or,a,valid,row\n1767312000,still-not-numeric"
    plain, zipped = tmp_path / "bars.csv", tmp_path / "bars.csv.gz"
    plain.write_bytes(raw)
    zipped.write_bytes(gzip.compress(raw))
    for source in (plain, zipped, raw, raw.decode()):
        parsed, stats = reader(source)
        assert stats == {"csv_sha256": sha256(kept).hexdigest(), "kept_rows": len(next(iter(data.values()))),
                         "excluded_post_cutoff_rows": 2}
        for key, values in data.items():
            np.testing.assert_allclose(parsed[key], values, rtol=1e-12, atol=1e-15)
    with pytest.raises(ValueError, match="cutoff"):
        reader(kept, max_epoch=CUTOFF_EPOCH + 1)
    with pytest.raises(ValueError, match="strictly increasing"):
        reader(raw + b"\n" + kept.splitlines()[1])


def test_unterminated_retained_row_custom_cutoff_and_missing_ratios():
    header = b"calc_time,interval_hours,funding_rate,mark_price\n"
    row = b"1767225599,4,-0.00032,1918.123"
    funding, stats = read_crypto_funding_csv(header + row)
    assert stats["csv_sha256"] == sha256(header + row).hexdigest()
    assert funding["calc_time"].tolist() == [CUTOFF_EPOCH]
    _, stats = read_crypto_funding_csv(header + row, max_epoch=CUTOFF_EPOCH - 1)
    assert stats["csv_sha256"] == sha256(header).hexdigest()
    assert stats["kept_rows"] == 0
    header = _csv(_crypto(dates=_DATES[:1])[3]).splitlines()[0] + b"\n"
    snapshot = _START + _DAY - 900
    row = f"{_START},{snapshot},10,20,,,\n".encode()
    data, _ = read_crypto_metrics_daily_csv(header + row)
    for key in ("top_pos_ls_ratio", "global_acct_ls_ratio", "taker_ls_vol_ratio"):
        assert np.isnan(data[key][0])
    with pytest.raises(ValueError, match="23:45"):
        read_crypto_metrics_daily_csv(header + row.replace(str(snapshot).encode(), str(snapshot + 1).encode()))
    with pytest.raises(ValueError, match="snapshot_at"):
        read_crypto_metrics_daily_csv(header + row, max_epoch=snapshot - 1)


@pytest.mark.parametrize("which,key,value", [
    (0, "close_at", _START + 1), (0, "mid_low", 999), (0, "mid_high", 0), (0, "ask_close", 1),
    (0, "ticks", -1), (0, "spread_mean", -1), (0, "spread_max", 0), (0, "spread_close", -1),
    (0, "zero_tick_mins", 5), (1, "open", -1), (1, "mark_close", 0), (1, "prem_close", np.inf),
    (2, "taker_buy_quote_vol", 1e9), (2, "trades", -1), (2, "quote_volume", -1),
    (3, "mark_price", 0), (3, "funding_rate", np.inf), (3, "interval_hours", 0),
    (4, "date_epoch", _START + 1), (4, "open_interest", 0), (4, "open_interest_value", -1),
])
def test_readers_reject_invalid_measurements(which, key, value):
    readers = (read_gold_5m_csv, read_crypto_perp_5m_csv, read_crypto_spot_5m_csv,
               read_crypto_funding_csv, read_crypto_metrics_daily_csv)
    data = (_gold(_DATES[:1]), *_crypto(dates=_DATES[:1]))[which]
    data = {field: array[:1].copy() for field, array in data.items()}
    data[key][0] = value
    with pytest.raises(ValueError):
        readers[which](_csv(data))


def _deviation(values):
    return np.log(values[-1]) - np.log(values[-23:-1]).mean()


def _returns(o, c):
    return np.diff(np.log(np.r_[o[0], c]))


def test_gold_mid_rv_ranges_and_eight_micro_features():
    bars = _gold()
    s = compute_gold_sessions(bars)
    assert s["valid"].all() and s["micro_feature_names"] == GOLD_MICRO_FEATURES
    assert np.isnan(s["micro_features"][:22, 0]).all()
    block = {key: values[-96:] for key, values in bars.items()}
    o, h, l, c = (block["mid_" + key] for key in ("open", "high", "low", "close"))
    r = _returns(o, c)
    rv = r @ r
    bv = np.pi / 2 * 96 / 95 * np.abs(r[:-1] * r[1:]).sum()
    ranges = np.log(h / l) ** 2
    for key, expected in {"rv": rv, "bv": bv, "jump": max(rv - bv, 0), "c": min(rv, bv),
                          "rq": 32 * np.sum(r ** 4), "parkinson": ranges.sum() / (4 * np.log(2)),
                          "gk": np.sum(0.5 * ranges - (2 * np.log(2) - 1) * np.log(c / o) ** 2)}.items():
        assert s[key][-1] == pytest.approx(expected, rel=1e-10, abs=1e-18)
    spread = (bars["spread_mean"] / bars["mid_close"]).reshape(-1, 96).mean(axis=1)
    ticks = bars["ticks"].reshape(-1, 96).sum(axis=1)
    ask, bid = (np.sum(np.diff(np.log(block[key])) ** 2) for key in ("ask_close", "bid_close"))
    expected = [_deviation(spread), np.max(block["spread_max"] / c) / spread[-1],
                block["spread_close"][-1] / c[-1] / spread[-1], _deviation(ticks),
                _deviation(s["rv"] / ticks), _deviation(spread / np.sqrt(s["rv"])),
                block["zero_tick_mins"].sum() / 480, (ask - bid) / (ask + bid)]
    np.testing.assert_allclose(s["micro_features"][-1], expected, atol=1e-13)


def test_gold_rejects_zero_rv_partial_grid_and_degenerate_quotes():
    bars = _gold(_DATES[:5])
    for key in ("mid_open", "mid_high", "mid_low", "mid_close"):
        bars[key][:96] = 100
    bars["ticks"][96:192] = 0
    bars["spread_mean"][192:288] = 0
    for key in ("bid_close", "ask_close"):
        bars[key][288:384] = 100
    s = compute_gold_sessions(_without(bars, 390))
    assert not s["valid"].any()
    assert s["missing_reason"][0] == "zero_variance"
    assert s["missing_reason"][-1] == "incomplete_bars"
    assert np.isnan(s["rv"]).all()


def test_crypto_native_rv_flows_and_strict_boundary():
    perp, spot, funding, _ = _crypto()
    s = compute_crypto_sessions(perp, spot, funding)
    assert s["valid"].all() and s["micro_feature_names"] == CRYPTO_MICRO_FEATURES
    t = 22
    idx = slice(288 * t, 288 * (t + 1))
    r = _returns(perp["open"][idx], perp["close"][idx])
    assert s["rv"][t] == pytest.approx(r @ r, rel=1e-11)
    assert s["rs_neg"][t] == pytest.approx(np.sum(r[r < 0] ** 2), rel=1e-11)
    funding_at_close = np.flatnonzero(funding["calc_time"] == s["close_at"][t])[0]
    f = funding["funding_rate"][funding_at_close - 1]
    prev = funding["funding_rate"][funding_at_close - 7]
    assert f != funding["funding_rate"][funding_at_close]
    p = perp["prem_close"][idx]

    def flow(data):
        volume = data["quote_volume"][idx]
        signed = 2 * data["taker_buy_quote_vol"][idx] - volume
        return signed.sum() / volume.sum(), abs(signed).sum() / volume.sum()

    ip, up = flow(perp)
    ispot, us = flow(spot)
    trades = perp["trades"].reshape(-1, 288).sum(axis=1)[:t + 1]
    vol = perp["quote_volume"].reshape(-1, 288).sum(axis=1)[:t + 1]
    expected = [f, abs(f), f - prev, p.mean(), abs(p).mean(), p.std(), p[-1], ip, up, ispot, us, ispot - ip,
                _deviation(trades), np.log(vol[-1] / spot["quote_volume"][idx].sum()), _deviation(vol / trades)]
    np.testing.assert_allclose(s["micro_features"][t], expected, atol=1e-14)
    assert np.isnan(s["micro_features"][:t, 12]).all()


def test_missing_utc_day_and_incomplete_spot_break_trailing_windows():
    perp, spot, funding, _ = _crypto()
    perp = _without(perp, np.arange(288 * 25, 288 * 26))
    spot = _without(spot, 288 * 50 + 1)
    s = compute_crypto_sessions(perp, spot, funding)
    np.testing.assert_array_equal(np.flatnonzero(~s["valid"]), [25, 50])
    assert np.isnan(s["micro_features"][25:48, 12]).all()
    assert np.isfinite(s["micro_features"][48, 12])
    assert np.isnan(s["micro_features"][50:73, 12]).all()


def test_alpha_open_alignment_exact_marks_intervals_and_causal_features():
    sources = _sources()
    _, perps, spots, funds, metrics = sources
    sym = "BTCUSDT"
    p, spot, f, m = perps[sym], spots[sym], funds[sym], metrics[sym]
    day = 30
    d = _DATES[day]
    # Include a settlement exactly at exit and exclude one exactly at entry.
    f["calc_time"][day * 6 + 1] = d + 600
    f["calc_time"][day * 6 + 7] = d + _DAY + 600
    a = _alpha(sources)
    i = np.flatnonzero(a["dates"] == d)[0]
    assert a["decision_at"][i] == d + 300 and a["fill_at"][i] == d + 600
    assert a["next_fill_at"][i] == d + _DAY + 600
    assert a["snapshot_at"][i, 0] == d - 900
    assert a["exact_mark_accounting"] and a["leakage_checks_passed"] and a["coverage_gate_passed"]
    for key, bars in (("perp", p), ("spot", spot)):
        assert a[key + "_fill_open"][i, 0] == bars["open"][288 * day + 2]
        assert a[key + "_next_fill_open"][i, 0] == bars["open"][288 * (day + 1) + 2]
    held = (f["calc_time"] > d + 600) & (f["calc_time"] <= d + _DAY + 600)
    cash = np.sum(f["mark_price"][held] * f["funding_rate"][held])
    assert a["funding_event_count"][i, 0] == held.sum() == 6
    assert a["funding_cash_per_unit"][i, 0] == pytest.approx(cash)
    entry, exit_price = p["open"][day * 288 + 2], p["open"][(day + 1) * 288 + 2]
    assert a["total_return_24h"][i, 0] == pytest.approx((exit_price - entry - cash) / entry)
    s = compute_crypto_sessions(p, spot, f)
    diff = s["i_spot"] - s["i_perp"]
    daily, weekly = [f["funding_rate"][(f["calc_time"] > d - k * _DAY) & (f["calc_time"] <= d)].sum() / k
                     for k in (1, 7)]
    oi = m["open_interest"]
    growth = np.log(oi[day - 1] / oi[day - 2])
    rv22 = s["rv"][day - 22:day].mean()
    expected = [daily, weekly, s["prem_mean"][day - 1], s["prem_mean"][day - 7:day].mean(),
                diff[day - 1], diff[day - 7:day].mean(), s["u_perp"][day - 1], growth,
                np.log(oi[day - 1] / oi[day - 8]), daily * growth, s["log_perp_spot_vol"][day - 1],
                s["ret"][day - 1], s["ret"][day - 7:day].sum(), np.log(rv22)]
    assert a["feature_names"] == ALPHA_FEATURE_NAMES
    np.testing.assert_allclose(a["non_ohlc_features"][i, 0], expected[:11], atol=1e-14)
    np.testing.assert_allclose(a["ohlc_features"][i, 0], expected[11:], atol=1e-14)
    assert a["rv22"][i, 0] == pytest.approx(rv22)
    assert a["ls_ratio_feature"][i, 0] == pytest.approx(np.log(m["top_pos_ls_ratio"][day - 1] /
                                                               m["global_acct_ls_ratio"][day - 1]))
    cross = np.column_stack((a["non_ohlc_features"][i], a["ohlc_features"][i]))
    np.testing.assert_allclose(a["all_features"][i], (cross - cross.mean(axis=0)) / cross.std(axis=0))
    carry = cross[:, 0] + cross[:, 2]
    np.testing.assert_allclose(a["naive_carry_score"][i], -(carry - carry.mean()) / carry.std())
    assert a["dates"][a["split_indices"]["fit"][-1]] == _DATES[38]
    assert a["dates"][a["split_indices"]["audit"][-1]] == _DATES[-2]


def test_alpha_missing_metrics_exact_lags_zero_std_and_mark_rejection():
    sources = _sources()
    _, _, _, funding, metrics = sources
    for s, m in metrics.items():
        m["open_interest"][:] = 100
        m["top_pos_ls_ratio"][:] = np.nan
    metrics["BTCUSDT"] = _without(metrics["BTCUSDT"], 60)
    a = _alpha(sources)
    assert np.isnan(a["ls_ratio_feature"]).all()
    np.testing.assert_array_equal(a["dates"][~a["valid"][:, 0]], _DATES[[61, 62, 68]])
    assert np.all(a["all_features"][a["valid"]][:, 7:10] == 0)
    assert not a["coverage_gate_passed"]
    funding["ETHUSDT"]["mark_price"][-8] = 0
    with pytest.raises(ValueError, match="mark_price"):
        _alpha(sources)


def test_purged_fit_only_centering_and_leakage_controls():
    panel = build_non_ohlc_panel(*_sources(), **_OPTIONS)
    assert validate_no_future_leakage(panel)
    for domain, cohort in panel["risk"].items():
        assert cohort["coverage_gate_passed"]
        fit = cohort["splits"]["fit"]
        assert cohort["q1_mean"] == pytest.approx(fit["har_cjq_features"][:, 11].mean())
        for name, rows in cohort["splits"].items():
            assert len(rows["origin_close"]) > 0
            assert np.all(np.diff(rows["origin_close"]) >= 0)
            assert rows["label_end"].max() < int(np.datetime64(_RISK[name][1], "s").astype(int)) + _DAY
            x = rows["har_cjq_features"]
            np.testing.assert_allclose(x[:, 14], x[:, 0] * (x[:, 11] - cohort["q1_mean"]))
            assert rows["full_features"].shape[1] == (26 if domain == "gold" else 33)
            np.testing.assert_array_equal(rows["full_features"][:, :18], x)
            np.testing.assert_array_equal(rows["full_features"][:, 18:], rows["micro_features"])
            t = rows["session_index"][0]
            s = cohort["sessions"][rows["instrument"][0]]
            v = s["rv"][t - 21:t + 1]
            assert rows["a22"][0] == pytest.approx(v.mean())
            np.testing.assert_allclose(rows["har_std_features"][0], np.log([v[-1], v[-5:].mean(), v.mean()]))
            assert rows["target_rv"][0] == s["rv"][t + 1]
            assert rows["target_jump_ratio"][0] == pytest.approx(s["jump"][t + 1] / v.mean())
    alpha = panel["alpha"]
    alpha["snapshot_at"][0, 0] += 1
    with pytest.raises(ValueError, match="snapshot"):
        validate_no_future_leakage(panel)
    alpha["snapshot_at"][0, 0] -= 1
    alpha["next_fill_at"][0] += 300
    with pytest.raises(ValueError, match="fill"):
        validate_no_future_leakage(panel)
    alpha["next_fill_at"][0] -= 300
    rows = panel["risk"]["gold"]["splits"]["audit"]
    rows["label_end"][0] = rows["origin_close"][0]
    with pytest.raises(ValueError, match="risk gold audit"):
        validate_no_future_leakage(panel)


def test_mutating_every_future_source_cannot_rewrite_any_prior_feature():
    sources = _sources()
    base = build_non_ohlc_panel(*sources, **_OPTIONS)
    gold, perp, spot, funds, metrics = sources
    boundary = _DATES[61]
    for bars in (gold, *perp.values(), *spot.values()):
        mask = bars["close_at"] > boundary
        factor = 1.1 + 0.005 * np.sin(np.arange(mask.sum()))
        for key, values in bars.items():
            if key != "close_at":
                adjusted = values.astype(float)
                adjusted[mask] *= factor
                if key == "zero_tick_mins":
                    adjusted[mask] = 4 - values[mask]
                bars[key] = adjusted
    for f in funds.values():
        future = f["calc_time"] > boundary
        f["funding_rate"][future] += 0.003
        f["mark_price"][future] *= 1.2
    for m in metrics.values():
        future = m["snapshot_at"] > boundary
        for key in ("open_interest", "open_interest_value", "top_pos_ls_ratio", "global_acct_ls_ratio", "taker_ls_vol_ratio"):
            m[key][future] += 123
    changed = build_non_ohlc_panel(*sources, **_OPTIONS)
    for domain, cohort in base["risk"].items():
        for name, rows in cohort["splits"].items():
            other = changed["risk"][domain]["splits"][name]
            before = rows["origin_close"] <= boundary
            assert before.any()
            for key in ("origin_close", "a22", "har_std_features", "har_cjq_features", "micro_features", "full_features"):
                np.testing.assert_array_equal(rows[key][before], other[key][before])
        assert not np.array_equal(rows["full_features"][~before], other["full_features"][~before])
    a, b = base["alpha"], changed["alpha"]
    before = a["decision_at"] <= boundary
    for key in ("rv22", "non_ohlc_features", "ohlc_features", "all_features", "naive_carry_score",
                "ohlc_signal_features", "ls_ratio_feature"):
        np.testing.assert_array_equal(a[key][before], b[key][before])
    assert not np.array_equal(a["all_features"][~before], b["all_features"][~before])
    assert not np.array_equal(a["funding_cash_per_unit"], b["funding_cash_per_unit"])


def test_price_unit_change_preserves_micro_ratios():
    gold, perp, spot, funds, metrics = _sources()
    panel = build_non_ohlc_panel(gold, perp, spot, funds, metrics, **_OPTIONS)
    for bars in (gold, *perp.values(), *spot.values()):
        for key in bars:
            if key not in ("close_at", "ticks", "zero_tick_mins", "trades", "prem_close"):
                bars[key] = 10.0 * bars[key]
    for f in funds.values():
        f["mark_price"] *= 10
    scaled = build_non_ohlc_panel(gold, perp, spot, funds, metrics, **_OPTIONS)
    for domain in ("gold", "crypto"):
        for name, rows in panel["risk"][domain]["splits"].items():
            other = scaled["risk"][domain]["splits"][name]
            np.testing.assert_allclose(rows["micro_features"], other["micro_features"], rtol=0, atol=2e-12)


def test_loader_binds_manifest_hash_retained_rows_and_each_source(tmp_path):
    (tmp_path / "crypto").mkdir()
    manifest = {"cutoff_epoch": CUTOFF_EPOCH, "cutoff_date": CUTOFF_DATE, "files": {}}
    sources = {"xauusd_5m": _gold()}
    for suffix, data in zip(("perp_5m", "spot_5m", "funding", "metrics_daily"), _crypto()):
        sources["crypto/BTCUSDT_" + suffix] = data
    for key, data in sources.items():
        raw = _csv(data)
        manifest["files"][key] = {"csv_sha256": sha256(raw).hexdigest(), "rows": len(next(iter(data.values())))}
        if key == "xauusd_5m":
            (tmp_path / (key + ".csv.gz")).write_bytes(gzip.compress(raw + b"1767225600,not-numeric\n"))
        else:
            (tmp_path / (key + ".csv")).write_bytes(raw)
    path = tmp_path / "manifest.json"
    raw = json.dumps(manifest).encode()
    path.write_bytes(raw)
    digest = sha256(raw).hexdigest()
    options = dict(_OPTIONS, crypto_instruments=("BTCUSDT",))
    panel = load_non_ohlc_panel(tmp_path, expected_manifest_sha256=digest, **options)
    assert panel["manifest_sha256"] == digest
    assert panel["sources"]["xauusd_5m"]["excluded_post_cutoff_rows"] == 1
    assert panel["alpha"]["valid"].all()
    assert np.all(panel["alpha"]["all_features"] == 0)
    path.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        load_non_ohlc_panel(tmp_path, expected_manifest_sha256=digest, **options)
    for key, field, value in (("xauusd_5m", "rows", 1), ("crypto/BTCUSDT_metrics_daily", "csv_sha256", "0" * 64)):
        changed = json.loads(raw)
        changed["files"][key][field] = value
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="retained CSV"):
            load_non_ohlc_panel(tmp_path, **options)
