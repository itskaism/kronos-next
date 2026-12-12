"""Offline clock, provenance, purging and scale-equivariance controls for E3."""
from __future__ import annotations

import gzip
from hashlib import sha256
import json

import numpy as np
import pytest

from kronos_ops.intraday_rv_panel import (
    CORE_BARS, CORE_END_SEC, CORE_START_SEC, CUTOFF_DATE, CUTOFF_EPOCH, HISTORY, NATIVE_BARS,
    build_intraday_rv_panel, compute_session_metrics, load_intraday_rv_panel,
    read_5m_bars_csv, rescale_bars_log_space,
)

_HEADER = b"close_at,open,high,low,close,volume\r\n"
_EPOCH = int(np.datetime64("2018-01-01", "s").astype(np.int64))
_ONE_DEV = {"dev_instruments": ("EURUSD",), "unseen_instruments": (), "unseen_class_instruments": ()}


def _days(n, start="2018-01-01"):
    return np.busday_offset(start, np.arange(n), roll="forward").astype("datetime64[s]").astype(np.int64)


def _bars(days, *, native=False):
    size = NATIVE_BARS if native else CORE_BARS
    row = np.arange(len(days))[:, None]
    k = np.arange(size)
    clock = days[:, None] + (0 if native else CORE_START_SEC) + 300 * (k + 1)
    r = (0.001 + row * 0.000005) * (np.cos(0.71 * k + 0.32 * row) + 0.25 * np.sin(0.2 * k))
    r[:, 25] -= 0.003 * (row[:, 0] % 4)
    close = (123.0 + row * 0.03) * np.exp(np.cumsum(r, axis=1))
    opening = np.column_stack((123.0 + row[:, 0] * 0.03, close[:, :-1]))
    high = np.maximum(opening, close) * np.exp(0.0002)
    low = np.minimum(opening, close) * np.exp(-0.0003)
    return {"close_at": clock.ravel(), "open": opening.ravel(), "high": high.ravel(), "low": low.ravel(),
            "close": close.ravel(), "volume": np.ones(clock.size)}


def _drop(bars, remove):
    return {key: np.delete(values, remove) for key, values in bars.items()}


def _csv(bars):
    lines = (",".join(map(str, row)) + "\n" for row in zip(*bars.values()))
    return _HEADER + "".join(lines).encode()


def _panel(bars, **options):
    return build_intraday_rv_panel({"EURUSD": bars}, **_ONE_DEV, **options)


def test_cutoff_before_ohlc_parsing_preserves_exact_bytes(tmp_path):
    kept = _HEADER + b"1767225000,1,2,0.5,1,0\n1767225300,2,3,1,1,20\r\n"
    text = kept + b"1767225600,not,market,data\r\n1767225900,not,a,float,NaN,inf"
    path = tmp_path / "bars.csv.gz"
    path.write_bytes(gzip.compress(text))
    for source in (text, text.decode(), path):
        bars, stats = read_5m_bars_csv(source)
        assert stats["csv_sha256"] == sha256(kept).hexdigest()
        assert stats["excluded_post_cutoff_rows"] == 2
        assert stats["kept_rows"] == 2
        np.testing.assert_array_equal(bars["close_at"], [1767225000, 1767225300])
        assert bars["close_at"].dtype == np.int64
        assert all(values.dtype == np.float64 for key, values in bars.items() if key != "close_at")
    _, stats = read_5m_bars_csv(text, max_epoch=1767225000)
    assert stats["excluded_post_cutoff_rows"] == 3
    with pytest.raises(ValueError, match="cutoff"):
        read_5m_bars_csv(text, max_epoch=CUTOFF_EPOCH + 1)


@pytest.mark.parametrize("row", [
    b"300.0,1,2,1,1,1", b"301,1,2,1,1,1", b"300,1,2,1,1,1\n300,1,2,1,1,1",
    b"600,1,2,1,1,1\n300,1,2,1,1,1", b"300,0,1,0,1,1", b"300,1,1,1,2,1",
    b"300,1,2,2,2,1", b"300,1,inf,1,2,1", b"300,1,2,1,nan,1", b"300,1,2,1,2,-1",
    b"300,1,2,1,2,inf", b"300,1,2,1,2,3,4",
])
def test_reader_rejects_invalid_grid_prices_and_volume(row):
    with pytest.raises(ValueError):
        read_5m_bars_csv(_HEADER + row)


def test_reader_rejects_wrong_header_and_symlinks(tmp_path):
    with pytest.raises(ValueError, match="header"):
        read_5m_bars_csv(_HEADER.replace(b"volume", b"Volume"))
    real = tmp_path / "real.csv"
    real.write_bytes(_HEADER + b"300,1,2,1,1,1")
    link = tmp_path / "link.csv"
    link.symlink_to(real)
    with pytest.raises(OSError, match="symlink"):
        read_5m_bars_csv(link)


@pytest.mark.parametrize("removed", [[], [23], [9, 14, 15, 42, 66]])
def test_gap_safe_bipower_and_session_metrics(removed):
    bars = _drop(_bars(_days(1)), removed)
    record = compute_session_metrics(bars)
    k = np.delete(np.arange(96), removed)
    spans = np.diff(k, prepend=-1)
    r = np.diff(np.log(np.r_[bars["open"][0], bars["close"]]))
    pair = (spans[:-1] == 1) & (spans[1:] == 1)
    bv = np.pi / 2 * 96 / pair.sum() * np.abs(r[1:] * r[:-1])[pair].sum()
    v = np.sum(r ** 2)
    log_range = np.log(bars["high"] / bars["low"])
    log_body = np.log(bars["close"] / bars["open"])
    assert record["valid"].tolist() == [True]
    assert record["is_full"].tolist() == [not removed]
    assert record["bar_count"].tolist() == [96 - len(removed)]
    assert record["close_at"][0] == _EPOCH + CORE_END_SEC
    expected = {"ret": r.sum(), "rv": v, "bv": bv, "rs_neg": np.sum(r[r < 0] ** 2),
                "jump": max(v - bv, 0), "rq": 32 * np.sum(r ** 4),
                "parkinson": np.sum(log_range ** 2) / (4 * np.log(2)),
                "gk": np.sum(0.5 * log_range ** 2 - (2 * np.log(2) - 1) * log_body ** 2)}
    for key, value in expected.items():
        assert record[key][0] == pytest.approx(value, rel=1e-10, abs=1e-16)
    profile = np.bincount(k // 24, weights=r ** 2) / v
    np.testing.assert_allclose(record["profile"][0], profile, rtol=1e-10)
    for stride, key in ((2, "rv10"), (3, "rv15")):
        coarse = {bucket // stride: close for bucket, close in zip(k, bars["close"])}
        prices = np.array([bars["open"][0], *coarse.values()])
        expected_rv = np.sum(np.log(prices[1:] / prices[:-1]) ** 2)
        assert record[key][0] == pytest.approx(expected_rv, rel=1e-11)


@pytest.mark.parametrize("removed", [[0], [95], list(range(11, 17))])
def test_incomplete_session_rejected(removed):
    record = compute_session_metrics(_drop(_bars(_days(1)), removed))
    assert not record["valid"][0]
    assert record["missing_reason"] == ["incomplete_bars"]
    assert np.isnan(record["rv"][0])


def test_zero_variance_no_adjacent_pairs_and_coarse_zero():
    bars = _bars(_days(1))
    for key in ("open", "close", "high", "low"):
        bars[key].fill(1.0)
    flat = compute_session_metrics(bars)
    assert flat["missing_reason"] == ["zero_variance"]
    assert not flat["valid"][0] and np.isnan(flat["rv"][0])
    bars["close"][::2] = bars["high"][::2] = 2.0
    coarse_flat = compute_session_metrics(bars)
    assert coarse_flat["valid"][0] and np.isnan(coarse_flat["rv10"][0])
    sparse = compute_session_metrics(_drop(bars, np.arange(1, 95)), min_bars=2)
    assert sparse["missing_reason"] == ["no_adjacent_pairs"]
    assert not sparse["valid"][0]


def test_core_calendar_excludes_zero_bar_dates_weekends_and_outside_buckets():
    days = _EPOCH + np.array([0, 2, 4, 5, 6, 7]) * 86400
    bars = _bars(days, native=True)
    record = compute_session_metrics(bars)
    np.testing.assert_array_equal(record["date_epoch"], days[[0, 1, 2, 5]])
    np.testing.assert_array_equal(record["bar_count"], [96] * 4)
    stats = record["coverage_stats"]
    assert stats["total_weekdays"] == 6 and stats["zero_bar_holiday_days"] == 2
    assert stats["by_year"]["2018"]["observed_sessions"] == 4
    native = compute_session_metrics(bars, session_mode="native_247", require_full=True)
    np.testing.assert_array_equal(native["date_epoch"], days)
    np.testing.assert_array_equal(native["close_at"], days + 86400)
    assert native["valid"].all()
    weekend_only = compute_session_metrics(_bars(days[3:5]))
    assert weekend_only["valid"].size == 0
    assert weekend_only["profile"].shape == (0, 4)


def test_ewma_resets_on_invalid_session_and_horizons_do_not_intersect():
    days = _days(78)
    failure = 43
    bars = _drop(_bars(days), failure * CORE_BARS)
    panel = _panel(bars)
    sessions = panel["sessions"]["matched_core"]["EURUSD"]
    rv, ewma = sessions["rv"], sessions["ewma_094"]
    assert np.isnan(ewma[:21]).all()
    assert ewma[21] == pytest.approx(rv[:22].mean())
    assert ewma[22] == pytest.approx(0.94 * ewma[21] + 0.06 * rv[22])
    assert np.isnan(ewma[failure:failure + HISTORY]).all()
    assert ewma[failure + HISTORY] == pytest.approx(rv[failure + 1:failure + 23].mean())
    assert sessions["coverage_stats"]["by_year"]["2018"]["missing_reasons"] == {"incomplete_bars": 1}
    for horizon in (1, 5, 22):
        rows = panel["cohorts"][horizon]["train"]
        expected = [i for i in range(21, len(days) - horizon) if not i - 21 <= failure <= i + horizon]
        np.testing.assert_array_equal(rows["session_index"], expected)
        assert (21 in rows["session_index"]) == (horizon < 22)
        assert np.isfinite(rows["ewma_094"]).all()
        for key in ("rv", "rv10", "rv15"):
            targets = [sessions[key][i + 1:i + horizon + 1].mean() for i in expected]
            np.testing.assert_allclose(rows["target_" + key], targets, rtol=1e-13)


def test_split_boundaries_and_training_only_statistics():
    days = _days(120, "2018-09-03")
    panel = _panel(_bars(days))
    start_2019 = int(np.datetime64("2019-01-01", "s").astype(np.int64))
    for h, cohorts in panel["cohorts"].items():
        train, val = cohorts["train"], cohorts["val"]
        last = np.searchsorted(days, start_2019) - 1
        assert train["session_index"][-1] == last - h
        assert train["label_end"][-1] == days[last] + CORE_END_SEC < start_2019
        assert val["origin_close"][0] == start_2019 + CORE_END_SEC
        assert cohorts["adapt_dev"]["label_end"][-1] < start_2019
        assert cohorts["adapt_dev_pre_audit"]["label_end"][-1] > start_2019
        q_mean = cohorts["baseline_fit"]["har_cjq_features"][:, 11].mean()
        assert panel["q1_mean"][h] == pytest.approx(q_mean)
        x = val["har_cjq_features"]
        np.testing.assert_allclose(x[:, 14], x[:, 0] * (x[:, 11] - q_mean), atol=1e-15)
    for key, stats in panel["scalers"].items():
        values = panel["cohorts"][1]["train"][key]
        sample = values.reshape(-1, values.shape[-1])
        np.testing.assert_allclose(stats["mean"], sample.mean(axis=0), atol=1e-14)
        np.testing.assert_allclose(stats["std"], np.where(np.ptp(sample, axis=0) > 0, sample.std(axis=0), 1))
    assert panel["q1_mean"][1] != panel["q1_mean"][22]


def test_tabular_ratios_and_origin_specific_normalization():
    panel = _panel(_bars(_days(58)))
    s = panel["sessions"]["matched_core"]["EURUSD"]
    rows = panel["cohorts"][5]["train"]
    i = 7
    t = rows["session_index"][i]
    v = s["rv"][t - 21:t + 1]
    a = v.mean()
    m = np.array([v[-1], v[-5:].mean(), a])
    np.testing.assert_allclose(rows["har_std_features"][i], np.log(m))
    np.testing.assert_allclose(rows["har_sf_features"][i], np.log(m[:2] / a))
    np.testing.assert_allclose(rows["seq_scale_free"][i, :, 0], np.log(v / a))
    np.testing.assert_allclose(rows["seq_scale_free"][i, :, 1], s["ret"][t - 21:t + 1] / np.sqrt(a))
    table = rows["har_cjq_features"][i]
    np.testing.assert_array_equal(rows["har_cj_features"][i], table[:11])
    for j, n in enumerate((1, 5, 22)):
        hist = slice(t - n + 1, t + 1)
        denom = v[-n:].sum()
        expected = [s["jump"][hist].sum() / denom, s["rs_neg"][hist].sum() / denom,
                    np.minimum(s["ret"][hist], 0).sum() / (n * np.sqrt(a)),
                    np.sqrt(s["rq"][hist]).sum() / denom, s["parkinson"][hist].sum() / denom]
        np.testing.assert_allclose(table[np.array([2, 5, 8, 11, 15]) + j], expected, rtol=1e-13)


def test_multiple_dev_clocks_and_post_fit_mutation_do_not_change_scalers():
    days = _days(95)
    end = str(np.datetime64(int(days[60]), "s").astype("datetime64[D]"))
    start_val = str(np.datetime64(int(days[61]), "s").astype("datetime64[D]"))
    bounds = {"train": ("2018-01-01", end), "baseline_fit": ("2018-01-01", end),
              "val": (start_val, "2018-12-31")}
    first = _bars(days)
    second = _bars(np.delete(days, [25, 39, 60]))
    altered = {key: values.copy() for key, values in first.items()}
    altered["high"][61 * 96:] *= 1.5
    altered["low"][61 * 96:] /= 1.5
    altered["close"][61 * 96::2] *= 1.2
    options = {**_ONE_DEV, "dev_instruments": ("EURUSD", "BRENTCMDUSD"), "split_bounds": bounds}
    base, mutated = (build_intraday_rv_panel({"EURUSD": bars, "BRENTCMDUSD": second}, **options)
                     for bars in (first, altered))
    assert base["q1_mean"] == mutated["q1_mean"]
    for key, scaler in base["scalers"].items():
        for name, statistic in scaler.items():
            np.testing.assert_array_equal(statistic, mutated["scalers"][key][name])
    rows = base["cohorts"][5]["train"]
    assert np.all(np.diff(rows["origin_close"]) >= 0)
    for i, (symbol, cls) in enumerate((("EURUSD", "fx"), ("BRENTCMDUSD", "commodity"))):
        mask = rows["instrument"] == symbol
        assert mask.any() and np.all(rows["asset_class"][mask] == cls)
        assert np.all(rows["instrument_index"][mask] == i)
        s = base["sessions"]["matched_core"][symbol]
        t = rows["session_index"][mask]
        np.testing.assert_array_equal(rows["origin_close"][mask], s["close_at"][t])
        np.testing.assert_array_equal(rows["label_end"][mask], s["close_at"][t + 5])
        assert rows["label_end"][mask].max() <= days[60] + CORE_END_SEC
    assert not np.array_equal(base["cohorts"][5]["val"]["target_rv"], mutated["cohorts"][5]["val"]["target_rv"])


def test_constant_channels_are_inactive_without_floors():
    days = _days(49)
    bars = _bars(days)
    for values in (bars["open"], bars["close"], bars["high"], bars["low"]):
        values.reshape(-1, 96)[:] = values[:96]
    panel = _panel(bars)
    for key, scaler in panel["scalers"].items():
        assert not scaler["active_mask"].any(), key
        np.testing.assert_array_equal(scaler["std"], np.ones_like(scaler["std"]))


def test_unseen_sessions_coverage_denominator_and_native_stress_are_separate():
    audit = _days(31, "2020-01-01")
    days = np.r_[_days(50), audit]
    gap = (len(days) - 5) * CORE_BARS + 8
    bars = _drop(_bars(days), gap)
    native = _drop(_bars(days, native=True), 0)
    inputs = {s: bars for s in ("EURUSD", "USDCAD", "BTCUSDT")}
    options = dict(dev_instruments=("EURUSD",), unseen_instruments=("USDCAD",),
                   unseen_class_instruments=("BTCUSDT",), native_crypto_bars={"BTCUSDT": native},
                   min_eligible_h1_rate=0.8, min_audit_h1_count=25)
    panel = build_intraday_rv_panel(inputs, **options)
    assert panel["coverage_gate_passed"]
    assert panel["coverage"]["EURUSD"]["audit_h1_count"] == 30
    assert panel["coverage"]["BTCUSDT"]["audit_h1_count"] == 25
    assert panel["coverage"]["BTCUSDT"]["eligible_h1_rate"] == pytest.approx(25 / 30)
    rows = panel["cohorts"][1]
    assert set(rows["train"]["instrument"]) == {"EURUSD"}
    assert set(rows["adapt_unseen_instruments"]["instrument"]) == {"USDCAD"}
    assert set(rows["audit_unseen_class"]["instrument"]) == {"BTCUSDT"}
    assert rows["audit_unseen_class"]["history_full"].all()
    assert not rows["audit_in_universe"]["target_full"].all()
    assert len(rows["audit_crypto_native"]["label_end"]) == 30
    assert np.all(rows["audit_crypto_native"]["origin_close"] % 86400 == 0)
    assert not panel["sessions"]["native_247"]["BTCUSDT"]["valid"][0]
    failed = build_intraday_rv_panel(inputs, **{**options, "min_audit_h1_count": 26})
    assert not failed["coverage_gate_passed"]


def test_manifest_binds_raw_manifest_and_retained_csv_bytes(tmp_path):
    daily = _csv(_bars(_days(47), native=True))
    matched = _csv(_bars(_days(47)))
    (tmp_path / "EURUSD.csv").write_bytes(matched)
    (tmp_path / "BTCUSDT.csv.gz").write_bytes(gzip.compress(matched))
    (tmp_path / "BTCUSDT_native247.csv.gz").write_bytes(gzip.compress(daily))
    options = {**_ONE_DEV, "unseen_class_instruments": ("BTCUSDT",)}
    with pytest.raises(ValueError, match="manifest"):
        load_intraday_rv_panel(tmp_path, expected_manifest_sha256="0" * 64, **options)
    files = {key: {"csv_sha256": sha256(text).hexdigest(), "rows_5m": text.count(b"\n") - 1, "mode": mode}
             for key, text, mode in (("EURUSD", matched, "matched_core"), ("BTCUSDT", matched, "matched_core"),
                                     ("BTCUSDT_native247", daily, "native_247"))}
    raw = json.dumps({"cutoff_epoch": CUTOFF_EPOCH, "cutoff_date": CUTOFF_DATE, "files": files}).encode()
    (tmp_path / "manifest.json").write_bytes(raw)
    digest = sha256(raw).hexdigest()
    panel = load_intraday_rv_panel(tmp_path, expected_manifest_sha256=digest, **options)
    assert panel["manifest_sha256"] == digest
    assert panel["sessions"]["native_247"]["BTCUSDT"]["valid"].all()
    with pytest.raises(ValueError, match="SHA-256"):
        load_intraday_rv_panel(tmp_path, expected_manifest_sha256="0" * 64, **options)
    (tmp_path / "EURUSD.csv").write_bytes(matched.replace(b"\r\n", b"\n"))
    with pytest.raises(ValueError, match="retained CSV"):
        load_intraday_rv_panel(tmp_path, expected_manifest_sha256=digest, **options)


@pytest.mark.parametrize("factor", [0.1, 10.0])
def test_log_price_mutation_exact_scale_laws(factor):
    bars = _drop(_bars(_days(67)), [15, 104, 405, 924])
    scaled = rescale_bars_log_space(bars, factor)
    np.testing.assert_array_equal(scaled["close_at"], bars["close_at"])
    np.testing.assert_array_equal(scaled["volume"], bars["volume"])
    assert np.all(scaled["low"] <= np.minimum(scaled["open"], scaled["close"]))
    assert np.all(scaled["high"] >= np.maximum(scaled["open"], scaled["close"]))
    original, mutated = _panel(bars), _panel(scaled)
    base, other = (panel["sessions"]["matched_core"]["EURUSD"] for panel in (original, mutated))
    for key, power in (("rv", 2), ("bv", 2), ("rq", 4)):
        assert np.max(np.abs(np.log(other[key] / base[key]) - power * np.log(factor))) < 1e-12
    for h in (1, 5, 22):
        a, b = (panel["cohorts"][h]["train"] for panel in (original, mutated))
        for key in ("seq_scale_free", "seq_profile", "har_sf_features", "har_cj_features", "har_cjq_features"):
            assert np.max(np.abs(a[key] - b[key])) < 1e-12, key
        shift = 2 * np.log(factor)
        for key in ("a22", "target_rv"):
            assert np.max(np.abs(np.log(b[key] / a[key]) - shift)) < 1e-12
        assert np.max(np.abs((b["seq_log_a22"] - a["seq_log_a22"]) - shift)) < 1e-12
