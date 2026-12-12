from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from kronos_ops.fx_panel import (
    ALL_CURRENCIES, BRENT_LAG, DEFAULT_VARIANCE_FLOOR, HORIZONS, SPLIT_BOUNDS,
    TRAIN_CURRENCIES, TRANSFER_CURRENCIES, filter_csv_by_max_date, load_fx_panel,
)


def synthetic_marks():
    rng = np.random.default_rng(1048)
    dates = pd.DatetimeIndex(np.concatenate([
        pd.bdate_range(f"{year}-01-01", periods=85).values
        for year in (2004, 2005, 2018, 2019, 2020, 2022, 2023, 2025)
    ]))
    changes = rng.normal(size=(len(dates), len(ALL_CURRENCIES)))
    prices = np.exp(np.cumsum(changes * 0.01, axis=0))
    fx = pd.DataFrame(prices, index=dates, columns=ALL_CURRENCIES)
    oil = pd.Series(80 * np.exp(np.cumsum(rng.normal(size=len(dates)) * 0.02)), index=dates)
    return fx, oil


def csv_sources(fx, oil):
    records = fx.rename_axis(index="Date", columns="Country").stack().rename("Exchange rate")
    return records.to_csv(), oil.rename_axis("Date").rename("Price").to_csv()


def make_panel(fx, oil, **kwargs):
    return load_fx_panel(*csv_sources(fx, oil), **kwargs)


def row_for(panel, name, t, currency="Australia"):
    split = panel["splits"][name]
    return np.flatnonzero((split["session_index"] == t) & (split["currency"] == currency)).item()


def test_filter_preserves_exact_bytes_and_does_not_parse_excluded_records(tmp_path):
    kept = "Date,Price\r\n2005-01-03,3.0\r\n2025-12-31,8.0"
    raw = kept.replace("2025", '2026-01-02,"broken,not-a-number\r\n2025')
    path = tmp_path / "prices.csv"
    path.write_bytes(raw.encode())
    for source in (raw, path, str(path)):
        text, digest, stats = filter_csv_by_max_date(source)
        assert text == kept
        assert digest == sha256(kept.encode()).hexdigest()
        assert stats == {"kept_rows": 2, "excluded_rows": 1}
    fx, oil = csv_sources(*synthetic_marks())
    panel = load_fx_panel(fx + '2026-02-01,"invalid\n', oil + "2026-01-01,-inf\n")
    assert panel["sources"]["fx"]["sha256"] == sha256(fx.encode()).hexdigest()
    assert panel["sources"]["brent"]["sha256"] == sha256(oil.encode()).hexdigest()


@pytest.mark.parametrize("bad", ["2026-02-29", "2025-1-01", "20251201", "2025-01-01T00:00:00"])
def test_filter_rejects_invalid_leading_dates(bad):
    with pytest.raises(ValueError):
        filter_csv_by_max_date(f"Date,Price\n{bad},10\n")
    with pytest.raises(ValueError, match="cutoff"):
        filter_csv_by_max_date("Date,Price\n2026-01-01,10\n", "2026-01-01")


def test_invalid_prices_and_duplicate_or_unregistered_currencies_are_rejected():
    fx = "Date,Country,Exchange rate\n2005-01-03,Euro,2\n"
    oil = "Date,Price\n2005-01-03,50\n"
    for bad in ("0", "-1", "inf", "NaN"):
        with pytest.raises(ValueError, match="positive and finite"):
            load_fx_panel(fx + f"2005-01-04,Euro,{bad}\n", oil)
        with pytest.raises(ValueError, match="positive and finite"):
            load_fx_panel(fx, oil + f"2005-01-04,{bad}\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_fx_panel(fx + "2005-01-03,Euro,1\n", oil)
    with pytest.raises(ValueError, match="duplicate"):
        load_fx_panel(fx, oil + "2005-01-03,51\n")
    with pytest.raises(ValueError, match="unknown"):
        load_fx_panel(fx + "2005-01-03,Atlantis,1\n", oil)
    for options in ({"train_currencies": ("Hong Kong",)}, {"transfer_currencies": ("China",)},
                    {"transfer_currencies": ("Canada",)}, {"train_currencies": ("Euro", "Euro")},
                    {"transfer_currencies": (), "train_currencies": ("Sweden",)}):
        with pytest.raises(ValueError, match="currenc"):
            load_fx_panel(fx, oil, **options)


def test_exact_appreciation_features_targets_and_compact_grids():
    fx, oil = synthetic_marks()
    panel = make_panel(fx, oil)
    split = panel["splits"]["train"]
    t = 130
    k = row_for(panel, "train", t)
    r = -100 * np.diff(np.log(fx.iloc[:, 0].values), prepend=np.nan)
    v = r ** 2 + DEFAULT_VARIANCE_FLOOR
    har = np.log([v[t], v[t-4:t+1].mean(), v[t-21:t+1].mean()])
    np.testing.assert_allclose(panel["fx_features"][t, 0], [r[t], abs(r[t]), *har])
    np.testing.assert_allclose(split["har_features"][k], har)
    np.testing.assert_allclose(split["global_factor"][k], panel["fx_features"][t, 1:8, 2:].mean(axis=0))
    assert split["origin"][k] == fx.index[t].value // 10**9
    assert split["session_index"].dtype == split["origin"].dtype == np.int64
    assert np.min(panel["splits"]["baseline_fit"]["session_index"]) == 43
    for j, h in enumerate(HORIZONS):
        path = np.r_[0, r[t+1:t+h+1].cumsum()]
        scale = np.sqrt(h * v[t-21:t+1].mean())
        expected = {"variance": v[t+1:t+h+1].mean(), "cum_return": path[-1], "causal_scale": scale,
                    "norm_return": path[-1] / scale, "downside": float(path[-1] < -scale),
                    "ref_range": np.ptp(path)}
        for name, value in expected.items():
            assert split[name][k, j] == pytest.approx(value)
        assert split["label_ends"][k, j] == fx.index[t+h].value // 10**9
    for stream, shape in (("fx", (*fx.shape, 5)), ("brent", (len(fx), 5))):
        grid, mask = panel[f"{stream}_std_grid"], panel[f"{stream}_obs_grid"]
        assert grid.shape == mask.shape == shape
        assert grid.dtype == np.float32 and mask.dtype == bool
        assert (grid[~mask] == 0).all()
        raw = panel[f"{stream}_features"]
        np.testing.assert_array_equal(mask, np.isfinite(raw))
        training = raw[(fx.index.year >= 2005) & (fx.index.year < 2020)]
        if stream == "fx":
            training = training[:, :8]
        training = training.reshape(-1, 5)
        mean, std = np.nanmean(training, axis=0), np.nanstd(training, axis=0)
        np.testing.assert_allclose(grid[mask], ((raw - mean) / std)[mask], rtol=1e-6)


def test_observed_zero_and_missing_holidays_have_distinct_history_and_label_effects():
    fx, oil = synthetic_marks()
    t = 130
    fx.iloc[t, 0] = np.nan
    fx.iloc[t, 1] = fx.iloc[t-1, 1]
    panel = make_panel(fx, oil)
    assert len(panel["sessions"]) == len(fx)
    assert np.isnan(panel["variance_grid"][t:t+2, 0]).all()
    assert not panel["fx_obs_grid"][t:t+2, 0].any()
    assert not panel["fx_obs_grid"][t+5, 0, 3] and panel["fx_obs_grid"][t+6, 0, 3]
    assert panel["fx_obs_grid"][t, 1].all()
    assert panel["fx_features"][t, 1, 0] == 0.0
    assert panel["variance_grid"][t, 1] == DEFAULT_VARIANCE_FLOOR
    train = panel["splits"]["train"]
    valid = train["session_index"][train["currency"] == "Australia"]
    assert t - 23 in valid and t + 44 in valid
    assert not np.isin(np.arange(t-22, t+44), valid).any()
    k = row_for(panel, "train", t, "Canada")
    np.testing.assert_allclose(train["global_factor"][k], panel["fx_features"][t, 2:8, 2:].mean(axis=0))


def test_purging_uses_the_longest_label_and_preserves_internal_baseline_boundaries():
    fx, oil = synthetic_marks()
    panel = make_panel(fx, oil)
    for name, (start, end) in SPLIT_BOUNDS.items():
        split = panel["splits"][name]
        assert split["origin"].min() >= pd.Timestamp(start).value // 10**9
        assert split["label_ends"][:, -1].max() <= pd.Timestamp(end).value // 10**9
        final = np.flatnonzero(fx.index <= end)[-1]
        assert split["session_index"].max() == final - 22
        transfer = name in ("transfer_adaptation_fit", "audit_transfer")
        assert set(split["currency"]) == set(TRANSFER_CURRENCIES if transfer else TRAIN_CURRENCIES)
    assert 84 in panel["splits"]["baseline_fit"]["session_index"]
    assert 84 not in panel["splits"]["baseline_bootstrap"]["session_index"]


def test_blank_holiday_cells_are_missing_while_malformed_rates_fail():
    fx, oil = synthetic_marks()
    t = 130
    stamp = fx.index[t].strftime("%Y-%m-%d")
    fx_lines = ["Date,Country,Exchange rate"]
    for date_idx, row in fx.iterrows():
        s = date_idx.strftime("%Y-%m-%d")
        for c, v in row.items():
            cell = "" if (s == stamp and c == "Australia") else f"{v:.8f}"
            fx_lines.append(f"{s},{c},{cell}")
    fx_text = "\n".join(fx_lines) + "\n"
    oil_text = "Date,Price\n" + "\n".join(f"{d.strftime('%Y-%m-%d')},{v:.8f}" for d, v in oil.items()) + "\n"
    panel = load_fx_panel(fx_text, oil_text)
    assert np.isnan(panel["variance_grid"][t:t+2, 0]).all()
    assert not panel["fx_obs_grid"][t:t+2, 0].any()
    bad_text = fx_text.replace(f"{stamp},Australia,\n", f"{stamp},Australia,N/A\n", 1)
    with pytest.raises(ValueError):
        load_fx_panel(bad_text, oil_text)


def test_brent_lag_observation_mask_and_native_return_calendar():
    fx, oil = synthetic_marks()
    t = 550
    s = t - BRENT_LAG
    oil = oil.drop(fx.index[s - 1])
    panel = make_panel(fx, oil)
    expected = 100 * np.log(oil.loc[fx.index[s]] / oil.loc[fx.index[s-2]])
    assert panel["brent_features"][t, 0] == pytest.approx(expected)
    assert not panel["brent_obs_grid"][t-1].any()
    oil.loc[fx.index[s+1:t+1]] *= 1.5
    changed = make_panel(fx, oil)
    np.testing.assert_array_equal(panel["brent_std_grid"][:t+1], changed["brent_std_grid"][:t+1])
    assert changed["brent_features"][t+1, 0] != panel["brent_features"][t+1, 0]


def test_transfer_missingness_does_not_control_the_calendar_or_in_universe_cohorts():
    fx, oil = synthetic_marks()
    original = make_panel(fx, oil)
    t = 550
    fx.iloc[t, -1] = np.nan
    fx.loc["2024-12-20", "New Zealand"] = 1.2
    changed = make_panel(fx, oil)
    np.testing.assert_array_equal(original["sessions"], changed["sessions"])
    for name in ("baseline_fit", "train", "val", "audit_in_universe"):
        np.testing.assert_array_equal(original["splits"][name]["origin"], changed["splits"][name]["origin"])
    audit = changed["splits"]["audit_transfer"]
    assert t not in audit["session_index"]
    assert (np.unique(audit["origin"], return_counts=True)[1] == 3).all()
    assert changed["split_metadata"]["audit_transfer"]["dropped_incomplete_date_rows"] == 2 * (22 + 44)
    assert changed["split_metadata"]["audit_in_universe"]["dropped_incomplete_date_rows"] == 0
