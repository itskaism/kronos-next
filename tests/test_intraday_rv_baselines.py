from __future__ import annotations

import numpy as np
import pytest
import torch

from kronos_ops.intraday_rv_baselines import (
    _per_instrument_wls_weights,
    compute_prequential_sf_har_anchors,
    fit_garch,
    fit_log_har,
    fit_predict_all_baselines,
    fit_predict_hist_gbdt_qlike_sf,
    fit_predict_quad_ridge_sf,
    forecast_garch,
    predict_expanding_per_asset_har,
    realized_garch_forecast,
)


@pytest.fixture(scope="module", autouse=True)
def _small_cpu_fits():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _day(year):
    return int(np.datetime64(f"{year}-01-01", "s").astype(np.int64))


def _slice(split, rows):
    return {k: v[rows].copy() for k, v in split.items()}


def _cohorts(c=1.0):
    rng = np.random.default_rng(651)
    dates = np.concatenate([_day(y) + np.arange(130) * 86400 for y in range(2013, 2021)])
    n = len(dates)
    vol = c**2 * np.exp(rng.normal(-9.5, 0.55, n + 21))
    returns = c * rng.normal(0.0, 0.01, n + 21)
    v = np.lib.stride_tricks.sliding_window_view(vol, 22)
    r = np.lib.stride_tricks.sliding_window_view(returns, 22)
    a22 = v.mean(axis=1)
    last = v[:, -1]
    five = v[:, -5:].mean(axis=1)
    x = rng.uniform(0.01, 0.8, (n, 18))
    x[:, 0] = np.log(last / a22)
    x[:, 1] = np.log(five / a22)
    for col, window in enumerate((1, 5, 22), start=8):
        x[:, col] = np.minimum(r[:, -window:], 0).mean(axis=1) / np.sqrt(a22)
    x[:, 14] = x[:, 0] * (x[:, 11] - x[dates < _day(2019), 11].mean())
    y = a22 * np.exp(0.55 * x[:, 0] + 0.4 * x[:, 5] + rng.normal(0, 0.25, n))
    split = {"instrument": np.full(n, "EURUSD"), "session_index": np.arange(n),
             "origin_date": dates, "origin_close": dates + 17 * 3600,
             "label_end": dates + 17 * 3600 + 5 * 86400, "target_rv": y, "a22": a22,
             "har_std_features": np.log(np.column_stack((last, five, a22))),
             "har_sf_features": x[:, :2], "har_cj_features": x[:, :11], "har_cjq_features": x,
             "rv_persistence": last, "ewma_094": np.average(v, weights=0.94**np.arange(21, -1, -1), axis=1)}
    return {"train": _slice(split, (dates >= _day(2015)) & (dates < _day(2019))),
            "baseline_fit": _slice(split, dates < _day(2019)),
            "adapt_dev": _slice(split, dates < _day(2019)),
            "adapt_dev_pre_audit": _slice(split, dates < _day(2020)),
            "val": _slice(split, (dates >= _day(2019)) & (dates < _day(2020))),
            "audit_in_universe": _slice(split, dates >= _day(2020))}


def test_weighted_log_har_and_rank_checks():
    w = _per_instrument_wls_weights(["A", "B", "A", "B"], [200, 3, 956, 1515])
    np.testing.assert_array_equal(w, [0.5, 0.25, 1.0, 1.0])
    x = np.arange(4.0)[:, None]
    ratio = np.array([0.5, 0.9, 1.0, 2.0])
    a = np.array([1.0, 0.1, 2.0, 3.0])
    beta, correction = fit_log_har(x, ratio * a, scale_a22=a, weights=w)
    residual = np.log(ratio) - beta[0] - beta[1] * x[:, 0]
    np.testing.assert_allclose([w @ residual, (w * x[:, 0]) @ residual], 0, atol=1e-13)
    assert correction == pytest.approx(w @ np.exp(residual) / w.sum())
    assert fit_log_har(x, ratio, smearing=False)[1] == 1
    with pytest.raises(ValueError, match="rank deficient"):
        fit_log_har(np.column_stack((x, x)), ratio)
    for invalid in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="positive finite"):
            fit_log_har(x, [1.0, 2.0, 3.0, invalid])


def test_all_scale_free_forecasts_equivariant_and_regimes_separate():
    def run(c):
        return fit_predict_all_baselines({"cohorts": {5: _cohorts(c)}}, horizons=(5,), include_garch=False)

    base, scaled = run(1.0), run(10.0)
    assert not base["fit_failures"] and not scaled["fit_failures"]
    assert not base["all_baselines_converged"]
    names = {"rv_persistence", "ma22", "ewma_094", "pooled_quad_ridge_sf", "pooled_hist_gbdt_qlike_sf"}
    for method in ("ols", "wls"):
        names.update({f"pooled_sf_har_{method}_raw", f"pooled_sf_har_{method}_smear",
                      f"pooled_sf_har_rsv_cj_{method}_smear", f"pooled_sf_har_rsv_cj_q_{method}_smear"})
    for split, models in base["predictions"][5].items():
        assert set(models) == set(base["regimes"])
        assert all(base["regimes"][m] == "zero_shot" for m in names)
        assert base["regimes"]["per_asset_har_expanding_ols_smear"] == "adapted"
        np.testing.assert_allclose(models["pooled_sf_har_ols_smear"], base["prequential_anchors"][5][split])
        for name in names:
            ratio = scaled["predictions"][5][split][name] / models[name]
            assert np.abs(np.log(ratio) - 2 * np.log(10.0)).max() < 1e-6, name


def test_prequential_anchors_only_use_mature_labels_and_freeze_before_evaluation():
    cohorts = _cohorts()
    fit = cohorts["baseline_fit"]
    cutoff = _day(2016)
    fit["label_end"][np.searchsorted(fit["origin_date"], cutoff) - 1] = cutoff
    anchors, meta = compute_prequential_sf_har_anchors(cohorts)
    assert meta["2016"]["max_label_end"] < cutoff
    for name in ("train", "val", "audit_in_universe", "adapt_dev_pre_audit"):
        cohorts[name]["target_rv"] *= 100
    after, _ = compute_prequential_sf_har_anchors(cohorts)
    for name in anchors:
        np.testing.assert_array_equal(anchors[name], after[name])
    fit["target_rv"][fit["label_end"] >= cutoff] *= 100
    mutated, _ = compute_prequential_sf_har_anchors(cohorts)
    earlier = cohorts["train"]["origin_date"] < _day(2017)
    np.testing.assert_array_equal(anchors["train"][earlier], mutated["train"][earlier])
    assert not np.array_equal(anchors["train"][~earlier], mutated["train"][~earlier])
    assert not np.array_equal(anchors["val"], mutated["val"])


def test_expanding_har_matches_refit_at_maturity_and_ignores_later_labels():
    cohorts = _cohorts()
    adapt, test = cohorts["adapt_dev"], cohorts["val"]
    test = _slice(test, np.random.default_rng(91).permutation(len(test["a22"])))
    predictions = predict_expanding_per_asset_har(adapt, test)
    for i in (0, 34, 67, 109):
        cutoff = test["origin_close"][i]
        mature = test["label_end"] <= cutoff
        x = np.vstack((adapt["har_std_features"], test["har_std_features"][mature]))
        y = np.concatenate((adapt["target_rv"], test["target_rv"][mature]))
        beta, smear = fit_log_har(x, y)
        expected = np.exp(beta[0] + test["har_std_features"][i] @ beta[1:]) * smear
        assert predictions[i] == pytest.approx(expected, rel=1e-10)
    assert (test["label_end"] == cutoff).any()
    test["target_rv"][~mature] *= 100
    mutated = predict_expanding_per_asset_har(adapt, test)
    before = test["origin_close"] <= cutoff
    np.testing.assert_array_equal(predictions[before], mutated[before])
    assert not np.array_equal(predictions[~before], mutated[~before])


def test_quadratic_ridge_drops_constants_and_does_not_fit_test_distribution():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(240, 4))
    y = np.exp(0.6 * x[:, 0] * x[:, 2] + 0.2 * x[:, 1]**2)
    scales = np.ones(len(y))
    forecast = fit_predict_quad_ridge_sf(x, y, scales, x[:60], scales[:60])
    augmented = np.column_stack((x, np.full(len(y), 0.3)))
    held = augmented.copy()
    held[60:, 4] = 200
    other = fit_predict_quad_ridge_sf(augmented, y, scales, held, scales)
    np.testing.assert_allclose(forecast, other[:60], rtol=1e-12)
    assert np.mean((np.log(forecast / y[:60]))**2) < 0.002


def test_histogram_qlike_learns_nonlinear_interaction_and_improves_training_loss():
    rng = np.random.default_rng(76)
    x = rng.uniform(-1.0, 1.0, (5000, 18))
    a = np.exp(rng.normal(-9.0, 0.5, len(x)))
    y = a * np.exp(1.6 * ((x[:, 0] > 0) & (x[:, 1] > 0)) + rng.normal(0, 0.1, len(x)))
    n = 3700
    forecast = fit_predict_hist_gbdt_qlike_sf(x[:n], y[:n], a[:n], x, a)
    beta, smear = fit_log_har(x[:n], y[:n], scale_a22=a[:n])
    linear = a * np.exp(beta[0] + x @ beta[1:]) * smear
    constant = a * np.mean(y[:n] / a[:n])

    def loss(f, rows):
        ratio = y[rows] / f[rows]
        return np.mean(ratio - 1 - np.log(ratio))

    assert loss(forecast, slice(n)) < loss(constant, slice(n))
    assert loss(forecast, slice(n, None)) < 0.4 * loss(linear, slice(n, None))


_REALIZED = {"omega": -0.6, "beta": 0.48, "gamma": 0.46, "xi": -0.4, "phi": 0.96,
             "tau1": -0.21, "tau2": 0.12, "sigma_u": 0.36}


def _simulate(model, n):
    rng = np.random.default_rng(2025)
    z, noise = rng.normal(size=(2, n))
    ret, rv = np.empty(n), np.empty(n)
    if model == "realized_garch":
        p = _REALIZED
        ell = -10.0
        for t in range(n):
            ret[t] = np.exp(0.5 * ell) * z[t]
            x = (p["xi"] + p["phi"] * ell + p["tau1"] * z[t] + p["tau2"] * (z[t]**2 - 1)
                 + p["sigma_u"] * noise[t])
            rv[t] = np.exp(x)
            ell = p["omega"] + p["beta"] * ell + p["gamma"] * x
    else:
        asym = 0.14 if model == "gjr_garch" else 0.0
        p = {"omega": 6e-6, "alpha": 0.1, "beta": 0.84 - asym / 2, "gamma": asym}
        variance = 1e-4
        for t in range(n):
            ret[t] = np.sqrt(variance) * z[t]
            rv[t] = variance
            variance = p["omega"] + p["beta"] * variance + (p["alpha"] + asym * (ret[t] < 0)) * ret[t]**2
    return {"valid": np.ones(n, dtype=bool), "ret": ret, "rv": rv, "close_at": np.arange(n)}, p


@pytest.mark.parametrize("model", ["garch", "gjr_garch", "realized_garch"])
def test_qmle_parameter_recovery_and_gap_restart(model):
    n = 32000 if model == "realized_garch" else 8000
    sessions, expected = _simulate(model, n + 500)
    sessions["valid"][2500] = False
    sessions["ret"][2500] = sessions["rv"][2500] = np.nan
    sessions["ret"][n:] = np.nan
    sessions["rv"][n:] = np.nan
    report = fit_garch(sessions, n - 1, model=model)
    assert report["converged"], report
    assert report["n_obs"] == n - 1 and len(report["starts"]) == 3
    assert report["grad_norm"] <= 1e-5
    assert report["stationarity_margin"] == pytest.approx(1 - report["rho"])
    assert report["rho"] <= 0.998 and np.isfinite(report["start_disagreement"])
    assert report["nll"] == min(s["nll"] for s in report["starts"] if s["converged"])
    params = report["params"]
    for key, value in expected.items():
        if key == "omega" and model != "realized_garch":
            assert params[key] == pytest.approx(value, rel=0.35)
        elif key in ("omega", "xi"):
            assert params[key] == pytest.approx(value, abs=0.5)
        else:
            assert params[key] == pytest.approx(value, abs=0.055)
    grid = forecast_garch(_slice(sessions, slice(n)), params)
    restarted = forecast_garch(_slice(sessions, slice(2501, n)), params)
    for h in (1, 5, 22):
        np.testing.assert_array_equal(grid[h][2501:], restarted[h])
        assert np.isfinite(grid[h]).all() and (grid[h] > 0).all()
    if model != "realized_garch":
        v = params["omega"] / report["stationarity_margin"]
        r = sessions["ret"][2501]
        next_v = params["omega"] + params["beta"] * v + (params["alpha"] + params["gamma"] * (r < 0)) * r**2
        assert grid[1][2501] == pytest.approx(next_v)
        expected_path = [next_v]
        for _ in range(21):
            expected_path.append(params["omega"] + report["rho"] * expected_path[-1])
        assert grid[22][2501] == pytest.approx(np.mean(expected_path))


def test_realized_garch_gaussian_mgf_matches_monte_carlo_and_rejects_divergence():
    rng = np.random.default_rng(651)
    p = _REALIZED
    ell = -9.1
    exact = realized_garch_forecast(ell, p)
    total = np.zeros(100000)
    for j in range(1, 23):
        z, noise = rng.normal(size=(2, len(total)))
        x = (p["xi"] + p["phi"] * ell + p["tau1"] * z + p["tau2"] * (z**2 - 1)
             + p["sigma_u"] * noise)
        total += np.exp(x)
        ell = p["omega"] + p["beta"] * ell + p["gamma"] * x
        if j in exact:
            means = total / j
            assert abs(means.mean() - exact[j]) < 4 * means.std() / np.sqrt(len(means))
    with pytest.raises(ValueError, match="MGF domain"):
        realized_garch_forecast(-9.1, dict(p, tau2=0.49999))


def test_orchestrator_filters_frozen_garch_on_the_origin_grid():
    cohorts = _cohorts()
    closes = np.concatenate([cohorts[name]["origin_close"] for name in ("baseline_fit", "val", "audit_in_universe")])
    sessions, _ = _simulate("realized_garch", len(closes))
    sessions["close_at"] = closes
    panel = {"cohorts": {5: cohorts}, "sessions": {"matched_core": {"EURUSD": sessions}}}
    result = fit_predict_all_baselines(panel, horizons=(5,))
    assert result["all_baselines_converged"], result["garch_diagnostics"]
    for name, year in (("val", 2019), ("audit_in_universe", 2020)):
        for model in ("garch", "gjr_garch", "realized_garch"):
            report = result["garch_diagnostics"][name]["EURUSD"][model]
            assert report["n_obs"] == (closes < _day(year)).sum()
            assert result["regimes"][model] == "adapted"
            grid = forecast_garch(sessions, report["params"], horizons=(5,))
            np.testing.assert_array_equal(result["predictions"][5][name][model],
                                          grid[5][cohorts[name]["session_index"]])


def test_orchestrator_no_substitution_when_mandatory_garch_fails():
    cohorts = _cohorts()
    dates = np.concatenate([cohorts[k]["origin_close"] for k in ("baseline_fit", "val", "audit_in_universe")])
    sessions = {"valid": np.ones(len(dates), dtype=bool), "ret": np.zeros(len(dates)),
                "rv": np.ones(len(dates)), "close_at": dates}
    panel = {"cohorts": {5: cohorts}, "sessions": {"matched_core": {"EURUSD": sessions}}}
    result = fit_predict_all_baselines(panel, horizons=(5,))
    assert not result["all_baselines_converged"] and not result["fit_failures"]
    for name, forecasts in result["predictions"][5].items():
        assert "pooled_sf_har_ols_smear" in forecasts
        for model in ("garch", "gjr_garch", "realized_garch"):
            assert model not in forecasts
            report = result["garch_diagnostics"][name]["EURUSD"][model]
            assert not report["converged"] and "degenerate" in report["error"]
