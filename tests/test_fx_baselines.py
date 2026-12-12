import numpy as np
import pytest

from kronos_ops.fx_baselines import (
    _session_weights, compute_prequential_har_anchors, fit_predict_log_har,
    run_statistical_baselines, select_statistical_champion,
)
from kronos_ops.fx_panel import HORIZONS, TRANSFER_CURRENCIES
from tests.test_fx_panel import make_panel, row_for, synthetic_marks


def test_wls_session_half_life_and_weighted_duan_smearing():
    ages = np.array([0, 756, 756, 1512])
    weights = _session_weights(2000 - ages)
    np.testing.assert_allclose(weights, [1, 0.5, 0.5, 0.25])
    x = np.array([[0], [0], [1], [1]])
    y = np.array([1.0, 8.0, 2.0, 128.0])
    test = np.array([[0], [1]])
    raw = fit_predict_log_har(x, y, test, weights=weights, smearing=False)
    np.testing.assert_allclose(raw, [2, 8])
    correction = np.average([0.5, 4, 0.25, 16], weights=weights)
    smeared = fit_predict_log_har(x, np.column_stack((y, y * 3)), test, weights=weights)
    np.testing.assert_allclose(smeared, np.array([[2, 6], [8, 24]]) * correction)
    ordinary = fit_predict_log_har(x, y, test)
    geometric = np.array([np.sqrt(8), 16])
    np.testing.assert_allclose(ordinary, geometric * np.mean(y / np.repeat(geometric, 2)))
    with pytest.raises(ValueError, match="rank deficient"):
        fit_predict_log_har(x * 0, y, test)
    with pytest.raises(ValueError, match="WLS"):
        fit_predict_log_har(x, y, test, weights=[1, 1, 1, 0])


def test_prequential_anchor_excludes_all_labels_ending_in_or_after_prediction_year():
    panel = make_panel(*synthetic_marks())
    anchors = compute_prequential_har_anchors(panel)
    splits = panel["splits"]
    fit, train = splits["baseline_fit"], splits["train"]
    cutoff = np.datetime64("2018-01-01", "s").astype(np.int64)
    past = fit["label_ends"][:, -1] < cutoff
    assert ((fit["origin"] < cutoff) & ~past).any()
    before_2019 = train["origin"] < np.datetime64("2019-01-01", "s").astype(np.int64)
    year = (train["origin"] >= cutoff) & before_2019
    expected = fit_predict_log_har(fit["har_features"][past], fit["variance"][past], train["har_features"][year])
    np.testing.assert_allclose(anchors["train"][year], expected)
    fit["variance"][~past] *= 4
    train["variance"][train["label_ends"][:, -1] >= cutoff] *= 4
    changed = compute_prequential_har_anchors(panel)
    np.testing.assert_array_equal(anchors["train"][before_2019], changed["train"][before_2019])
    assert not np.allclose(anchors["train"][~before_2019], changed["train"][~before_2019])
    assert not np.allclose(anchors["val"], changed["val"])


def test_baseline_keys_frozen_fit_and_ewma_with_missing_marks():
    fx, oil = synthetic_marks()
    fx.iloc[6, 0] = np.nan
    fx.iloc[115, 0] = np.nan
    panel = make_panel(fx, oil)
    results = run_statistical_baselines(panel)
    anchors = compute_prequential_har_anchors(panel)
    assert results["horizons"] == HORIZONS
    eligible = results["zero_shot_eligible"]
    assert len(eligible) == 16 and sum(eligible.values()) == 12
    for name, preds in results["splits"].items():
        split = panel["splits"][name]
        assert preds["keys"] == tuple(zip(split["currency"], split["origin"]))
        assert set(preds["variance"]) == set(eligible)
        for model, forecast in preds["variance"].items():
            assert eligible[model] == (not model.startswith("per_currency_"))
            assert forecast.shape == split["variance"].shape
            assert (forecast > 0).all() and np.isfinite(forecast).all()
        np.testing.assert_allclose(anchors[name], preds["variance"]["pooled_har_ols_smear"])
    t = 405
    k = row_for(panel, "val", t)
    v = panel["variance_grid"][:t+1, 0]
    observed = v[np.isfinite(v)]
    state = observed[:22].mean()
    for value in observed[22:]:
        state = 0.94 * state + 0.06 * value
    variance = results["splits"]["val"]["variance"]
    np.testing.assert_allclose(variance["ewma"][k], state)
    np.testing.assert_allclose(variance["persistence"][k], v[-1])
    np.testing.assert_allclose(variance["ma22"][k], v[-22:].mean())
    fit = panel["splits"]["baseline_fit"]
    np.testing.assert_allclose(variance["train_mean_const"][k], fit["variance"].mean(axis=0))
    x = np.column_stack((fit["har_features"], fit["global_factor"]))
    val = panel["splits"]["val"]
    test = np.column_stack((val["har_features"], val["global_factor"]))
    weights = 2 ** ((fit["session_index"] - fit["session_index"].max()) / 756.0)
    expected = fit_predict_log_har(x, fit["variance"], test, weights=weights)
    np.testing.assert_allclose(variance["pooled_har_factor_wls_smear"], expected)


def test_probability_quantiles_and_volatility_quintiles_use_pooled_training_only():
    panel = make_panel(*synthetic_marks())
    fit = panel["splits"]["baseline_fit"]
    result = run_statistical_baselines(panel)
    for name, preds in result["splits"].items():
        split = panel["splits"][name]
        for j in range(3):
            scale = split["causal_scale"][:, j]
            quantiles = np.percentile(fit["norm_return"][:, j], [10, 50, 90])
            np.testing.assert_allclose(preds["quantiles"][:, j], scale[:, None] * quantiles)
            events = fit["downside"][:, j]
            np.testing.assert_allclose(preds["downside_const"][:, j], events.mean())
            vol = fit["causal_scale"][:, j]
            bounds = [-np.inf, *np.percentile(vol, [20, 40, 60, 80]), np.inf]
            for lo, hi in zip(bounds, bounds[1:]):
                empirical = events[(lo < vol) & (vol <= hi)].mean()
                mask = (lo < scale) & (scale <= hi)
                assert mask.any()
                np.testing.assert_allclose(preds["downside_vol_quintile"][mask, j], empirical)


def test_mutating_future_marks_preserves_origin_features_anchors_and_all_forecasts():
    fx, oil = synthetic_marks()
    t = 550
    original = make_panel(fx, oil)
    shock = np.exp(np.linspace(0.1, 0.8, len(fx) - t - 1))
    fx.iloc[t+1:] *= shock[:, None]
    oil.iloc[t+1:] *= shock
    changed = make_panel(fx, oil)
    for key in ("fx_features", "fx_std_grid", "brent_features", "brent_std_grid"):
        np.testing.assert_array_equal(original[key][:t+1], changed[key][:t+1])
    anchors = [compute_prequential_har_anchors(p) for p in (original, changed)]
    results = [run_statistical_baselines(p)["splits"] for p in (original, changed)]
    for name in ("audit_in_universe", "audit_transfer"):
        rows = original["splits"][name]["session_index"] == t
        assert rows.any()
        assert not np.allclose(original["splits"][name]["variance"][rows], changed["splits"][name]["variance"][rows])
        np.testing.assert_array_equal(anchors[0][name][rows], anchors[1][name][rows])
        a, b = (r[name] for r in results)
        for model, values in a["variance"].items():
            np.testing.assert_array_equal(values[rows], b["variance"][model][rows])
        for key in ("quantiles", "downside_const", "downside_vol_quintile"):
            np.testing.assert_array_equal(a[key][rows], b[key][rows])


def test_transfer_mutation_cannot_change_fit_scalers_validation_or_selection():
    fx, oil = synthetic_marks()
    original = make_panel(fx, oil)
    fx.loc[:, list(TRANSFER_CURRENCIES)] **= 2.0
    changed = make_panel(fx, oil)
    np.testing.assert_array_equal(original["sessions"], changed["sessions"])
    for scaler in ("fx_scaler", "brent_scaler"):
        for moment in ("mean", "std"):
            np.testing.assert_array_equal(original[scaler][moment], changed[scaler][moment])
    for name in original["splits"]:
        np.testing.assert_array_equal(original["splits"][name]["global_factor"], changed["splits"][name]["global_factor"])
    a, b = [compute_prequential_har_anchors(p) for p in (original, changed)]
    for name in ("train", "val", "audit_in_universe"):
        np.testing.assert_array_equal(a[name], b[name])
    first, second = [run_statistical_baselines(p) for p in (original, changed)]
    for name in ("val", "audit_in_universe"):
        for model, values in first["splits"][name]["variance"].items():
            np.testing.assert_array_equal(values, second["splits"][name]["variance"][model])
    assert select_statistical_champion(first, original) == select_statistical_champion(second, changed)
    transfer = original["splits"]["audit_transfer"]
    adaptation = original["splits"]["transfer_adaptation_fit"]
    for country in TRANSFER_CURRENCIES:
        train, test = adaptation["currency"] == country, transfer["currency"] == country
        expected = fit_predict_log_har(adaptation["har_features"][train], adaptation["variance"][train],
                                       transfer["har_features"][test])
        values = first["splits"]["audit_transfer"]["variance"]["per_currency_har_ols_smear"]
        np.testing.assert_allclose(values[test], expected)


def test_champion_uses_only_eligible_validation_h5_and_breaks_ties_by_name():
    panel = make_panel(*synthetic_marks())
    results = run_statistical_baselines(panel)
    val = results["splits"]["val"]
    truth = panel["splits"]["val"]["variance"]
    for name, eligible in results["zero_shot_eligible"].items():
        forecast = truth.copy()
        if eligible:
            forecast[:, 1] *= 3.0
        if name in ("ma22", "ewma"):
            forecast[:, 1] = truth[:, 1] * 1.1
            forecast[:, [0, 2]] *= 100
        val["variance"][name] = forecast
    del results["splits"]["audit_in_universe"], results["splits"]["audit_transfer"]
    assert select_statistical_champion(results, panel) == "ewma"
    val["keys"] = val["keys"][::-1]
    with pytest.raises(ValueError, match="keys"):
        select_statistical_champion(results, panel)
