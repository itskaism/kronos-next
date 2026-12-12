from __future__ import annotations

import numpy as np
import pytest
import torch

from kronos_ops.fx_evidence import holm_bonferroni
from kronos_ops.non_ohlc_alpha import (
    construct_hysteresis_weights,
    evaluate_alpha_gate,
    run_e4_alpha,
    simulate_perp_portfolio,
    simulate_spot_perp_carry,
)


PRIMARY = "xsec_perp_ridge_non_ohlc"
COMPARATORS = ("cash", "ohlc_momentum_reversal", "naive_funding_premium_carry")


@pytest.mark.parametrize("weight", [0.75, -0.75])
def test_multiple_settlements_use_mark_not_fill_and_correct_funding_sign(weight):
    marks = np.array([112.0, 98.0, 111.0])
    rates = np.array([0.0007, 0.0001, 0.0004])
    funding = float(marks @ rates)
    path = simulate_perp_portfolio([[weight]], [[100]], [[100]], [[funding]], cost_bps=0)
    expected = -(weight / 100) * (112 * 0.0007 + 98 * 0.0001 + 111 * 0.0004)
    np.testing.assert_allclose(path["funding_return"], [expected], rtol=0, atol=1e-12)
    np.testing.assert_allclose(path["net_return"], [expected], rtol=0, atol=1e-12)
    np.testing.assert_allclose(path["equity"], [1, 1 + expected], rtol=0, atol=1e-12)
    assert path["gross_price_return"][0] == 0.0


def test_same_target_weight_rebalances_drifted_coins_and_charges_liquidation():
    fee = 0.0007
    q0 = 0.5 / 100
    capital = 1 + q0 * 20 - fee * 0.5
    q1 = 0.5 * capital / 120
    rebalance = 120 * abs(q1 - q0)
    assert rebalance > 0
    prices = ([[0.5], [0.5]], [[100], [120]], [[120], [125]], [[0], [0]])
    held = simulate_perp_portfolio(*prices, cost_bps=7, charge_final_exit=False)
    closed = simulate_perp_portfolio(*prices, cost_bps=7)
    assert held["turnover"][1] == pytest.approx(rebalance / capital, abs=1e-12)
    assert held["cost_return"][1] == pytest.approx(-fee * rebalance / capital, abs=1e-12)
    traded = rebalance + 125 * q1
    assert closed["turnover"][1] == pytest.approx(traded / capital, abs=1e-12)
    assert closed["equity"][-1] == pytest.approx(capital + q1 * 5 - fee * traded, abs=1e-12)
    np.testing.assert_allclose(closed["gross_price_return"] + closed["funding_return"]
                               + closed["cost_return"], closed["net_return"], atol=1e-12)


def test_missing_inactive_quotes_are_ignored_but_an_exit_needs_its_price():
    prices = np.array([[100, np.nan], [101, np.nan]])
    end = np.array([[101, np.nan], [np.nan, np.nan]])
    funding = np.array([[0.0, np.nan], [np.nan, np.nan]])
    weights = [[0.5, 0.0], [0.0, 0.0]]
    path = simulate_perp_portfolio(weights, prices, end, funding, cost_bps=0)
    assert path["turnover"][1] == pytest.approx(0.505 / 1.005)
    prices[1, 0] = np.nan
    with pytest.raises(ValueError, match="price"):
        simulate_perp_portfolio(weights, prices, end, funding)
    with pytest.raises(ValueError, match="bankrupt"):
        simulate_perp_portfolio([[-1]], [[100]], [[201]], [[0]])


def test_rank_five_and_six_stay_then_rank_seven_is_replaced_and_sparse_day_goes_to_cash():
    order = np.array([
        np.arange(14),
        [0, 1, 4, 5, 2, 3, 6, 7, 10, 11, 8, 9, 12, 13],
        [0, 1, 4, 5, 2, 6, 3, 10, 7, 11, 8, 9, 12, 13],
        np.arange(14), np.arange(14),
    ])
    scores = -np.argsort(order).astype(float)
    valid = np.ones_like(scores, dtype=bool)
    valid[3, 0] = False
    valid[4, 7:] = False
    scores[~valid] = np.nan
    rv = np.ones_like(scores)
    rv[:, [1, 13]] = 1e-8
    rv[:, 2] = 4
    rv[~valid] = np.nan
    w = construct_hysteresis_weights(scores, rv, valid, ema_half_life=0.01)
    np.testing.assert_allclose(w.sum(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(abs(w).sum(axis=1), [1, 1, 1, 1, 0], atol=1e-12)
    assert abs(w).max() <= 0.20 + 1e-12
    np.testing.assert_allclose(w[0, :4], [0.12, 0.20, 0.06, 0.12], atol=1e-12)
    np.testing.assert_array_equal(w[1], w[0])
    assert w[2, 3] == w[2, 10] == w[3, 0] == 0
    assert w[2, 4] > 0 and w[2, 9] < 0
    assert not w[~valid].any()
    saturated = construct_hysteresis_weights(scores, rv, valid, side_notional=0.8, max_weight=0.2)
    np.testing.assert_allclose(abs(saturated).sum(axis=1), [1.6, 1.6, 1.6, 1.6, 0], atol=1e-12)
    assert np.all(abs(saturated[saturated != 0]) == 0.2)


def test_causal_ema_ties_and_no_silent_zero_rv_floor():
    scores = np.array([np.arange(12), -np.arange(12), -np.arange(12)], dtype=float)
    rv = np.ones_like(scores)
    valid = rv.astype(bool)
    w = construct_hysteresis_weights(scores, rv, valid)
    np.testing.assert_array_equal(w[1], w[0])
    tied = construct_hysteresis_weights(np.zeros_like(scores), rv, valid)
    np.testing.assert_array_equal(tied[0], [0.125] * 4 + [0] * 4 + [-0.125] * 4)
    with pytest.raises(ValueError, match="infeasible"):
        construct_hysteresis_weights(scores, rv, valid, max_weight=0.1)
    rv[1, 0] = 0
    with pytest.raises(ValueError, match="positive finite RV"):
        construct_hysteresis_weights(scores, rv, valid)


def test_one_sided_spot_perp_carry_reserves_two_legs_and_charges_both():
    path = simulate_spot_perp_carry(
        [[0.005, -0.01]], [[100, 80]], [[103, 100]], [[100, 80]], [[102, 70]],
        [[0.30, -0.25]], cost_bps=7,
    )
    q = 1 / (100 + 100)
    np.testing.assert_allclose(path["spot_quantity"], [[q, 0]], atol=1e-12)
    assert (path["spot_quantity"] >= 0).all()
    notional = q * (100 + 100 + 103 + 102)
    assert path["turnover"][0] == pytest.approx(notional)
    assert path["funding_return"][0] == pytest.approx(q * 0.30)
    assert path["cost_return"][0] == pytest.approx(-0.0007 * notional)
    assert path["net_return"][0] == pytest.approx(q * (3 - 2 + 0.30) - 0.0007 * notional)


def test_carry_entry_and_exit_hurdles_are_distinct_and_both_legs_are_capped():
    scores = np.array([[0.002], [0.003], [0.002], [0.001]])
    spot = np.full_like(scores, 90.0)
    perp = np.full_like(scores, 100.0)
    path = simulate_spot_perp_carry(scores, spot, spot, perp, perp, np.zeros_like(perp),
                                    cost_bps=7, ema_half_life=0.01)
    exposure = path["spot_quantity"][:, 0] / path["equity"][:-1]
    np.testing.assert_allclose(exposure * 100, [0, 0.5, 0.5, 0], atol=1e-12)
    np.testing.assert_allclose(exposure * 90, [0, 0.45, 0.45, 0], atol=1e-12)


def _synthetic_alpha(*, predictive):
    rng = np.random.default_rng(314159)
    days, coins = 226, 14
    dates = np.arange(days, dtype=np.int64) * 86400
    raw = rng.normal(size=(days, coins, 14))
    raw[:, :, 0] *= 0.0001
    phase = np.arange(coins) * (2 * np.pi / coins)
    raw[:, :, 2] = np.sin(phase + np.arange(days)[:, None] / 29)
    standardized = (raw - raw.mean(axis=1, keepdims=True)) / raw.std(axis=1, keepdims=True)
    market = rng.normal(scale=0.018, size=(days, 1))
    if predictive:
        returns = market + 0.004 * standardized[:, :, 2] + rng.normal(scale=0.001, size=(days, coins))
    else:
        returns = rng.normal(scale=0.015, size=(days, coins))
    funding_rates = rng.normal(scale=0.0001, size=(days, coins))
    prices = 100 * np.cumprod(np.vstack((np.ones(coins), 1 + returns + funding_rates)), axis=0)
    return {
        "dates": dates, "decision_at": dates + 300, "fill_at": dates + 600,
        "next_fill_at": dates + 87000, "valid": np.ones((days, coins), dtype=bool),
        "instruments": ("BTCUSDT", *(f"ASSET{i}" for i in range(1, coins))),
        "rv22": np.full((days, coins), 0.0004), "total_return_24h": returns,
        "perp_fill_open": prices[:-1], "perp_next_fill_open": prices[1:],
        "spot_fill_open": prices[:-1], "spot_next_fill_open": prices[1:],
        "funding_cash_per_unit": prices[:-1] * funding_rates,
        "all_features": standardized, "non_ohlc_features": raw[:, :, :11],
        "ohlc_signal_features": standardized[:, :, -3:],
        "naive_carry_score": -standardized[:, :, 0] - standardized[:, :, 1],
        "feature_names": ("funding_24h", *(f"feature_{i}" for i in range(1, 14))),
        "split_indices": {"fit": np.arange(56), "val": np.arange(57, 85),
                          "pre_audit": np.arange(85), "audit": np.arange(86, days)},
        "coverage_gate_passed": True, "exact_mark_accounting": True,
    }


@pytest.fixture(scope="module")
def predictive_report():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield run_e4_alpha(_synthetic_alpha(predictive=True), steps=3, batch_size=32)
    finally:
        torch.set_num_threads(threads)


def test_predictive_non_ohlc_signal_passes_all_audit_clauses(predictive_report):
    report = predictive_report
    gate = report["gate"]
    assert gate["decision"] == "PASS", (gate, report["metrics"][PRIMARY]["7"])
    assert not gate["promotion_authorized"] and not gate["selection_claim"]
    metrics = report["metrics"][PRIMARY]
    assert metrics["7"]["net_sharpe"] >= 1.0
    assert metrics["7"]["avg_daily_turnover"] <= 0.50
    assert abs(metrics["7"]["beta_btc"]) <= 0.10
    assert metrics["10"]["mean_daily_net_return"] > 0
    assert metrics["2"]["cagr"] > metrics["7"]["cagr"] > metrics["10"]["cagr"] > metrics["20"]["cagr"]
    for comp in COMPARATORS:
        assert gate["adjusted_pvalues"][comp] <= 0.05
        contrast = report["contrasts"][comp]
        assert contrast["dm"]["mean_diff"] == pytest.approx(-contrast["mean_excess"])
        assert contrast["bootstrap_interval"][0] > 0
    assert report["identity_shuffle_p"] == (1 + report["identity_shuffle_placebo"]["exceedances"]) / 1000
    assert report["identity_shuffle_p"] < 0.05
    assert report["metrics"]["btc_buy_hold"]["7"]["beta_btc"] == pytest.approx(1)
    assert report["metrics"]["btc_buy_hold"]["7"]["avg_daily_turnover"] == pytest.approx(2 / 140, abs=0.001)
    assert np.all(report["daily_returns"]["delayed_7d_diagnostic"][:7] == 0)
    assert np.isfinite(report["daily_returns"]["xsec_perp_mlp_non_ohlc"]).all()


def test_joint_holm_can_veto_each_individual_contrast(predictive_report):
    report = predictive_report
    joint = holm_bonferroni({**report["primary_raw_pvalues"], ("risk", "gold"): 0.2})
    assert evaluate_alpha_gate(report, adjusted_pvalues=joint)["decision"] == "PASS"
    for name in COMPARATORS:
        rejected = {key: val["adjusted_p"] for key, val in joint.items()}
        rejected[("alpha", name)] = 0.05001
        assert evaluate_alpha_gate(report, adjusted_pvalues=rejected)["decision"] == "NO-GO"
    assert evaluate_alpha_gate({**report, "identity_shuffle_p": 0.05})["decision"] == "NO-GO"


def test_noise_does_not_pass_and_audit_labels_do_not_drive_training(predictive_report):
    noise = _synthetic_alpha(predictive=False)
    report = run_e4_alpha(noise, steps=2, batch_size=16, shuffle_permutations=39, bootstrap_resamples=100)
    assert report["gate"]["decision"] == "NO-GO"
    positive = _synthetic_alpha(predictive=True)
    positive["total_return_24h"][positive["split_indices"]["audit"]] = noise["total_return_24h"][86:]
    changed = run_e4_alpha(positive, steps=3, batch_size=32, shuffle_permutations=19, bootstrap_resamples=100)
    assert changed["val_selection"] == predictive_report["val_selection"]
    for name in (PRIMARY, "ohlc_momentum_reversal", "xsec_perp_mlp_non_ohlc"):
        np.testing.assert_array_equal(changed["daily_returns"][name], predictive_report["daily_returns"][name])


def test_inconclusive_accounting_coverage_and_split_leakage_precede_inference():
    alpha = _synthetic_alpha(predictive=True)
    assert run_e4_alpha({**alpha, "exact_mark_accounting": False})["gate"]["decision"] == (
        "INCONCLUSIVE_MARK_ACCOUNTING"
    )
    assert run_e4_alpha({**alpha, "coverage_gate_passed": False})["gate"]["decision"] == "INCONCLUSIVE_DATA"
    assert run_e4_alpha(alpha, leakage_checks_passed=False)["gate"]["decision"] == "INCONCLUSIVE_CONTROL"
    alpha["split_indices"]["pre_audit"] = np.arange(86)
    assert run_e4_alpha(alpha)["gate"]["decision"] == "INCONCLUSIVE_CONTROL"
