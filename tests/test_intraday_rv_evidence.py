import json

import numpy as np
import pytest

from kronos_ops.intraday_rv_evidence import (
    aggregate_panel_by_date,
    evaluate_e3_evidence,
    qlike_encompassing_test,
    simultaneous_block_bootstrap,
)


DAY = 86400
PANELS = ("in_universe", "unseen_instruments", "unseen_class")
PRIMARY = "scale_free_residual"
SEEDS = tuple(f"{PRIMARY}_seed{s}" for s in (76, 651, 2025))
HAR = "pooled_sf_har_ols_smear"
CJQ = "pooled_sf_har_rsv_cj_q_ols_smear"
ADAPTED = "adapted_har"
TABULAR = "tabular_mlp_scale_free"
RANDOM = "scale_free_random_frozen"
AWARE = "scale_aware_residual"
SHUFFLED = "scale_free_shuffled_labels"


def _qlike(y, f):
    return y / f - np.log(y / f) - 1


def _unbalanced():
    rng = np.random.default_rng(701)
    instruments = np.repeat(["a", "b", "c", "d"], [31, 2, 8, 5])
    classes = np.where(instruments == "d", "fx", "index")
    days = np.r_[np.arange(31), [0, 24], np.arange(8) + 26, [5, 6, 11, 29, 31]]
    rows = rng.permutation(days.size)
    y = rng.uniform(0.3, 1.1, rows.size)
    f = y * np.select([instruments[rows] == s for s in "abc"], [1.05, 0.5, 2.0], default=4.0)
    return instruments[rows], classes[rows], days[rows] * DAY, y, rng.uniform(0.1, 0.5, rows.size), f


def _weighted_mean(instruments, values):
    return sum(values[instruments == name].mean() / 6 for name in "abc") + values[instruments == "d"].mean() / 2


def test_unbalanced_influence_series_preserves_equal_instrument_then_equal_class_means():
    instruments, classes, dates, y, a22, f = _unbalanced()
    panel = aggregate_panel_by_date(instruments, classes, dates, y, a22, {"f": f, "g": 1.2 * f})
    np.testing.assert_array_equal(panel["dates"], np.arange(34) * DAY)
    np.testing.assert_array_equal(panel["instruments"], list("abcd"))
    np.testing.assert_array_equal(panel["mask"].sum(axis=0), [31, 2, 8, 5])
    np.testing.assert_allclose(panel["weights"], [1 / 6, 1 / 6, 1 / 6, 1 / 2])
    for metric, values in {"qlike": _qlike(y, f), "mse": (y - f) ** 2, "normalized_mse": (y - f) ** 2 / a22**2}.items():
        expected = _weighted_mean(instruments, values)
        assert panel["means"]["f"][metric] == pytest.approx(expected)
        series = panel["series"]["f"][metric]
        assert series.mean() == pytest.approx(expected)
        assert series[33] == pytest.approx(34 / (6 * 8) * values[dates == 33 * DAY].item())
        assert (series - panel["series"]["g"][metric]).mean() == pytest.approx(expected - panel["means"]["g"][metric])
    assert panel["means"]["f"]["qlike"] != pytest.approx(_qlike(y, f).mean())


@pytest.mark.parametrize("position", [3, 4, 5])
@pytest.mark.parametrize("bad", [0.0, -0.1, np.nan, np.inf])
def test_invalid_target_anchor_and_forecasts_never_enter_losses(position, bad):
    rows = _unbalanced()
    rows[position][0] = bad
    with pytest.raises(ValueError, match="strictly positive"):
        aggregate_panel_by_date(*rows[:5], {"f": rows[5]})


def test_calendar_and_class_identity_cannot_change_within_a_panel():
    instruments, classes, dates, y, a22, f = _unbalanced()
    i, j = np.flatnonzero(instruments == "a")[:2]
    for error in ("duplicate", "asset class", "midnight"):
        test_dates, test_classes = dates.copy(), classes.copy()
        if error == "duplicate":
            test_dates[i] = test_dates[j]
        elif error == "asset class":
            test_classes[i] = "fx"
        else:
            test_dates[j] += 1
        with pytest.raises(ValueError, match=error):
            aggregate_panel_by_date(instruments, test_classes, test_dates, y, a22, {"f": f})


def test_joint_max_t_matches_explicit_circular_draws_on_union_with_resampled_denominators():
    rng = np.random.default_rng(933)
    panels, comparators, references = {}, {}, []
    n, length, resamples, seed = 37, 6, 250, 353
    starts = np.random.default_rng(seed).integers(n, size=(resamples, 7))
    sampled = ((starts[:, :, None] + np.arange(length)) % n).reshape(resamples, -1)[:, :n]
    for j, key in enumerate(PANELS):
        common = rng.uniform(0.02, 0.6, size=n)
        days = np.arange(n)
        keep = days % 7 != j
        present = np.array([keep, keep & (days % 4 != 2), keep & (days % 5 != 1)])
        i, d = np.nonzero(present)
        y = 1 + common[d]
        f = y * (1 + common[d] / 10)
        a = y * (1.1 + common[d] * (i + 1))
        b = y * (1.2 + (1 - common[d]) / (i + 1))
        panels[key] = aggregate_panel_by_date(np.array(list("abc"))[i], np.array(["x", "x", "y"])[i],
                                              d * DAY, y, y, {"f": f, "a": a, "b": b})
        comparators[key] = ("b", "a")
        for name, baseline in (("a", a), ("b", b)):
            delta = np.zeros_like(present, dtype=float)
            delta[i, d] = _qlike(y, f) - _qlike(y, baseline)
            weights = [0.25, 0.25, 0.5]
            point = weights @ (delta.sum(axis=1) / present.sum(axis=1))
            draws = weights @ (delta[:, sampled].sum(axis=2) / present[:, sampled].sum(axis=2))
            references.append((key, name, point, draws, draws.std(ddof=1)))
    result = simultaneous_block_bootstrap(panels, "f", comparators, block_length=length, sensitivity_blocks=(),
                                          seed=seed, resamples=resamples)
    assert result["n_dates"] == n and all(len(panel["dates"]) < n for panel in panels.values())
    max_t = np.max([np.abs(draws - point) / se for _, _, point, draws, se in references], axis=0)
    critical = np.quantile(max_t, 0.95)
    assert result["critical_values"][str(length)] == pytest.approx(critical)
    covered = np.ones(resamples, dtype=bool)
    for key, model, point, draws, se in references:
        test = result["contrasts"][key][model]
        assert test["difference_vs_baseline"] == pytest.approx(point)
        assert test["standard_error"] == pytest.approx(se)
        assert test["simultaneous_interval"] == pytest.approx([point - critical * se, point + critical * se])
        assert test["marginal_interval"] == pytest.approx(np.quantile(draws, [0.025, 0.975]))
        lo, hi = test["simultaneous_interval"]
        covered &= (draws >= lo) & (draws <= hi)
    assert covered.mean() == pytest.approx(0.95, abs=1 / resamples)


def test_missing_instrument_in_a_resample_is_rejected_instead_of_reweighting_the_panel():
    rows = _unbalanced()
    panel = aggregate_panel_by_date(*rows[:5], {"f": rows[5], "g": rows[3]})
    with pytest.raises(ValueError, match="no observations"):
        simultaneous_block_bootstrap({"p": panel}, "f", {"p": ["g"]}, block_length=3, sensitivity_blocks=(),
                                     resamples=100)


def test_qlike_derivative_detects_signal_but_not_noise_and_reports_fixed_blend():
    rng = np.random.default_rng(93)
    dates = np.arange(240) * DAY
    y = rng.uniform(0.5, 2, size=dates.size)
    baseline = y * rng.uniform(1.1, 1.7, size=y.size)
    keys = {"instruments": ["a"] * len(y), "asset_classes": ["fx"] * len(y), "origin_dates": dates}
    result = qlike_encompassing_test(y, baseline, y, **keys)
    assert result["mean_derivative"] == pytest.approx(-np.mean((1 - y / baseline) ** 2))
    assert result["dm"]["p_value_one_sided"] < 0.01
    expected = _qlike(y, (baseline + y) / 2).mean()
    assert result["blend_qlike"] == pytest.approx(expected)
    assert result["blend_delta_vs_baseline"] == pytest.approx(expected - _qlike(y, baseline).mean())
    noisy = baseline * (1 + rng.uniform(-0.08, 0.12, size=y.size))
    null = qlike_encompassing_test(y, baseline, noisy, **keys)
    assert null["mean_derivative"] >= 0 and null["dm"]["p_value_one_sided"] > 0.5


def test_encompassing_uses_the_same_unbalanced_estimand_as_panel_qlike():
    instruments, classes, dates, y, _, b = _unbalanced()
    result = qlike_encompassing_test(y, b, y, instruments=instruments, asset_classes=classes, origin_dates=dates)
    expected = _weighted_mean(instruments, -(1 - y / b) ** 2)
    assert result["dm"]["mean_diff"] == pytest.approx(expected)
    assert result["dm"]["n_dates"] == 34
    assert result["blend_qlike"] == pytest.approx(_weighted_mean(instruments, _qlike(y, 0.5 * (y + b))))


def _experiment():
    rng = np.random.default_rng(813)
    actual, forecasts = {}, {}
    regimes = {HAR: "zero_shot", CJQ: "zero_shot", ADAPTED: "adapted", PRIMARY: "neural", TABULAR: "neural",
               RANDOM: "neural", AWARE: "neural", SHUFFLED: "control", "oracle": "control",
               **dict.fromkeys(SEEDS, "neural_seed")}
    for j, key in enumerate(PANELS):
        d = np.arange(165)
        dates = d[d % 17 != j] * DAY
        y = rng.uniform(0.5, 1.5, size=dates.size)
        actual[key] = {"instrument": np.repeat("asset", y.size), "asset_class": np.repeat("class", y.size),
                       "origin_date": dates, "target_rv": y, "a22": rng.uniform(0.4, 1.1, size=y.size)}
        noise = rng.uniform(0.6, 1.4, size=y.size)
        errors = {HAR: 0.65, CJQ: 0.5, ADAPTED: 0.38, TABULAR: 0.32, RANDOM: 0.41, AWARE: 0.26,
                  SHUFFLED: 0.85, **dict(zip(SEEDS, (0.04, 0.08, 0.12)))}
        models = forecasts[key] = {name: y * (1 + error * noise) for name, error in errors.items()}
        models[PRIMARY] = np.mean([models[name] for name in SEEDS], axis=0)
        models["oracle"] = y.copy()
    return actual, forecasts, regimes


def _evaluate(actual, forecasts, regimes, **options):
    settings = dict(mandatory_frontier=(HAR, CJQ), coverage_gate_passed=True, all_baselines_converged=True,
                    equivariance_checks_passed=True, leakage_checks_passed=True, bootstrap_resamples=160, mcs_resamples=150)
    result = evaluate_e3_evidence(actual, forecasts, regimes, **{**settings, **options})
    assert result["selection_claim"] is result["promotion_authorized"] is False
    json.dumps(result, allow_nan=False)
    return result


def test_superior_candidate_passes_all_panels_against_adapted_champion_and_sequence_controls():
    result = _evaluate(*_experiment(), sensitivity_evaluations={"rv15": {"delta": 0.75}})
    assert result["decision"] == "PASS" and all(result["clauses"].values())
    assert result["scale_invariance_claim"] is True
    assert result["sensitivity_evaluations"]["rv15"]["delta"] == 0.75
    for key, report in result["panels"].items():
        assert report["best_realistic_benchmark"] == ADAPTED
        assert report["mcs"]["included"] == [PRIMARY]
        assert set(report["mcs"]["p_values"]) == {HAR, CJQ, ADAPTED, PRIMARY, TABULAR, RANDOM, AWARE}
        assert report["oracle_beats_realistic"] is True
        contrasts = result["families"]["primary"]["contrasts"][key]
        assert set(contrasts) == {HAR, CJQ, ADAPTED}
        for test in contrasts.values():
            assert test["dm"]["n_dates"] == report["n_dates"]
            assert test["holm"]["rejected"] and test["simultaneous_interval"][1] < 0
            assert set(test["sensitivity"]) == {"22", "66"}
            assert all(interval["simultaneous_interval"][1] < 0 for interval in test["sensitivity"].values())
    for family, count in (("primary", 9), ("encompassing", 6), ("sequence", 6)):
        tests = result["families"][family]["contrasts"]
        assert sorted(t["holm"]["rank"] for group in tests.values() for t in group.values()) == list(range(1, count + 1))


def test_unseen_class_alone_can_veto_an_otherwise_superior_candidate():
    actual, forecasts, regimes = _experiment()
    models = forecasts["unseen_class"]
    models[ADAPTED] = actual["unseen_class"]["target_rv"] * 1.01
    result = _evaluate(actual, forecasts, regimes)
    assert result["decision"] == "NO-GO"
    assert not result["clauses"]["clause_1_beat_best_frontier_2pct"]
    assert not result["clauses"]["clause_2_simultaneous_ci_dm_mcs"]
    for key, group in result["families"]["primary"]["contrasts"].items():
        assert group[ADAPTED]["holm"]["rejected"] is (key != "unseen_class")


@pytest.mark.parametrize(("model", "clause"), [(TABULAR, "clause_5_sequence_over_tabular_and_random"),
                                               (RANDOM, "clause_5_sequence_over_tabular_and_random"),
                                               (SHUFFLED, "clause_7_controls_and_integrity"),
                                               ("oracle", "clause_7_controls_and_integrity")])
def test_control_tie_vetoes_only_its_own_clause(model, clause):
    actual, forecasts, regimes = _experiment()
    for models in forecasts.values():
        models[model] = models[PRIMARY].copy()
    result = _evaluate(actual, forecasts, regimes)
    assert result["decision"] == "NO-GO"
    assert [k for k, passed in result["clauses"].items() if not passed] == [clause]
    if model == SHUFFLED:
        assert result["negative_controls"][SHUFFLED]["would_pass"]
        assert SHUFFLED not in result["panels"]["unseen_class"]["mcs"]["p_values"]


def test_no_scale_advantage_blocks_mechanism_claim_but_not_effectiveness():
    actual, forecasts, regimes = _experiment()
    for models in forecasts.values():
        del models["oracle"]
    forecasts["unseen_class"][AWARE] = forecasts["unseen_class"][PRIMARY].copy()
    result = _evaluate(actual, forecasts, regimes)
    assert result["decision"] == "PASS"
    assert not result["clauses"]["clause_6_scale_invariance_advantage"]
    assert result["scale_invariance_claim"] is False
    assert result["panels"]["unseen_class"]["oracle_beats_realistic"] is None


def test_one_bad_seed_cannot_hide_behind_a_good_ensemble():
    actual, forecasts, regimes = _experiment()
    models = forecasts["in_universe"]
    y = actual["in_universe"]["target_rv"]
    models[SEEDS[0]] = 1.04 * models[CJQ]
    models[SEEDS[1]] = models[SEEDS[2]] = (3 * models[PRIMARY] - models[SEEDS[0]]) / 2
    assert np.all(models[SEEDS[1]] > 0) and np.all(y > 0)
    result = _evaluate(actual, forecasts, regimes)
    assert result["decision"] == "NO-GO"
    assert [k for k, passed in result["clauses"].items() if not passed] == ["clause_3_seed_consistency"]
    assert result["panels"]["in_universe"]["seeds_over_cjq_limit"] == [SEEDS[0]]


@pytest.mark.parametrize(("flags", "decision"), [
    ({"coverage_gate_passed": False, "all_baselines_converged": False}, "INCONCLUSIVE_DATA"),
    ({"all_baselines_converged": False, "leakage_checks_passed": False}, "INCONCLUSIVE_BASELINE"),
    ({"equivariance_checks_passed": False}, "INCONCLUSIVE_CONTROL"),
    ({"leakage_checks_passed": False}, "INCONCLUSIVE_CONTROL"),
])
def test_integrity_short_circuits_before_unavailable_forecasts(flags, decision):
    result = _evaluate({}, {}, {}, **flags)
    assert result["decision"] == decision and not result["clauses"]


def test_bit_identical_forecasts_share_one_holm_rank_and_one_mcs_entry_but_near_ties_do_not():
    actual, forecasts, regimes = _experiment()
    regimes.update({"a_clone": "adapted", "almost": "zero_shot"})
    for models in forecasts.values():
        models["a_clone"] = models[HAR].copy()
        models["almost"] = models[HAR].copy()
        models["almost"][0] = np.nextafter(models[HAR][0], np.inf)
    result = _evaluate(actual, forecasts, regimes, mandatory_frontier=(HAR, "almost", CJQ, "a_clone"))
    family = result["families"]["primary"]
    for key in PANELS:
        mcs = result["panels"][key]["mcs"]
        assert mcs["deduplicated_aliases"] == family["deduplicated_aliases"][key] == {HAR: "a_clone"}
        assert HAR not in mcs["p_values"] and "almost" in mcs["p_values"]
        assert set(family["contrasts"][key]) == {"a_clone", "almost", CJQ, ADAPTED}
    assert max(c["holm"]["rank"] for g in family["contrasts"].values() for c in g.values()) == 12


def test_primary_must_be_the_arithmetic_mean_on_every_row():
    actual, forecasts, regimes = _experiment()
    forecasts["unseen_instruments"][PRIMARY][6] *= 1.0001
    with pytest.raises(ValueError, match="arithmetic mean"):
        _evaluate(actual, forecasts, regimes)
