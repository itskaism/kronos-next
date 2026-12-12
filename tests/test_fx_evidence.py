import json
import math

import numpy as np
import pytest

from kronos_ops.fx_evidence import (
    aggregate_losses_by_date,
    align_panel_predictions,
    diebold_mariano_nw,
    evaluate_e2_evidence,
    holm_bonferroni,
    model_confidence_set,
    mse_losses,
    qlike_losses,
)
from kronos_ops.paired_evidence import make_block_bootstrap_plan, paired_bootstrap_compare


HORIZONS = (1, 5, 22)
HAR = "pooled_har_factor_ols_smear"
COMPARATORS = ("persistence", HAR, "attention_no_secondary", "attention_delayed_66")
CONTROLS = ("attention_shuffled_labels", "attention_permuted_context")
SEEDS = ("attention_seed1", "attention_seed2", "attention_seed3")
PANELS = {"in_universe": ("AUD", "CAD", "BRL"), "transfer": ("NZD", "SEK")}


def _records(currencies=("AUD", "CAD"), days=8):
    dates = 1672531200 + np.arange(days) * 86400
    origins = np.repeat(dates, len(currencies))
    variance = 1 + np.arange(origins.size * 3).reshape(-1, 3) / origins.size
    return {"currencies": np.tile(currencies, days), "origins": origins,
            "label_ends": origins[:, None] + np.array(HORIZONS) * 86400, "variance": variance}


def _prediction(actual, ratio=1.0):
    return {"currencies": actual["currencies"].copy(), "origins": actual["origins"].copy(),
            "horizons": HORIZONS, "variance": actual["variance"] * ratio}


def _take(record, rows):
    return {key: value if key == "horizons" else value[rows] for key, value in record.items()}


def test_exact_join_preserves_actual_order_and_horizon_columns():
    actual = _records()
    reverse = _take(_prediction(actual, 1.2), slice(None, None, -1))
    joined = align_panel_predictions(actual, {"reversed": reverse, "oracle": _prediction(actual)})
    np.testing.assert_array_equal(joined["reversed"], actual["variance"] * 1.2)
    np.testing.assert_array_equal(joined["oracle"], actual["variance"])
    np.testing.assert_allclose(qlike_losses([1, 2], [2, 1]), [math.log(2) - 0.5, 1 - math.log(2)])
    np.testing.assert_array_equal(mse_losses([1, 2], [3, 1]), [4, 1])


@pytest.mark.parametrize("change", ["duplicate", "missing", "extra", "substitution", "horizons", "float_origin"])
def test_join_rejects_changed_forecast_cohorts(change):
    actual = _records()
    record = _prediction(actual)
    if change == "duplicate":
        record["currencies"][0] = "CAD"
    elif change == "missing":
        record = _take(record, slice(1, None))
    elif change == "extra":
        record = _prediction(_records(days=9))
    elif change == "substitution":
        record["currencies"][::2] = "JPY"
    elif change == "horizons":
        record["horizons"] = (1, 22, 5)
    else:
        record["origins"] = record["origins"].astype(float) + 0.5
    with pytest.raises(ValueError, match="duplicate|key mismatch|horizons mismatch|integers"):
        align_panel_predictions(actual, {"oracle": _prediction(actual), "changed": record})


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf])
def test_invalid_variance_is_rejected_before_scoring(bad):
    actual = _records()
    forecast = _prediction(actual)
    forecast["variance"][0, 2] = bad
    with pytest.raises(ValueError, match="strictly positive"):
        align_panel_predictions(actual, {"broken": forecast})
    with pytest.raises(ValueError, match="strictly positive"):
        qlike_losses([bad], [1])
    actual["variance"][0, 0] = bad
    with pytest.raises(ValueError, match="strictly positive"):
        align_panel_predictions(actual, {"oracle": _prediction(actual)})


@pytest.mark.parametrize("change", ["missing", "substitution", "duplicate", "label_end"])
def test_even_matching_forecasts_cannot_legitimize_an_invalid_panel(change):
    actual = _records()
    if change == "missing":
        actual = _take(actual, slice(1, None))
    elif change == "substitution":
        actual["currencies"][0] = "GBP"
    elif change == "duplicate":
        actual["currencies"][0] = "CAD"
    else:
        actual["label_ends"][0, 1] += 86400
    with pytest.raises(ValueError, match="unbalanced|duplicate|label ends"):
        align_panel_predictions(actual, {"oracle": _prediction(actual)})
    with pytest.raises(ValueError, match="unbalanced|duplicate|label ends"):
        aggregate_losses_by_date(actual["currencies"], actual["origins"], actual["label_ends"][:, 1],
                                 actual["variance"][:, 1])


def test_currency_duplication_does_not_create_independent_observations():
    actual = _records(days=160)
    rng = np.random.default_rng(127)
    losses = rng.uniform(size=(3, 320))
    losses[2] += 0.04
    order = rng.permutation(320)

    def inference(copies):
        currencies = np.concatenate([np.char.add(actual["currencies"][order], str(i)) for i in range(copies)])
        series = {}
        for name, values in zip(("a", "b", "c"), losses):
            dates, ends, series[name], counts = aggregate_losses_by_date(
                currencies, np.tile(actual["origins"][order], copies),
                np.tile(actual["label_ends"][order, 1], copies), np.tile(values[order], copies),
            )
            np.testing.assert_array_equal(counts, 2 * copies)
            np.testing.assert_allclose(series[name], values.reshape(-1, 2).mean(axis=1), atol=1e-15)
        np.testing.assert_array_equal(dates, actual["origins"][::2])
        np.testing.assert_array_equal(ends, actual["label_ends"][::2, 1])
        plan = make_block_bootstrap_plan(dates.astype("datetime64[s]"), ends.astype("datetime64[s]"),
                                         block_length=16, resamples=300, seed=651)
        compared = paired_bootstrap_compare(series, plan, baseline="b", interval_level=0.99375)
        width = np.ptp(compared["reports"]["a"]["difference_interval"])
        dm = diebold_mariano_nw(series["a"], series["b"], lag=15)
        mcs = model_confidence_set(series, block_length=16, resamples=300)
        assert dm["n_dates"] == 160 and width > 0
        assert any(0 < p < 1 for p in mcs["p_values"].values())
        return [*series["a"], width, dm["dm_stat"], *mcs["p_values"].values()]

    np.testing.assert_allclose(inference(1), inference(2), rtol=1e-14, atol=1e-15)


def test_dm_uses_bartlett_weights_full_sample_divisor_and_lower_tail():
    candidate, comparator = [0, 1, 0, 2], [1, 2, 3, 1]
    # d = (-1, -1, -3, 1), centered = (0, 0, -2, 2), gamma_0 = 2, gamma_1 = -1.
    result = diebold_mariano_nw(candidate, comparator, lag=2)
    assert result["mean_diff"] == -1 and result["nw_fallback"] is False
    assert result["nw_lrv"] == pytest.approx(2 / 3)
    assert result["dm_stat"] == pytest.approx(-math.sqrt(6))
    assert result["p_value_one_sided"] == pytest.approx(math.erfc(math.sqrt(3)) / 2)
    reverse = diebold_mariano_nw(comparator, candidate, lag=2)
    assert reverse["p_value_one_sided"] == pytest.approx(1 - result["p_value_one_sided"])


@pytest.mark.parametrize("offset", [0, 1])
def test_constant_differentials_do_not_claim_dm_significance(offset):
    result = diebold_mariano_nw(np.zeros(100), np.full(100, offset))
    assert result["status"] == "degenerate_zero_variance"
    assert result["dm_stat"] is None and result["p_value_one_sided"] == 1.0
    assert result["nw_fallback"] is bool(offset)
    json.dumps(result, allow_nan=False)


def test_holm_stops_after_first_nonrejection_and_monotonizes_adjusted_p():
    result = holm_bonferroni({"d": 0.03, "c": 0.023, "b": 0.02, "a": 0.001})
    assert result["a"] == {"raw_p": 0.001, "adjusted_p": 0.004, "rejected": True, "rank": 1}
    for name in "bcd":
        assert result[name]["adjusted_p"] == 0.06
        assert not result[name]["rejected"]


def test_mcs_handles_ties_and_deterministic_domination():
    x = np.arange(160.0)
    result = model_confidence_set({"b": x, "a": x, "bad": x + 1}, resamples=100)
    assert result["included"] == ["a", "b"] and result["eliminated"] == ["bad"]
    assert result["p_values"] == {"a": 1, "b": 1, "bad": 0}


def _experiment():
    actual, predictions = {}, {}
    for i, (panel, currencies) in enumerate(PANELS.items()):
        records = actual[panel] = _records(currencies, days=264)
        rng = np.random.default_rng(831 + i)
        strength = rng.uniform(0.6, 1.4, size=records["variance"].shape)
        models = dict(zip(COMPARATORS, (0.55, 0.65, 0.35, 0.3)))
        models.update(zip(SEEDS, (0.07, 0.10, 0.13)))
        models.update(zip(CONTROLS, (0.75, 0.85)))
        forecasts = predictions[panel] = {name: _prediction(records, 1 + error * strength)
                                         for name, error in models.items()}
        forecasts["attention"] = _prediction(records, 1 + 0.1 * strength)
    return actual, predictions


def _evaluate(actual, predictions, **options):
    options.setdefault("statistical_champion", "persistence")
    report = evaluate_e2_evidence(actual, predictions, bootstrap_resamples=200, mcs_resamples=200, **options)
    assert report["selection_claim"] is report["promotion_authorized"] is False
    json.dumps(report, allow_nan=False)
    return report


def _only_failure(report, clause):
    assert report["decision"] == "NO-GO"
    assert [name for name, yes in report["clauses"].items() if not yes] == [clause]


def test_superior_ensemble_passes_all_eight_contrasts_and_both_mcs_tests():
    actual, predictions = _experiment()
    report = _evaluate(actual, predictions, mcs_models=tuple(predictions["transfer"]))
    assert report["decision"] == "PASS" and all(report["clauses"].values())
    assert report["interval_level"] == 0.99375
    ranks = []
    for panel, data in report["panels"].items():
        trial = data["tests"]["attention"]
        assert trial["mcs"]["included"] == ["attention"]
        assert set(trial["mcs"]["eliminated"]) == set(COMPARATORS)
        assert SEEDS[0] in data["diagnostic_mcs"]["included"]
        assert set(data["means"]) == set(predictions[panel])
        for j, h in enumerate(HORIZONS):
            y = actual[panel]["variance"][:, j]
            f = predictions[panel]["attention"]["variance"][:, j]
            assert data["means"]["attention"][str(h)] == pytest.approx({
                "mse": np.mean((y - f) ** 2), "qlike": np.mean(y / f - np.log(y / f) - 1),
            })
        for contrast in trial["contrasts"].values():
            assert contrast["dm"]["lag"] == 65 and contrast["dm"]["n_dates"] == 264
            assert contrast["holm"]["rejected"] and contrast["difference_interval"][1] < 0
            assert set(contrast["sensitivity"]) == {"44", "110"}
            ranks.append(contrast["holm"]["rank"])
    assert sorted(ranks) == list(range(1, 9))


def test_exact_oracle_beats_every_seed_and_eliminates_every_comparator():
    actual, predictions = _experiment()
    for panel, forecasts in predictions.items():
        y = actual[panel]["variance"]
        forecasts[SEEDS[2]]["variance"] = 3 * y - forecasts[SEEDS[0]]["variance"] - forecasts[SEEDS[1]]["variance"]
        forecasts["attention"] = _prediction(actual[panel])
    report = _evaluate(actual, predictions)
    assert report["decision"] == "PASS" and len(report["clauses"]) == 5
    for panel in report["panels"].values():
        assert panel["means"]["attention"]["5"]["qlike"] == 0
        assert all(panel["means"][seed]["5"]["qlike"] > 0 for seed in SEEDS)
        assert panel["tests"]["attention"]["mcs"]["included"] == ["attention"]


def test_har_champion_keeps_both_contrast_slots_but_one_mcs_entry():
    report = _evaluate(*_experiment(), statistical_champion=HAR, primary_seed_models=SEEDS)
    assert report["decision"] == "PASS" and report["interval_level"] == 0.99375
    for panel in report["panels"].values():
        trial = panel["tests"]["attention"]
        contrasts = trial["contrasts"]
        assert len(contrasts) == 4 and len(trial["mcs"]["p_values"]) == 4
        assert contrasts["statistical_champion"]["comparator"] == HAR
        assert contrasts["statistical_champion"]["holm"]["rank"] != contrasts[HAR]["holm"]["rank"]


@pytest.mark.parametrize("control", CONTROLS)
def test_skill_in_either_negative_control_vetoes_an_otherwise_passing_run(control):
    actual, predictions = _experiment()
    for forecasts in predictions.values():
        forecasts[control] = forecasts["attention"]
    report = _evaluate(actual, predictions)
    assert report["negative_controls"][control]["would_pass"]
    _only_failure(report, "clause_5_controls_and_leakage")


def test_leakage_vetoes_an_otherwise_passing_run():
    _only_failure(_evaluate(*_experiment(), leakage_checks_passed=False), "clause_5_controls_and_leakage")


def test_sub_two_percent_improvement_on_one_panel_is_insufficient():
    actual, predictions = _experiment()
    panel = predictions["transfer"]
    y = actual["transfer"]["variance"]
    panel["persistence"]["variance"] = y + 1.005 * (panel["attention"]["variance"] - y)
    report = _evaluate(actual, predictions)
    contrast = report["panels"]["transfer"]["tests"]["attention"]["contrasts"]["statistical_champion"]
    assert 0 < contrast["relative_improvement"] < 0.02
    _only_failure(report, "clause_1_improvement_2pct")


def test_one_winning_seed_is_insufficient_even_when_the_ensemble_wins():
    actual, predictions = _experiment()
    panel = predictions["transfer"]
    y = actual["transfer"]["variance"]
    panel[SEEDS[0]]["variance"] = y * 1.9
    panel[SEEDS[1]]["variance"] = y * 0.1
    panel[SEEDS[2]]["variance"] = 3 * panel["attention"]["variance"] - 2 * y
    report = _evaluate(actual, predictions)
    assert report["panels"]["transfer"]["seeds_beating_har"] == [SEEDS[2]]
    _only_failure(report, "clause_3_seed_consistency")


@pytest.mark.parametrize("column", [0, 2])
def test_degradation_outside_the_primary_horizon_is_a_veto(column):
    actual, predictions = _experiment()
    for name in ("attention", *SEEDS):
        predictions["in_universe"][name]["variance"][:, column] *= 2
    _only_failure(_evaluate(actual, predictions), "clause_4_horizon_and_block_stability")


def test_sensitivity_flip_is_a_veto_even_if_the_66_day_interval_is_negative():
    actual, predictions = _experiment()
    panel = predictions["transfer"]
    y = actual["transfer"]["variance"][:, 1]
    for name in ("attention", *SEEDS):
        panel[name]["variance"][:, 1] = 1.1 * y
    # Each full 66-day block has the same negative mean. A shorter block can
    # overweight the first 22 days, when the comparator is exact.
    phase = np.repeat(np.arange(264) % 66, len(PANELS["transfer"]))
    panel["attention_no_secondary"]["variance"][:, 1] = np.where(phase < 22, 1.0, 1.134) * y
    report = _evaluate(actual, predictions)
    contrast = report["panels"]["transfer"]["tests"]["attention"]["contrasts"]["attention_no_secondary"]
    assert contrast["difference_interval"][1] < 0 <= contrast["sensitivity"]["44"][1]
    _only_failure(report, "clause_4_horizon_and_block_stability")


def test_identical_losses_cover_zero_and_cannot_pass_the_primary_gate():
    actual, predictions = _experiment()
    panel = predictions["transfer"]
    panel["attention_delayed_66"] = panel["attention"]
    report = _evaluate(actual, predictions)
    contrast = report["panels"]["transfer"]["tests"]["attention"]["contrasts"]["attention_delayed_66"]
    assert contrast["difference_interval"] == [0.0, 0.0]
    assert not contrast["holm"]["rejected"]
    assert not report["clauses"]["clause_2_simultaneous_ci_dm_mcs"]
    assert report["decision"] == "NO-GO"


def test_equal_skill_with_noisy_differences_covers_zero():
    actual, predictions = _experiment()
    panel = predictions["transfer"]
    compared = panel["attention_no_secondary"]
    compared["variance"] = panel["attention"]["variance"].copy()
    y = actual["transfer"]["variance"][:, 1]
    ratio = compared["variance"][:, 1] / y
    compared["variance"][:, 1] = y * np.roll(ratio, 2)
    report = _evaluate(actual, predictions)
    contrast = report["panels"]["transfer"]["tests"]["attention"]["contrasts"]["attention_no_secondary"]
    low, high = contrast["difference_interval"]
    assert low < 0 < high
    assert report["decision"] == "NO-GO" and not contrast["holm"]["rejected"]


def test_constant_loss_gap_alone_cannot_pass_dm():
    actual, predictions = _experiment()
    panel = predictions["in_universe"]
    y = actual["in_universe"]["variance"][:, 1]
    for name in ("attention", *SEEDS):
        panel[name]["variance"][:, 1] = y
    panel["attention_delayed_66"]["variance"][:, 1] = 2 * y
    _only_failure(_evaluate(actual, predictions), "clause_2_simultaneous_ci_dm_mcs")


def test_arbitrary_oracle_cannot_replace_the_ensemble():
    actual, predictions = _experiment()
    predictions["in_universe"]["attention"]["variance"][0, 2] *= 0.99
    with pytest.raises(ValueError, match="arithmetic mean"):
        _evaluate(actual, predictions)
