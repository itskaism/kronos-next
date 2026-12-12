"""Equal-class, date-clustered inference for unbalanced intraday RV panels."""
from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np

from .fx_evidence import (
    _integer,
    _integers,
    _variance,
    diebold_mariano_nw,
    holm_bonferroni,
    model_confidence_set,
    mse_losses,
    qlike_losses,
)


_PANELS = ("in_universe", "unseen_instruments", "unseen_class")
_BENCHMARKS = ("zero_shot", "adapted")
_REALISTIC = (*_BENCHMARKS, "neural")
_CJQ = "pooled_sf_har_rsv_cj_q_ols_smear"


def _grid(instruments, asset_classes, origin_dates):
    origins = _integers(origin_dates, "origin_dates")
    if origins.ndim != 1 or not origins.size or (origins % 86400).any():
        raise ValueError("origin_dates must be nonempty UTC midnight epoch seconds")
    for labels in (instruments, asset_classes):
        if np.shape(labels) != origins.shape or any(not isinstance(s, str) or not s.strip() for s in labels):
            raise ValueError("instruments and asset classes must be matching vectors of nonempty strings")
    dates, d = np.unique(origins, return_inverse=True)
    names, first, i, counts = np.unique(instruments, return_index=True, return_inverse=True, return_counts=True)
    classes = np.asarray(asset_classes)[first]
    if not np.array_equal(classes[i], asset_classes):
        raise ValueError("each instrument must belong to one asset class")
    _, group, sizes = np.unique(classes, return_inverse=True, return_counts=True)
    weights = 1.0 / (len(sizes) * sizes[group])
    mask = np.zeros((dates.size, names.size), dtype=bool)
    mask[d, i] = True
    if mask.sum() != origins.size:
        raise ValueError("duplicate instrument and origin date key")
    return {"dates": dates, "instruments": names, "asset_classes": classes, "counts": counts,
            "weights": weights, "mask": mask, "index": (d, i),
            "influence_weights": (weights * dates.size / counts)[i]}


def _summarize(grid, values):
    d, i = grid["index"]
    means = np.bincount(i, weights=values) / grid["counts"]
    mean = float(grid["weights"] @ means)
    series = np.bincount(d, weights=grid["influence_weights"] * values)
    if not np.isfinite(series).all() or not math.isclose(float(series.mean()), mean, rel_tol=1e-12,
                                                        abs_tol=1e-12 * float(np.max(np.abs(values)))):
        raise ValueError("date influence scores do not preserve the finite equal-class mean")
    return mean, series


def aggregate_panel_by_date(instruments, asset_classes, origin_dates, actual_rv, a22, predictions):
    """Return the union grid, per-model means and date influence series, and paired QLIKE rows.

    ``mask`` has sorted dates on rows and sorted instruments on columns. The
    original observation order is retained in ``index`` and ``qlike_losses``.
    """
    grid = _grid(instruments, asset_classes, origin_dates)
    shape = grid["index"][0].shape
    y = _variance(actual_rv, shape)
    scale = _variance(a22, shape)
    if not isinstance(predictions, Mapping) or not predictions:
        raise ValueError("expected a nonempty mapping of model forecasts")
    forecasts, losses, means, series = {}, {}, {}, {}
    for name, values in predictions.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("expected nonempty model names")
        f = forecasts[name] = _variance(values, shape)
        losses[name] = qlike_losses(y, f)
        means[name], series[name] = {}, {}
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            normalized = np.square((y - f) / scale)
        for metric, scores in (("qlike", losses[name]), ("mse", mse_losses(y, f)), ("normalized_mse", normalized)):
            means[name][metric], series[name][metric] = _summarize(grid, scores)
    return {**grid, "means": means, "series": series, "actual_rv": y, "forecasts": forecasts,
            "qlike_losses": losses}


def _deduplicate(names, forecasts):
    unique, aliases = [], {}
    for name in sorted(set(names)):
        for canonical in unique:
            if np.array_equal(forecasts[name], forecasts[canonical]):
                aliases[name] = canonical
                break
        else:
            unique.append(name)
    return unique, aliases


def _plans(panels, block_length, sensitivity_blocks, resamples, seed):
    dates = np.unique(np.concatenate([panel["dates"] for panel in panels.values()]))
    resamples = _integer(resamples, 2, "resamples")
    seed = _integer(seed, 0, "seed")
    plans = {}
    for length in (block_length, *sensitivity_blocks):
        length = _integer(length, 1, "block_length")
        if length in plans or length > dates.size:
            raise ValueError("block lengths must be distinct and fit the union of dates")
        plans[length] = np.random.default_rng(seed).integers(dates.size, size=(resamples, math.ceil(dates.size / length)))
    return dates, plans


def _ratio_draws(panel, candidate, comparators, dates, length, starts):
    """Sum circular blocks of counts and paired loss differences before dividing per instrument."""
    n = dates.size
    d, i = panel["index"]
    rows = np.searchsorted(dates, panel["dates"])[d] + 1
    prefix = np.zeros((n + length, panel["instruments"].size, 1 + len(comparators)))
    prefix[rows, i, 0] = 1
    losses = panel["qlike_losses"]
    for k, name in enumerate(comparators, 1):
        prefix[rows, i, k] = losses[candidate] - losses[name]
    np.cumsum(prefix[1:n + 1], axis=0, out=prefix[1:n + 1])
    prefix[n + 1:] = prefix[n] + prefix[1:length]
    blocks = prefix[length:] - prefix[:n]
    sums = np.zeros((len(starts), *prefix.shape[1:]))
    for b, start in enumerate(starts.T):
        remaining = n - b * length
        if remaining < length:
            blocks = prefix[remaining:n + remaining] - prefix[:n]
        sums += blocks[start]
    counts = sums[:, :, :1]
    if (counts == 0).any():
        raise ValueError("bootstrap draw contains no observations for an instrument")
    sums[:, :, 1:] /= counts
    return np.einsum("bik,i->bk", sums[:, :, 1:], panel["weights"])


def _intervals(draws, point, alpha):
    se = draws.std(axis=0, ddof=1)
    variable = se > 0
    if variable.any():
        studentized = np.abs(draws[:, variable] - point[variable]) / se[variable]
        critical = float(np.quantile(studentized.max(axis=1), 1 - alpha))
    else:
        critical = 0.0
    marginal = np.quantile(draws, [alpha / 2, 1 - alpha / 2], axis=0).T
    intervals = [{"standard_error": float(s), "simultaneous_interval": [float(mu - critical * s), float(mu + critical * s)],
                  "marginal_interval": interval.tolist()} for mu, s, interval in zip(point, se, marginal)]
    return critical, intervals


def _bootstrap_family(panels, candidate, comparators, dates, plans, seed, alpha):
    if not 0 < alpha < 1 or not comparators:
        raise ValueError("expected a nonempty contrast family and 0 < alpha < 1")
    contrasts, aliases = {}, {}
    for key, names in comparators.items():
        panel = panels[key]
        unique, aliases[key] = _deduplicate(names, panel["forecasts"])
        if not unique:
            raise ValueError("each tested panel needs at least one comparator")
        means = panel["means"]
        contrasts[key] = {name: {"difference_vs_baseline": means[candidate]["qlike"] - means[name]["qlike"],
                                 "sensitivity": {}} for name in unique}
    records = [record for group in contrasts.values() for record in group.values()]
    point = np.array([record["difference_vs_baseline"] for record in records])
    primary = next(iter(plans))
    critical_values = {}
    for length, starts in plans.items():
        draws = np.empty((len(starts), len(records)))
        offset = 0
        for key, group in contrasts.items():
            draws[:, offset:offset + len(group)] = _ratio_draws(panels[key], candidate, group, dates, length, starts)
            offset += len(group)
        critical_values[str(length)], intervals = _intervals(draws, point, alpha)
        for record, interval in zip(records, intervals):
            if length == primary:
                record.update(interval)
            else:
                record["sensitivity"][str(length)] = interval
    return {"candidate": candidate, "n_dates": dates.size, "block_length": primary, "resamples": len(plans[primary]),
            "seed": int(seed), "alpha": alpha, "critical_values": critical_values, "contrasts": contrasts,
            "deduplicated_aliases": aliases}


def simultaneous_block_bootstrap(panels, candidate, comparators, *, block_length=44, sensitivity_blocks=(22, 66),
                                 resamples=10000, seed=651, alpha=0.05):
    """Test one candidate against a mapping of panel names to comparator names.

    ``panels`` maps panel names to outputs of ``aggregate_panel_by_date``. All
    contrasts share block starts on the sorted union of the panels' UTC dates.
    """
    dates, plans = _plans(panels, block_length, sensitivity_blocks, resamples, seed)
    return _bootstrap_family(panels, candidate, comparators, dates, plans, seed, alpha)


def _encompassing(grid, actual_rv, baseline, candidate, lag):
    shape = grid["index"][0].shape
    y, b, f = (_variance(values, shape) for values in (actual_rv, baseline, candidate))
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        derivative = (1 - y / b) * ((f - b) / b)
    mean, scores = _summarize(grid, derivative)
    dm = diebold_mariano_nw(scores, np.zeros_like(scores), lag=lag)
    blend, _ = _summarize(grid, qlike_losses(y, 0.5 * b + 0.5 * f))
    base, _ = _summarize(grid, qlike_losses(y, b))
    return {"mean_derivative": mean, "dm": dm, "baseline_qlike": base, "blend_qlike": blend,
            "blend_delta_vs_baseline": blend - base}


def qlike_encompassing_test(actual_rv, baseline, candidate, *, instruments, asset_classes, origin_dates, lag=43):
    """Test for a negative directional derivative at the baseline, with a fixed half-blend diagnostic."""
    return _encompassing(_grid(instruments, asset_classes, origin_dates), actual_rv, baseline, candidate, lag)


def _holm(contrasts):
    tests = {(panel, name): test for panel, group in contrasts.items() for name, test in group.items()}
    adjusted = holm_bonferroni({key: test["dm"]["p_value_one_sided"] for key, test in tests.items()})
    for key, test in tests.items():
        test["holm"] = adjusted[key]


def _loss_family(panels, candidate, comparators, dates, plans, seed, lag, *, adjust=True):
    family = _bootstrap_family(panels, candidate, comparators, dates, plans, seed, 0.05)
    contrasts = family["contrasts"]
    for key, group in contrasts.items():
        series = panels[key]["series"]
        for name, result in group.items():
            result["dm"] = diebold_mariano_nw(series[candidate]["qlike"], series[name]["qlike"], lag=lag)
    if adjust:
        _holm(contrasts)
    family["passed"] = all(
        test["simultaneous_interval"][1] < 0
        and all(s["simultaneous_interval"][1] < 0 for s in test["sensitivity"].values())
        and (test["holm"]["rejected"] if adjust else test["dm"]["p_value_one_sided"] < 0.05)
        for group in contrasts.values() for test in group.values()
    )
    return family


def _encompassing_family(panels, candidate, baselines, lag):
    contrasts, aliases = {}, {}
    for key, panel in panels.items():
        forecasts = panel["forecasts"]
        names, aliases[key] = _deduplicate(baselines, forecasts)
        contrasts[key] = {name: _encompassing(panel, panel["actual_rv"], forecasts[name], forecasts[candidate], lag)
                          for name in names}
    _holm(contrasts)
    passed = all(test["mean_derivative"] < 0 and test["holm"]["rejected"]
                 for group in contrasts.values() for test in group.values())
    return {"contrasts": contrasts, "deduplicated_aliases": aliases, "passed": passed}


def _mcs(panel, names, candidate, block_length, resamples, seed):
    unique, aliases = _deduplicate(names, panel["forecasts"])
    mcs = model_confidence_set({name: panel["series"][name]["qlike"] for name in unique},
                               alpha=0.10, block_length=block_length, resamples=resamples, seed=seed)
    mcs["deduplicated_aliases"] = aliases
    mcs["candidate_survives"] = aliases.get(candidate, candidate) in mcs["included"]
    return mcs


def _panel_report(panel, benchmarks, realistic, primary, seeds, shuffled, oracle, block_length, resamples, seed):
    forecasts = panel["forecasts"]
    ensemble = forecasts[seeds[0]] + forecasts[seeds[1]]
    ensemble += forecasts[seeds[2]]
    ensemble /= 3
    if not np.allclose(forecasts[primary], ensemble, rtol=1e-10, atol=1e-10):
        raise ValueError("primary candidate must equal the arithmetic mean of its three seed forecasts")
    scores = {name: metrics["qlike"] for name, metrics in panel["means"].items()}
    best = min(sorted(benchmarks), key=scores.get)
    mcs = _mcs(panel, realistic, primary, block_length, resamples, seed)
    counterfactual = _mcs(panel, (realistic - {primary}) | {shuffled}, shuffled, block_length, resamples, seed)
    return {"n_dates": panel["dates"].size, "n_instruments": panel["instruments"].size,
            "observations": dict(zip(panel["instruments"].tolist(), panel["counts"].tolist())),
            "means": panel["means"], "best_realistic_benchmark": best, "mcs": mcs,
            "shuffled_counterfactual_mcs": counterfactual,
            "seeds_beating_best": [s for s in seeds if scores[s] < scores[best]],
            "seeds_over_cjq_limit": [s for s in seeds if scores[s] > 1.02 * scores[_CJQ]],
            "oracle_beats_realistic": None if oracle is None else scores[oracle] < min(scores[m] for m in realistic)}


def _frontier_criteria(reports, candidate, family, mcs_key):
    improvement = all(p["means"][candidate]["qlike"] <= 0.98 * p["means"][p["best_realistic_benchmark"]]["qlike"]
                      for p in reports.values())
    inference = family["passed"] and all(p[mcs_key]["candidate_survives"] for p in reports.values())
    return {"clause_1_beat_best_frontier_2pct": improvement, "clause_2_simultaneous_ci_dm_mcs": inference}


def evaluate_e3_evidence(
    panels_actual, panels_predictions, model_regimes, *, mandatory_frontier,
    coverage_gate_passed, all_baselines_converged, equivariance_checks_passed, leakage_checks_passed,
    primary_candidate="scale_free_residual",
    primary_seed_models=("scale_free_residual_seed76", "scale_free_residual_seed651", "scale_free_residual_seed2025"),
    encompassing_baselines=("pooled_sf_har_ols_smear", _CJQ),
    sequence_controls=("tabular_mlp_scale_free", "scale_free_random_frozen"),
    scale_aware_arm="scale_aware_residual", shuffled_control="scale_free_shuffled_labels", oracle_model="oracle",
    sensitivity_evaluations=None, block_length=44, sensitivity_blocks=(22, 66), bootstrap_resamples=10000,
    mcs_resamples=5000, seed=651, lag=None,
):
    """Evaluate the frozen gate on three cohort slices with forecasts in cohort row order.

    Only zero-shot and adapted benchmarks set the frontier. Neural arms join
    the realistic MCS; individual seeds and controls do not. Clause 6 limits
    the mechanism claim independently of the effectiveness decision.
    """
    flags = {"coverage_gate_passed": coverage_gate_passed, "all_baselines_converged": all_baselines_converged,
             "equivariance_checks_passed": equivariance_checks_passed, "leakage_checks_passed": leakage_checks_passed}
    if not all(isinstance(flag, bool) for flag in flags.values()):
        raise ValueError("integrity flags must be booleans")
    result = {"selection_claim": False, "promotion_authorized": False, "scale_invariance_claim": False,
              "integrity": flags, "sensitivity_evaluations": sensitivity_evaluations, "clauses": {}, "panels": {}}
    if not coverage_gate_passed:
        return {**result, "decision": "INCONCLUSIVE_DATA"}
    if not all_baselines_converged:
        return {**result, "decision": "INCONCLUSIVE_BASELINE"}
    if not (equivariance_checks_passed and leakage_checks_passed):
        return {**result, "decision": "INCONCLUSIVE_CONTROL"}
    if set(panels_actual) != set(_PANELS) or set(panels_predictions) != set(_PANELS):
        raise ValueError(f"expected exactly the panels {_PANELS}")
    if not all(regime in (*_REALISTIC, "neural_seed", "control") for regime in model_regimes.values()):
        raise ValueError("unknown model regime")
    primary, shuffled = primary_candidate, shuffled_control
    seeds, frontier = tuple(primary_seed_models), tuple(mandatory_frontier)
    baselines, controls = tuple(encompassing_baselines), tuple(sequence_controls)
    if (len(seeds) != 3 or len(baselines) != 2 or len(set(baselines)) != 2 or len(controls) != 2
            or len({primary, *seeds, *controls, scale_aware_arm, shuffled}) != 8):
        raise ValueError("expected three distinct seeds, two encompassing baselines and separate candidate arms")
    benchmarks = {m for m, regime in model_regimes.items() if regime in _BENCHMARKS}
    realistic = {m for m, regime in model_regimes.items() if regime in _REALISTIC}
    if not frontier or not {*frontier, *baselines, _CJQ} <= benchmarks:
        raise ValueError("frontier and encompassing baselines must be named zero-shot or adapted benchmarks")
    if (model_regimes.get(primary) != "neural" or model_regimes.get(shuffled) != "control"
            or any(model_regimes.get(s) not in ("neural", "neural_seed") for s in seeds)
            or any(model_regimes.get(m) not in ("neural", "control") for m in (*controls, scale_aware_arm))):
        raise ValueError("inconsistent candidate, seed or control regime")
    oracle = oracle_model if any(oracle_model in models for models in panels_predictions.values()) else None
    if oracle is not None and (model_regimes.get(oracle) != "control" or oracle in {shuffled, *controls, scale_aware_arm}):
        raise ValueError("oracle must be a distinct control")
    required = realistic | {primary, *seeds, shuffled, *controls, scale_aware_arm}
    if oracle is not None:
        required.add(oracle)
    panels, reports = {}, result["panels"]
    for key in _PANELS:
        actual, forecasts = panels_actual[key], panels_predictions[key]
        if not required <= forecasts.keys() or forecasts.keys() - model_regimes.keys():
            raise ValueError(f"missing required forecasts or model regimes on {key}")
        panel = panels[key] = aggregate_panel_by_date(actual["instrument"], actual["asset_class"], actual["origin_date"],
                                                     actual["target_rv"], actual["a22"], forecasts)
        reports[key] = _panel_report(panel, benchmarks, realistic, primary, seeds, shuffled, oracle,
                                     block_length, mcs_resamples, seed)
    dates, plans = _plans(panels, block_length, sensitivity_blocks, bootstrap_resamples, seed)
    main_plan = {block_length: plans[block_length]}
    if lag is None:
        lag = block_length - 1
    tested = {key: (*frontier, report["best_realistic_benchmark"]) for key, report in reports.items()}
    families = {
        "primary": _loss_family(panels, primary, tested, dates, plans, seed, lag),
        "shuffled": _loss_family(panels, shuffled, tested, dates, plans, seed, lag),
        "encompassing": _encompassing_family(panels, primary, baselines, lag),
        "sequence": _loss_family(panels, primary, dict.fromkeys(_PANELS, controls), dates, main_plan, seed, lag),
        "scale_aware": _loss_family(panels, primary, {"unseen_class": (scale_aware_arm,)}, dates, main_plan,
                                    seed, lag, adjust=False),
    }
    clauses = _frontier_criteria(reports, primary, families["primary"], "mcs")
    placebo = _frontier_criteria(reports, shuffled, families["shuffled"], "shuffled_counterfactual_mcs")
    placebo["would_pass"] = all(placebo.values())
    clauses["clause_3_seed_consistency"] = all(len(p["seeds_beating_best"]) >= 2 and not p["seeds_over_cjq_limit"]
                                               for p in reports.values())
    clauses["clause_4_incremental_encompassing"] = families["encompassing"]["passed"]
    clauses["clause_5_sequence_over_tabular_and_random"] = families["sequence"]["passed"]
    clauses["clause_7_controls_and_integrity"] = not placebo["would_pass"] and all(
        p["oracle_beats_realistic"] is not False for p in reports.values())
    passed = all(clauses.values())
    mechanism = families["scale_aware"]["passed"]
    clauses["clause_6_scale_invariance_advantage"] = mechanism
    return {**result, "decision": "PASS" if passed else "NO-GO", "clauses": clauses, "families": families,
            "primary_candidate": primary, "primary_seed_models": list(seeds), "mandatory_frontier": list(frontier),
            "negative_controls": {shuffled: placebo}, "scale_invariance_claim": passed and mechanism}
