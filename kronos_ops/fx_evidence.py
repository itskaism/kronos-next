"""Date-clustered evidence for the E2 FX variance experiment."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import math

import numpy as np

from .paired_evidence import make_block_bootstrap_plan, paired_bootstrap_compare


_HORIZONS = (1, 5, 22)
_PANELS = ("in_universe", "transfer")
_HAR = "pooled_har_factor_ols_smear"
_SLOTS = ("statistical_champion", _HAR, "attention_no_secondary", "attention_delayed_66")
_INTERVAL = 1 - 0.05 / 8


def _integers(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "iu" or (array.dtype.kind == "u" and (array > 2**63 - 1).any()):
        raise ValueError(f"{name} must contain integers in the int64 range")
    return array.astype(np.int64, copy=False)


def _keys(currencies, origins):
    origins = _integers(origins, "origins")
    if origins.ndim != 1 or not origins.size or isinstance(currencies, str) or len(currencies) != origins.size:
        raise ValueError("currencies and origins must be matching nonempty vectors")
    keys = {}
    for row, (currency, origin) in enumerate(zip(currencies, origins)):
        if not isinstance(currency, str) or not currency.strip():
            raise ValueError("currency must be a nonempty string")
        key = (currency, int(origin))
        if key in keys:
            raise ValueError("duplicate currency and origin key")
        keys[key] = row
    return keys


def _grid(keys, label_ends):
    dates = np.array(sorted({origin for _, origin in keys}), dtype=np.int64)
    currencies = sorted({currency for currency, _ in keys})
    if len(keys) != dates.size * len(currencies):
        raise ValueError("unbalanced currency cohort across dates")
    rows = np.fromiter((keys[c, int(t)] for t in dates for c in currencies), dtype=np.intp,
                       count=len(keys)).reshape(dates.size, len(currencies))
    ends = label_ends[rows[:, 0]]
    if (ends <= dates[:, None]).any() or not (label_ends[rows] == ends[:, None, :]).all():
        raise ValueError("each date requires identical, later label ends across currencies")
    return dates, ends, rows


def _variance(values, shape=None):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf" or (shape is not None and array.shape != shape):
        raise ValueError("variance must be numeric and match the expected shape")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all() or (array <= 0).any():
        raise ValueError("variance must be finite and strictly positive")
    return array


def _align(actual, predictions, horizons):
    horizons = _integers(horizons, "horizons")
    if (horizons.ndim != 1 or not horizons.size or (horizons <= 0).any()
            or (np.diff(horizons) <= 0).any()):
        raise ValueError("horizons must be strictly increasing positive integers")
    if not isinstance(predictions, Mapping) or not predictions:
        raise ValueError("expected a nonempty mapping of model predictions")
    required = {"currencies", "origins", "variance"}
    if not isinstance(actual, Mapping) or not required.union({"label_ends"}) <= actual.keys():
        raise ValueError("incomplete actual records")
    if "horizons" in actual and not np.array_equal(_integers(actual["horizons"], "horizons"), horizons):
        raise ValueError("actual horizons mismatch")
    keys = _keys(actual["currencies"], actual["origins"])
    shape = len(keys), horizons.size
    target = _variance(actual["variance"], shape)
    ends = _integers(actual["label_ends"], "label_ends")
    if ends.shape != shape or (np.diff(ends, axis=1) <= 0).any():
        raise ValueError("label ends must match the increasing horizons")
    grid = _grid(keys, ends)
    aligned = {}
    for model, record in predictions.items():
        if not isinstance(model, str) or not model or not isinstance(record, Mapping):
            raise ValueError("expected named model prediction records")
        if not required.union({"horizons"}) <= record.keys():
            raise ValueError(f"incomplete predictions for {model}")
        if not np.array_equal(_integers(record["horizons"], "horizons"), horizons):
            raise ValueError(f"prediction horizons mismatch for {model}")
        index = _keys(record["currencies"], record["origins"])
        if index.keys() != keys.keys():
            raise ValueError(f"currency and origin key mismatch for {model}")
        forecast = _variance(record["variance"], shape)
        if index != keys:
            order = np.fromiter((index[key] for key in keys), dtype=np.intp, count=len(keys))
            forecast = forecast[order]
        aligned[model] = forecast
    return target, aligned, grid


def align_panel_predictions(actual_records, candidate_predictions, *, horizons=(1, 5, 22)):
    """Return model -> float64 [row, horizon] in actual order, after an exact key join."""
    return _align(actual_records, candidate_predictions, horizons)[1]


def _qlike(actual, forecast):
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        try:
            ratio = actual / forecast
            return ratio - np.log(ratio) - 1.0
        except FloatingPointError as exc:
            raise ValueError("QLIKE ratio outside finite numeric range") from exc


def qlike_losses(actual, forecast):
    """Elementwise QLIKE for equal-shaped, positive variance arrays."""
    actual = _variance(actual)
    return _qlike(actual, _variance(forecast, actual.shape))


def _mse(actual, forecast):
    with np.errstate(over="raise"):
        try:
            return np.square(actual - forecast)
        except FloatingPointError as exc:
            raise ValueError("squared loss outside finite numeric range") from exc


def mse_losses(actual, forecast):
    """Elementwise squared variance errors, without a logarithmic transform."""
    actual = _variance(actual)
    return _mse(actual, _variance(forecast, actual.shape))


def _vector(values, size=None):
    array = np.asarray(values, dtype=np.float64)
    if (array.ndim != 1 or not array.size or not np.isfinite(array).all()
            or (size is not None and array.size != size)):
        raise ValueError("losses must be finite vectors of matching length")
    return array


def aggregate_losses_by_date(currencies, origins, label_ends_h, loss_vector):
    """Return sorted dates, ends, equal-currency mean losses and counts."""
    keys = _keys(currencies, origins)
    ends = _integers(label_ends_h, "label_ends_h")
    if ends.shape != (len(keys),):
        raise ValueError("expected one label end per row")
    dates, ends, rows = _grid(keys, ends[:, None])
    losses = _vector(loss_vector, len(keys))[rows].mean(axis=1)
    return dates, ends[:, 0], losses, np.full(dates.size, rows.shape[1], dtype=np.int64)


def _integer(value, minimum, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def diebold_mariano_nw(candidate_losses, comparator_losses, *, lag=65):
    """One-sided DM test for lower candidate loss, with Bartlett HAC covariance."""
    lag = _integer(lag, 0, "lag")
    candidate = _vector(candidate_losses)
    diff = candidate - _vector(comparator_losses, candidate.size)
    n = diff.size
    mean = float(diff.mean())
    centered = diff - mean
    gamma0 = float(centered @ centered) / n
    lrv = gamma0 + 2 * math.fsum(
        (1 - k / (lag + 1)) * float(centered[k:] @ centered[:-k]) / n
        for k in range(1, min(lag + 1, n))
    )
    fallback = lrv <= 0 and mean != 0
    if fallback:
        lrv = gamma0
    if lrv <= 0 or np.all(diff == diff[0]):
        return {"mean_diff": mean, "dm_stat": None, "nw_lrv": 0.0, "lag": lag, "n_dates": n,
                "p_value_one_sided": 1.0, "nw_fallback": fallback, "status": "degenerate_zero_variance"}
    stat = mean / math.sqrt(lrv / n)
    return {"mean_diff": mean, "dm_stat": stat, "nw_lrv": lrv, "lag": lag, "n_dates": n,
            "p_value_one_sided": 0.5 * math.erfc(-stat / math.sqrt(2.0)),
            "nw_fallback": fallback, "status": "ok"}


def holm_bonferroni(p_values, *, alpha=0.05):
    """Step down in ascending p-value order, preserving the caller's contrast IDs."""
    if not 0 < alpha < 1 or not p_values or any(not 0 <= p <= 1 for p in p_values.values()):
        raise ValueError("expected 0 < alpha < 1 and nonempty p-values in [0, 1]")
    adjusted = 0.0
    results = {}
    for rank, key in enumerate(sorted(p_values, key=p_values.get), 1):
        p = float(p_values[key])
        adjusted = max(adjusted, min(1.0, (len(p_values) - rank + 1) * p))
        results[key] = {"raw_p": p, "adjusted_p": adjusted, "rejected": adjusted <= alpha, "rank": rank}
    return results


def _circular_means(matrix, length, resamples, seed):
    """Sum whole circular blocks using prefix differences, including a short final block."""
    n, m = matrix.shape
    starts = np.random.default_rng(seed).integers(n, size=(resamples, math.ceil(n / length)))
    prefix = np.empty((n + length, m))
    prefix[0] = 0
    np.cumsum(matrix, axis=0, out=prefix[1:n + 1])
    prefix[n + 1:] = prefix[n] + prefix[1:length]
    draws = np.zeros((resamples, m))
    for k, start in enumerate(starts.T):
        draws += prefix[start + min(length, n - k * length)] - prefix[start]
    return draws / n


def model_confidence_set(loss_series_by_model, *, alpha=0.10, block_length=66, resamples=2000, seed=651):
    """Hansen–Lunde–Nason Tmax elimination with common circular block draws."""
    length = _integer(block_length, 1, "block_length")
    resamples = _integer(resamples, 2, "resamples")
    seed = _integer(seed, 0, "seed")
    if not 0 < alpha < 1 or not loss_series_by_model:
        raise ValueError("expected 0 < alpha < 1 and at least one model")
    names = sorted(loss_series_by_model)
    matrix = np.column_stack([_vector(loss_series_by_model[name]) for name in names])
    if length > len(matrix):
        raise ValueError("block_length exceeds the number of dates")
    matrix[:, 1:] -= matrix[:, :1]
    matrix[:, 0] = 0
    means = matrix.mean(axis=0)
    draws = _circular_means(matrix - means, length, resamples, seed)
    active = list(range(len(names)))
    eliminated = []
    p_values = dict.fromkeys(names, 1.0)
    previous = 0.0
    while len(active) > 1:
        # Averaging pairwise differences equals subtracting the cross-model mean
        # times m/(m-1). The common factor cancels in both studentized statistics.
        point = means[active] - means[active[0]]
        point -= point.mean()
        centered = draws[:, active] - draws[:, active[0], None]
        centered -= centered.mean(axis=1, keepdims=True)
        se = centered.std(axis=0, ddof=1)
        variable = se > 0
        observed = np.divide(point, se, where=variable, out=np.zeros_like(point))
        observed[~variable & (point > 0)] = np.inf
        observed[~variable & (point < 0)] = -np.inf
        null = np.divide(centered, se, where=variable, out=np.zeros_like(centered))
        worst = int(np.argmax(observed))
        p = float(np.mean(null.max(axis=1) >= observed[worst]))
        if p >= alpha:
            break
        name = names[active.pop(worst)]
        previous = max(previous, p)
        p_values[name] = previous
        eliminated.append(name)
    return {"alpha": alpha, "block_length": length, "resamples": resamples, "seed": seed,
            "included": [names[i] for i in active], "eliminated": eliminated, "p_values": p_values}


def _panel_losses(actual, predictions, primary, seeds):
    target, aligned, (dates, ends, rows) = _align(actual, predictions, _HORIZONS)
    ensemble = aligned[seeds[0]] + aligned[seeds[1]]
    ensemble += aligned[seeds[2]]
    ensemble /= 3
    if not np.allclose(aligned[primary], ensemble, rtol=1e-10, atol=1e-10):
        raise ValueError("primary candidate must equal the arithmetic mean of its three seed forecasts")
    means, series = {}, {}
    for name, forecast in aligned.items():
        qlike = _qlike(target, forecast)[rows].mean(axis=1)
        mse = _mse(target, forecast)[rows].mean(axis=1)
        means[name] = {str(h): {"qlike": float(q), "mse": float(m)}
                       for h, q, m in zip(_HORIZONS, qlike.mean(axis=0), mse.mean(axis=0))}
        series[name] = qlike[:, 1]
    report = {"n_dates": dates.size, "n_currencies": rows.shape[1], "means": means,
              "seeds_beating_har": [s for s in seeds if means[s]["5"]["qlike"] < means[_HAR]["5"]["qlike"]],
              "bootstrap_plans": {}, "tests": {}}
    return report, series, dates, ends[:, 1]


def _panel_tests(report, series, dates, ends, candidates, slots, blocks, resamples, mcs_resamples, seed):
    dates = [datetime.fromtimestamp(int(t), timezone.utc) for t in dates]
    ends = [datetime.fromtimestamp(int(t), timezone.utc) for t in ends]
    comparisons = {candidate: {} for candidate in candidates}
    for i, length in enumerate(blocks):
        plan = make_block_bootstrap_plan(dates, ends, resamples=resamples, seed=seed, block_length=length)
        report["bootstrap_plans"][str(length)] = {k: plan[k] for k in ("plan_hash", "resamples", "seed")}
        tested = candidates if i == 0 else candidates[:1]
        for comparator in dict.fromkeys(slots.values()):
            results = paired_bootstrap_compare(
                {name: series[name] for name in (comparator, *tested)}, plan,
                baseline=comparator, interval_level=_INTERVAL,
            )["reports"]
            for candidate in tested:
                result = results[candidate]
                if i:
                    comparisons[candidate][comparator]["sensitivity"][str(length)] = result["difference_interval"]
                    continue
                base = results[comparator]["mean_loss"]
                comparisons[candidate][comparator] = {
                    "comparator": comparator, "difference_vs_baseline": result["difference_vs_baseline"],
                    "difference_interval": result["difference_interval"],
                    "dm": diebold_mariano_nw(series[candidate], series[comparator], lag=length - 1),
                    "relative_improvement": -result["difference_vs_baseline"] / base if base else None,
                    "sensitivity": {},
                }
    for candidate, comparisons_by_model in comparisons.items():
        mcs = model_confidence_set({name: series[name] for name in (candidate, *comparisons_by_model)},
                                   block_length=blocks[0], resamples=mcs_resamples, seed=seed)
        # A HAR champion has one loss series but two distinct Holm ranks.
        contrasts = {slot: comparisons_by_model[model].copy() for slot, model in slots.items()}
        report["tests"][candidate] = {"mcs": mcs, "contrasts": contrasts}


def _primary_criteria(panels, candidate):
    trials = {panel: data["tests"][candidate] for panel, data in panels.items()}
    contrasts = {(panel, slot): contrast for panel, trial in trials.items()
                 for slot, contrast in trial["contrasts"].items()}
    holm = holm_bonferroni({key: contrast["dm"]["p_value_one_sided"] for key, contrast in contrasts.items()})
    for key, contrast in contrasts.items():
        contrast["holm"] = holm[key]
    improvement = all(c["relative_improvement"] is not None and c["relative_improvement"] >= 0.02
                      for (_, slot), c in contrasts.items() if slot in _SLOTS[:2])
    inference = (all(c["difference_interval"][1] < 0 and c["holm"]["rejected"] for c in contrasts.values())
                 and all(candidate in trial["mcs"]["included"] for trial in trials.values()))
    return {"clause_1_improvement_2pct": improvement, "clause_2_simultaneous_ci_dm_mcs": inference}


def evaluate_e2_evidence(
    panels_actual, panels_predictions, *, primary_candidate="attention", primary_seed_models=None,
    statistical_champion, comparators=None,
    negative_controls=("attention_shuffled_labels", "attention_permuted_context"),
    block_length=66, sensitivity_blocks=(44, 110), bootstrap_resamples=5000, mcs_resamples=2000,
    seed=651, leakage_checks_passed=True, mcs_models=None,
):
    """Evaluate the frozen gate. Optional extra MCS diagnostics do not affect its decision.

    The two panels are named ``in_universe`` and ``transfer``. The forecast for
    the primary candidate must equal the arithmetic mean of three seed forecasts.
    If seed names are omitted, use names starting with ``<primary>_seed``.
    """
    if set(panels_actual) != set(_PANELS) or set(panels_predictions) != set(_PANELS):
        raise ValueError("expected exactly the in_universe and transfer panels")
    if primary_seed_models is None:
        primary_seed_models = sorted(name for name in panels_predictions["in_universe"]
                                     if name.startswith(f"{primary_candidate}_seed"))
    seeds = tuple(primary_seed_models)
    controls = tuple(negative_controls)
    candidates = (primary_candidate, *controls)
    models = (statistical_champion, *_SLOTS[1:]) if comparators is None else tuple(comparators)
    if len(models) != 4 or models[:2] != (statistical_champion, _HAR) or len(set(models[1:])) != 3:
        raise ValueError("expected four comparators starting with the statistical champion and HAR")
    if statistical_champion in models[2:]:
        raise ValueError("the statistical champion cannot be an attention control")
    slots = dict(zip(_SLOTS, models))
    if len(seeds) != 3 or len(controls) != 2 or len(set((*candidates, *seeds))) != 6 or (
            set(models) & set((*candidates, *seeds))):
        raise ValueError("expected a distinct candidate, three seeds, two controls and separate comparators")
    diagnostics = () if mcs_models is None else tuple(mcs_models)
    required = set((*seeds, *candidates, *models, *diagnostics))
    blocks = (block_length, *sensitivity_blocks)
    if len(blocks) < 2 or len(set(blocks)) != len(blocks):
        raise ValueError("expected distinct primary and sensitivity block lengths")
    if not isinstance(leakage_checks_passed, bool):
        raise ValueError("leakage_checks_passed must be a boolean")
    panels = {}
    for panel in _PANELS:
        predictions = panels_predictions[panel]
        if not required <= predictions.keys():
            raise ValueError(f"missing models on {panel}: {sorted(required - predictions.keys())}")
        report, series, dates, ends = _panel_losses(panels_actual[panel], predictions, primary_candidate, seeds)
        _panel_tests(report, series, dates, ends, candidates, slots, blocks,
                     bootstrap_resamples, mcs_resamples, seed)
        if diagnostics:
            report["diagnostic_mcs"] = model_confidence_set(
                {name: series[name] for name in diagnostics}, block_length=block_length,
                resamples=mcs_resamples, seed=seed,
            )
        panels[panel] = report
    clauses = _primary_criteria(panels, primary_candidate)
    control_results = {name: _primary_criteria(panels, name) for name in controls}
    for result in control_results.values():
        result["would_pass"] = all(result.values())
    clauses["clause_3_seed_consistency"] = all(len(p["seeds_beating_har"]) >= 2 for p in panels.values())
    stable = all(p["means"][primary_candidate][h]["qlike"] <= 1.05 * p["means"][statistical_champion][h]["qlike"]
                 for p in panels.values() for h in ("1", "22"))
    robust = all(interval[1] < 0 for p in panels.values()
                 for c in p["tests"][primary_candidate]["contrasts"].values()
                 for interval in c["sensitivity"].values())
    clauses["clause_4_horizon_and_block_stability"] = stable and robust
    clauses["clause_5_controls_and_leakage"] = leakage_checks_passed and not any(
        result["would_pass"] for result in control_results.values())
    return {"decision": "PASS" if all(clauses.values()) else "NO-GO", "clauses": clauses,
            "primary_candidate": primary_candidate, "primary_seed_models": list(seeds),
            "statistical_champion": statistical_champion, "comparators": slots,
            "interval_level": _INTERVAL, "block_length": block_length,
            "leakage_checks_passed": leakage_checks_passed, "negative_controls": control_results,
            "panels": panels, "selection_claim": False, "promotion_authorized": False}
