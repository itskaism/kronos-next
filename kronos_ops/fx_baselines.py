"""Pooled zero-shot forecasts and separate per-currency adaptation benchmarks."""
from __future__ import annotations

import numpy as np

from .fx_panel import HISTORY, HORIZONS

EVALUATION_SPLITS = ("val", "audit_in_universe", "audit_transfer")
QUANTILE_LEVELS = (0.1, 0.5, 0.9)
WLS_HALF_LIFE = 756.0


def _design(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("HAR requires finite [rows, features] inputs")
    return np.column_stack((np.ones(len(x)), x))


def _fit_har(train_x, train_y, weights, smearing=True):
    x = _design(train_x)
    actual = np.asarray(train_y, dtype=np.float64)
    if (actual.ndim not in (1, 2) or len(actual) != len(x) or not actual.size
            or not np.isfinite(actual).all() or (actual <= 0).any()):
        raise ValueError("HAR requires aligned positive finite training targets")
    y = np.log(actual)
    design, targets = x, y
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (len(x),) or not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("WLS requires one positive finite weight per training row")
        weights = weights / weights.max()
        root = np.sqrt(weights)
        design = x * root[:, None]
        targets = y * (root[:, None] if y.ndim == 2 else root)
    beta, _, rank, _ = np.linalg.lstsq(design, targets, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("HAR design is rank deficient")
    correction = np.average(np.exp(y - x @ beta), axis=0, weights=weights) if smearing else 1.0
    return beta, correction


def _predict_har(test_x, beta, correction):
    with np.errstate(over="ignore", under="ignore"):
        raw = np.exp(_design(test_x) @ beta)
        smeared = raw * correction
    if (not np.isfinite(raw).all() or (raw <= 0).any()
            or not np.isfinite(smeared).all() or (smeared <= 0).any()):
        raise ValueError("HAR forecast overflowed or underflowed")
    return raw, smeared


def fit_predict_log_har(train_x, train_y, test_x, *, weights=None, smearing=True):
    """Fit log targets by horizon. Return level forecasts with the target's trailing shape."""
    fit = _fit_har(train_x, train_y, weights, smearing)
    return _predict_har(test_x, *fit)[1]


def compute_prequential_har_anchors(panel):
    """Predict each training year from earlier labels and freeze one fit for evaluation."""
    splits = panel["splits"]
    fit, train = splits["baseline_fit"], splits["train"]
    anchors = {"train": np.empty_like(train["variance"])}
    starts = train["origin"].astype("datetime64[s]").astype("datetime64[Y]")
    for year in np.unique(starts):
        previous = fit["label_ends"][:, -1] < year.astype("datetime64[s]").astype(np.int64)
        rows = starts == year
        anchors["train"][rows] = fit_predict_log_har(
            fit["har_features"][previous], fit["variance"][previous], train["har_features"][rows],
        )
    frozen = _fit_har(fit["har_features"], fit["variance"], None)
    for name in EVALUATION_SPLITS:
        anchors[name] = _predict_har(splits[name]["har_features"], *frozen)[1]
    return anchors


def _session_weights(session_index):
    return np.exp2((session_index - session_index.max()) / WLS_HALF_LIFE)


def _ewma_grid(variance):
    """Initialize after 22 observations; a missing mark contributes no update."""
    result = np.full_like(variance, np.nan)
    for i, series in enumerate(variance.T):
        observed = np.flatnonzero(np.isfinite(series))
        if len(observed) < HISTORY:
            continue
        value = series[observed[:HISTORY]].mean()
        result[observed[HISTORY - 1], i] = value
        for t in observed[HISTORY:]:
            value = 0.94 * value + 0.06 * series[t]
            result[t, i] = value
    return result


def _har_variants(train_x, train_y, sessions, test_x, prefix):
    predictions = {}
    for method, weights in (("ols", None), ("wls", _session_weights(sessions))):
        fit = _fit_har(train_x, train_y, weights)
        for name, x in test_x.items():
            raw, smear = _predict_har(x, *fit)
            predictions.setdefault(name, {}).update({
                f"{prefix}_{method}_raw": raw, f"{prefix}_{method}_smear": smear,
            })
    return predictions


def _per_currency_har(splits, results):
    for source, destinations in (("baseline_fit", ("val", "audit_in_universe")),
                                 ("transfer_adaptation_fit", ("audit_transfer",))):
        fit = splits[source]
        instruments = np.unique(np.concatenate([splits[s]["currency_index"] for s in destinations]))
        for i in instruments:
            mask = fit["currency_index"] == i
            if not mask.any():
                raise ValueError("per-currency HAR requires training data for each evaluated instrument")
            rows = {s: splits[s]["currency_index"] == i for s in destinations}
            forecasts = _har_variants(
                fit["har_features"][mask], fit["variance"][mask], fit["session_index"][mask],
                {s: splits[s]["har_features"][rows[s]] for s in destinations}, "per_currency_har",
            )
            for name, variants in forecasts.items():
                out = results[name]["variance"]
                for model, values in variants.items():
                    if model not in out:
                        out[model] = np.empty_like(splits[name]["variance"])
                    out[model][rows[name]] = values


def _probability_fit(fit):
    quantiles = np.quantile(fit["norm_return"], QUANTILE_LEVELS, axis=0).T
    rates = fit["downside"].mean(axis=0)
    # Scales differ only by sqrt(h), so the same training ranks serve all horizons.
    vol = fit["causal_scale"][:, 0]
    edges = np.quantile(vol, (0.2, 0.4, 0.6, 0.8))
    buckets = np.searchsorted(edges, vol)
    conditional = np.empty((5, len(HORIZONS)))
    for b in range(5):
        mask = buckets == b
        if not mask.any():
            raise ValueError("training volatility quintile has no observations")
        conditional[b] = fit["downside"][mask].mean(axis=0)
    return quantiles, rates, edges, conditional


def _keys(split):
    return tuple(zip(split["currency"].tolist(), split["origin"].tolist()))


def run_statistical_baselines(panel):
    """Return forecasts by split, with shared ordered (currency, origin) keys and horizons.

    Each variance model and downside probability has shape [rows, horizons]. Return
    quantiles append an axis in QUANTILE_LEVELS order. Adaptation is never eligible
    for the statistical champion.
    """
    splits = panel["splits"]
    fit = splits["baseline_fit"]
    mean = fit["variance"].mean(axis=0)
    ewma = _ewma_grid(panel["variance_grid"])
    quantiles, rates, edges, conditional = _probability_fit(fit)
    results = {}
    for name in EVALUATION_SPLITS:
        split = splits[name]
        t, i = split["session_index"], split["currency_index"]
        shape = split["variance"].shape
        scale = split["causal_scale"]
        results[name] = {
            "keys": _keys(split),
            "variance": {
                "ewma": np.broadcast_to(ewma[t, i, None], shape),
                "ma22": np.broadcast_to(np.exp(split["har_features"][:, 2:3]), shape),
                "persistence": np.broadcast_to(panel["variance_grid"][t, i, None], shape),
                "train_mean_const": np.broadcast_to(mean, shape),
            },
            "quantiles": scale[..., None] * quantiles,
            "downside_const": np.broadcast_to(rates, shape),
            "downside_vol_quintile": conditional[np.searchsorted(edges, scale[:, 0])],
        }
    for prefix in ("pooled_har", "pooled_har_factor"):
        x = {s: splits[s]["har_features"] for s in ("baseline_fit", *EVALUATION_SPLITS)}
        if prefix == "pooled_har_factor":
            x = {s: np.column_stack((har, splits[s]["global_factor"])) for s, har in x.items()}
        forecasts = _har_variants(x.pop("baseline_fit"), fit["variance"], fit["session_index"], x, prefix)
        for name, variants in forecasts.items():
            results[name]["variance"].update(variants)
    eligible = {key: True for key in results["val"]["variance"]}
    _per_currency_har(splits, results)
    for key in results["val"]["variance"]:
        eligible.setdefault(key, False)
    return {"horizons": HORIZONS, "quantile_levels": QUANTILE_LEVELS,
            "zero_shot_eligible": eligible, "splits": results}


def select_statistical_champion(baselines_result, panel):
    """Choose by date-averaged validation h=5 QLIKE, breaking exact ties by name."""
    split = panel["splits"]["val"]
    val = baselines_result["splits"]["val"]
    if (not len(split["origin"]) or baselines_result["horizons"] != HORIZONS
            or val["keys"] != _keys(split)):
        raise ValueError("expected aligned nonempty validation keys and horizons")
    _, indices, counts = np.unique(split["origin"], return_inverse=True, return_counts=True)
    if not (counts == len(panel["train_currencies"])).all():
        raise ValueError("expected complete validation dates")
    scores = []
    h = HORIZONS.index(5)
    for model, eligible in baselines_result["zero_shot_eligible"].items():
        if not eligible:
            continue
        forecast = val["variance"][model]
        if forecast.shape != split["variance"].shape:
            raise ValueError("validation variance shape mismatch")
        ratio = split["variance"][:, h] / forecast[:, h]
        if not np.isfinite(ratio).all() or (ratio <= 0).any():
            raise ValueError("QLIKE requires positive finite variance ratios")
        losses = ratio - np.log(ratio) - 1
        by_date = np.bincount(indices, weights=losses) / counts
        scores.append((float(by_date.mean()), model))
    return min(scores)[1]
