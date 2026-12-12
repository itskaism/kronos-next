"""Matched-budget multi-task and fusion ablations on caller-prepared research rows.

Research-only: evaluates direct marginal return quantiles, positive variance
corrections, and binary event probabilities on identical point-in-time test
origins. Marginal heads do not imply a joint distribution across assets or
horizons. No model promotion or market-skill claim is authorized here.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .context_fusion import MAX_CONTEXT_VALUES, MultiContextForecaster, pinball_loss
from .context_training import _scale_context, context_cohort, update_schedule
from .paired_evidence import make_block_bootstrap_plan, paired_bootstrap_compare
from .residual_volatility import qlike_loss

EVENT_EPS = 1e-6
QUANTILE_LEVELS = (0.1, 0.5, 0.9)
NEURAL_ARMS = (
    ("single_return", "attention", "return", None),
    ("single_variance", "attention", "variance", None),
    ("single_event", "attention", "event", None),
    ("multitask_attention", "attention", "multitask", None),
    ("multitask_concat", "concat", "multitask", None),
    ("multitask_primary", "primary", "multitask", None),
    ("multitask_mean", "mean", "multitask", None),
    ("multitask_permuted_context", "attention", "multitask", "permuted_context"),
    ("shuffled_labels", "attention", "multitask", "shuffled_labels"),
)


def binary_event_losses(actual, probability, *, eps=EVENT_EPS):
    """Per-entry Brier score and clamped binary log-loss in FP64.

    Validates binary {0, 1} targets and probabilities in [0, 1]. Both Brier
    score and log-loss are proper scoring rules; clamping at [eps, 1 - eps]
    keeps extreme-probability log-loss finite and explicit.
    """
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or not 0.0 < eps < 0.5:
        raise ValueError("eps must be finite and in (0, 0.5)")
    y_raw = np.asarray(actual)
    p_raw = np.asarray(probability)
    if y_raw.ndim not in (1, 2) or not y_raw.size or y_raw.dtype.kind not in ("b", "i", "u", "f"):
        raise ValueError("actual must be a nonempty 1D or 2D binary array")
    if p_raw.shape != y_raw.shape or p_raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError("probability must be a numeric array matching actual shape")
    y = y_raw.astype(np.float64)
    p = p_raw.astype(np.float64)
    if not np.isfinite(y).all() or not ((y == 0.0) | (y == 1.0)).all():
        raise ValueError("actual event targets must be binary {0, 1}")
    if not np.isfinite(p).all() or not ((p >= 0.0) & (p <= 1.0)).all():
        raise ValueError("event probabilities must be finite and in [0, 1]")
    eps_f = float(eps)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        brier = np.square(p - y)
        clipped = np.clip(p, eps_f, 1.0 - eps_f)
        log_loss = -(y * np.log(clipped) + (1.0 - y) * np.log(1.0 - clipped))
    if not np.isfinite(brier).all() or not np.isfinite(log_loss).all():
        raise ValueError("nonfinite binary event loss")
    return {"brier": brier, "log_loss": log_loss, "eps": eps_f}


def _require_aligned_float(data, key, shape, *, positive=False):
    if key not in data:
        raise ValueError(f"missing required array: {key}")
    raw = np.asarray(data[key])
    if raw.dtype.kind not in ("f", "i", "u") or raw.shape != shape:
        raise ValueError(f"{key} must be numeric with shape {shape}")
    arr = raw.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{key} must be finite")
    if positive and not (arr > 0.0).all():
        raise ValueError(f"{key} must be strictly positive")
    return arr


def _require_aligned_binary(data, key, shape):
    if key not in data:
        raise ValueError(f"missing required array: {key}")
    raw = np.asarray(data[key])
    if raw.dtype.kind not in ("b", "i", "u", "f") or raw.shape != shape:
        raise ValueError(f"{key} must be binary with shape {shape}")
    arr = raw.astype(np.float64)
    if not np.isfinite(arr).all() or not ((arr == 0.0) | (arr == 1.0)).all():
        raise ValueError(f"{key} must contain only binary {{0, 1}} values")
    return arr


def _pinball_2d(actual, forecast, levels):
    q = np.asarray(levels, dtype=np.float64)
    if forecast.shape != (*actual.shape, len(q)) or not np.isfinite(forecast).all():
        raise ValueError("invalid return quantile forecast shape or nonfinite values")
    if not (forecast[..., 1:] >= forecast[..., :-1]).all():
        raise ValueError("return quantile forecasts must be monotone")
    with np.errstate(over="ignore", invalid="ignore"):
        error = actual[:, :, None] - forecast
        loss = np.maximum(q * error, (q - 1.0) * error).mean(axis=-1)
    if not np.isfinite(loss).all():
        raise ValueError("nonfinite return pinball loss")
    return loss


def _qlike_2d(actual, forecast):
    if (forecast.shape != actual.shape or not np.isfinite(forecast).all()
            or not (forecast > 0.0).all()):
        raise ValueError("variance forecasts must be aligned, finite and strictly positive")
    with np.errstate(over="ignore", invalid="ignore"):
        delta = np.log(actual) - np.log(forecast)
        loss = np.expm1(delta) - delta
    if not np.isfinite(loss).all():
        raise ValueError("nonfinite variance QLIKE loss")
    return loss


def _domain_means(loss_2d, test_domains, unique_domains):
    return {
        kind: loss_2d[test_domains == kind].mean(axis=0).tolist()
        for kind in unique_domains
    }


def _non_identity_permutation(indices, rng):
    perm = rng.permutation(indices)
    if len(indices) > 1 and np.array_equal(perm, indices):
        perm = np.roll(indices, 1)
    return perm


def _permute_non_primary(x, mask, aux, aux_mask, train, test, seed):
    rng = np.random.default_rng([seed, 1])
    train_perm = _non_identity_permutation(train, rng)
    test_perm = _non_identity_permutation(test, rng)
    x_perm = x.copy()
    mask_perm = mask.copy()
    if x.shape[1] > 1:
        x_perm[train, 1:] = x[train_perm, 1:]
        mask_perm[train, 1:] = mask[train_perm, 1:]
        x_perm[test, 1:] = x[test_perm, 1:]
        mask_perm[test, 1:] = mask[test_perm, 1:]
    aux_perm = None if aux is None else aux.copy()
    aux_mask_perm = None if aux_mask is None else aux_mask.copy()
    if aux_perm is not None:
        aux_perm[train] = aux[train_perm]
        aux_mask_perm[train] = aux_mask[train_perm]
        aux_perm[test] = aux[test_perm]
        aux_mask_perm[test] = aux_mask[test_perm]
    return x_perm, mask_perm, aux_perm, aux_mask_perm


def run_context_multitask_pilot(
    data,
    *,
    train_end,
    test_end,
    score_as_of,
    quotas,
    holdout_domains=(),
    holdout_instruments=(),
    steps=24,
    batch_size=8,
    seed=0,
    device="cpu",
    block_length=4,
    bootstrap_draws=200,
):
    """Run matched-budget single-head vs multi-task and fusion ablations.

    Reuses chronological cohort splitting, fixed epoch-tail batch schedules,
    and train-only context scaling from ``kronos_ops.context_training``. All
    nine neural arms and non-neural baselines are scored on the exact same
    test origins, with moving-block bootstrap differences computed via
    ``kronos_ops.paired_evidence`` after grouping contemporaneous test origins.
    """
    if not isinstance(data, Mapping):
        raise ValueError("data must be a mapping of aligned research arrays")
    if type(steps) is not int or not 1 <= steps <= 2000:
        raise ValueError("steps must be an integer in 1..2000")
    if type(batch_size) is not int or not 1 <= batch_size <= 256:
        raise ValueError("batch_size must be an integer in 1..256")
    if type(seed) is not int or not 0 <= seed < 2**32 - 1:
        raise ValueError("seed outside bounds")
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("device must be cpu or available cuda; no fallback")
    if not isinstance(data.get("provenance"), str) or not data["provenance"].strip():
        raise ValueError("require a caller-declared input snapshot identity")
    for required in ("instrument", "domain", "origin", "label_end", "label_ready", "values", "observed"):
        if required not in data:
            raise ValueError(f"missing required field: {required}")

    cohort = context_cohort(
        data["instrument"],
        data["domain"],
        data["origin"],
        data["label_end"],
        data["label_ready"],
        train_end=train_end,
        test_end=test_end,
        score_as_of=score_as_of,
        quotas=quotas,
        holdout_domains=holdout_domains,
        holdout_instruments=holdout_instruments,
        seed=seed,
    )
    train, test = cohort["train"], cohort["test"]
    n = len(data["origin"])
    target_shape = np.asarray(data["label_end"]).shape
    h = target_shape[1]

    x_raw, mask_raw = np.asarray(data["values"]), np.asarray(data["observed"])
    if (x_raw.ndim != 4 or len(x_raw) != n or x_raw.size > MAX_CONTEXT_VALUES
            or not 1 <= x_raw.shape[1] <= 16 or not 2 <= x_raw.shape[2] <= 4096
            or x_raw.shape[2] % 2 or not 1 <= x_raw.shape[3] <= 64):
        raise ValueError("require bounded [rows,streams,even history,channels]")
    x, mask, feature_scaling = _scale_context(x_raw, mask_raw, train)
    if not mask[np.r_[train, test], 0].any(axis=(1, 2)).all():
        raise ValueError("primary stream must have observed training-supported channels")

    aux, aux_mask, aux_scaling = None, None, None
    if ("auxiliary" in data) != ("auxiliary_observed" in data):
        raise ValueError("auxiliary features require an observed mask")
    if "auxiliary" in data:
        aux_raw = np.asarray(data["auxiliary"])
        if aux_raw.ndim != 2 or len(aux_raw) != n or not 1 <= aux_raw.shape[1] <= 256:
            raise ValueError("invalid auxiliary feature shape")
        aux, aux_mask, aux_scaling = _scale_context(aux_raw, data["auxiliary_observed"], train)

    ret_actual = _require_aligned_float(data, "return_target", target_shape)
    var_actual = _require_aligned_float(data, "variance_target", target_shape, positive=True)
    var_baseline = _require_aligned_float(data, "variance_baseline", target_shape, positive=True)
    evt_actual = _require_aligned_binary(data, "event_target", target_shape)

    # Validate paired bootstrap geometry before running training loops.
    test_origins = np.asarray(data["origin"], dtype=np.int64)[test]
    test_label_ends = np.asarray(data["label_end"], dtype=np.int64)[test]
    unique_origins, origin_inverse = np.unique(test_origins, return_inverse=True)
    unique_ends = np.full(len(unique_origins), np.iinfo(np.int64).min, dtype=np.int64)
    np.maximum.at(unique_ends, origin_inverse, test_label_ends.max(axis=1))
    bootstrap_plan = make_block_bootstrap_plan(
        pd.to_datetime(unique_origins, unit="s", utc=True),
        pd.to_datetime(unique_ends, unit="s", utc=True),
        resamples=bootstrap_draws,
        seed=seed,
        block_length=block_length,
    )

    # Train-only return target standardization and task loss normalization scales.
    ret_mean = ret_actual[train].mean(axis=0)
    ret_std = np.maximum(ret_actual[train].std(axis=0), 1e-6)
    if not np.isfinite(ret_mean).all() or not np.isfinite(ret_std).all():
        raise ValueError("training return target scaling is nonfinite")

    levels = QUANTILE_LEVELS
    q = np.asarray(levels, dtype=np.float64)
    scaled_ret_train = np.zeros_like(ret_actual)
    scaled_ret_train[train] = (ret_actual[train] - ret_mean) / ret_std
    var_train_only = np.ones_like(var_actual)
    var_train_only[train] = var_actual[train]
    evt_train_only = np.zeros_like(evt_actual)
    evt_train_only[train] = evt_actual[train]

    train_ret_base = float(_pinball_2d(
        scaled_ret_train[train],
        np.zeros((len(train), h, len(levels)), dtype=np.float64),
        levels,
    ).mean())
    train_var_base = float(_qlike_2d(var_actual[train], var_baseline[train]).mean())
    train_evt_rate = np.clip(evt_actual[train].mean(axis=0), EVENT_EPS, 1.0 - EVENT_EPS)
    train_evt_base = float(binary_event_losses(
        evt_actual[train],
        np.broadcast_to(train_evt_rate[None, :], (len(train), h)),
    )["log_loss"].mean())
    loss_scales = {
        "return": max(train_ret_base, 1e-2),
        "variance": max(train_var_base, 1e-2),
        "event": max(train_evt_base, 1e-2),
    }

    test_domains = np.asarray(data["domain"])[test]
    unique_test_domains = sorted({data["domain"][i] for i in test})

    # Non-neural baselines on the exact same test cohort.
    zero_ret_pred = np.zeros((len(test), h, len(levels)), dtype=np.float64)
    hist_ret_pred = np.broadcast_to(
        np.quantile(ret_actual[train], q, axis=0).T,
        (len(test), h, len(levels)),
    ).copy()
    base_var_pred = var_baseline[test].copy()
    rate_evt_pred = np.broadcast_to(train_evt_rate[None, :], (len(test), h)).copy()

    zero_pinball = _pinball_2d(ret_actual[test], zero_ret_pred, levels)
    hist_pinball = _pinball_2d(ret_actual[test], hist_ret_pred, levels)
    base_qlike = _qlike_2d(var_actual[test], base_var_pred)
    rate_evt_losses = binary_event_losses(evt_actual[test], rate_evt_pred)

    baselines = {
        "zero_return": {
            "return_quantiles": zero_ret_pred.tolist(),
            "return_pinball_by_origin": zero_pinball.tolist(),
            "return_pinball_mean": float(zero_pinball.mean()),
            "return_pinball_by_horizon": zero_pinball.mean(axis=0).tolist(),
            "return_pinball_by_domain": _domain_means(zero_pinball, test_domains, unique_test_domains),
        },
        "historical_quantiles": {
            "return_quantiles": hist_ret_pred.tolist(),
            "return_pinball_by_origin": hist_pinball.tolist(),
            "return_pinball_mean": float(hist_pinball.mean()),
            "return_pinball_by_horizon": hist_pinball.mean(axis=0).tolist(),
            "return_pinball_by_domain": _domain_means(hist_pinball, test_domains, unique_test_domains),
        },
        "baseline_variance": {
            "variance": base_var_pred.tolist(),
            "variance_qlike_by_origin": base_qlike.tolist(),
            "variance_qlike_mean": float(base_qlike.mean()),
            "variance_qlike_by_horizon": base_qlike.mean(axis=0).tolist(),
            "variance_qlike_by_domain": _domain_means(base_qlike, test_domains, unique_test_domains),
        },
        "train_event_rate": {
            "event_probability": rate_evt_pred.tolist(),
            "event_brier_by_origin": rate_evt_losses["brier"].tolist(),
            "event_brier_mean": float(rate_evt_losses["brier"].mean()),
            "event_brier_by_horizon": rate_evt_losses["brier"].mean(axis=0).tolist(),
            "event_brier_by_domain": _domain_means(rate_evt_losses["brier"], test_domains, unique_test_domains),
            "event_log_loss_by_origin": rate_evt_losses["log_loss"].tolist(),
            "event_log_loss_mean": float(rate_evt_losses["log_loss"].mean()),
            "event_log_loss_by_horizon": rate_evt_losses["log_loss"].mean(axis=0).tolist(),
            "event_log_loss_by_domain": _domain_means(rate_evt_losses["log_loss"], test_domains, unique_test_domains),
        },
    }

    def tensor(value, dtype):
        return torch.as_tensor(value, dtype=dtype, device=device)

    xv = tensor(x, torch.float32)
    mv = tensor(mask, torch.bool)
    av = None if aux is None else tensor(aux, torch.float32)
    am = None if aux_mask is None else tensor(aux_mask, torch.bool)

    x_perm, m_perm, aux_perm, aux_mask_perm = _permute_non_primary(
        x, mask, aux, aux_mask, train, test, seed,
    )
    xv_perm = tensor(x_perm, torch.float32)
    mv_perm = tensor(m_perm, torch.bool)
    av_perm = None if aux_perm is None else tensor(aux_perm, torch.float32)
    am_perm = None if aux_mask_perm is None else tensor(aux_mask_perm, torch.bool)

    y_ret_t = tensor(scaled_ret_train, torch.float32)
    y_var_t = tensor(var_train_only, torch.float64)
    y_evt_t = tensor(evt_train_only, torch.float32)
    var_base_t = tensor(var_baseline, torch.float64)

    shuf_perm = _non_identity_permutation(train, np.random.default_rng([seed, 2]))
    scaled_ret_shuf = np.zeros_like(ret_actual)
    scaled_ret_shuf[train] = scaled_ret_train[shuf_perm]
    var_shuf = np.ones_like(var_actual)
    var_shuf[train] = var_train_only[shuf_perm]
    evt_shuf = np.zeros_like(evt_actual)
    evt_shuf[train] = evt_train_only[shuf_perm]
    y_ret_shuf_t = tensor(scaled_ret_shuf, torch.float32)
    y_var_shuf_t = tensor(var_shuf, torch.float64)
    y_evt_shuf_t = tensor(evt_shuf, torch.float32)

    schedule = update_schedule(train, steps=steps, seed=seed, batch_size=batch_size)
    draws = np.concatenate(schedule)
    shared_ids = torch.full((n,), -1, dtype=torch.long, device=device)

    model_parameters = {}
    arm_reports = {}
    arm_losses_2d = {}
    eval_chunk = max(batch_size, 32)

    for name, fusion, objective, control in NEURAL_ARMS:
        if control == "permuted_context":
            features, observed, aux_v, aux_m = xv_perm, mv_perm, av_perm, am_perm
        else:
            features, observed, aux_v, aux_m = xv, mv, av, am
        if control == "shuffled_labels":
            y_ret, y_var, y_evt = y_ret_shuf_t, y_var_shuf_t, y_evt_shuf_t
        else:
            y_ret, y_var, y_evt = y_ret_t, y_var_t, y_evt_t

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = MultiContextForecaster(
                *features.shape[1:],
                h,
                patch=2,
                width=16,
                heads=2,
                layers=1,
                domains=0,
                aux_channels=0 if aux is None else aux.shape[1],
                fusion=fusion,
                quantiles=levels,
            ).to(device)
        param_count = sum(p.numel() for p in model.parameters())
        model_parameters[name] = param_count
        opt = torch.optim.AdamW(model.parameters(), lr=0.005)

        for batch in schedule:
            ix = tensor(batch, torch.long)
            kw = {} if aux_v is None else {"auxiliary": aux_v[ix], "auxiliary_observed": aux_m[ix]}
            opt.zero_grad(set_to_none=True)
            out = model(features[ix], observed[ix], shared_ids[ix], var_base_t[ix], **kw)
            if objective == "return":
                loss = pinball_loss(y_ret[ix], out["return_quantiles"], levels)
            elif objective == "variance":
                loss = qlike_loss(y_var[ix], out["variance"])
            elif objective == "event":
                prob = out["event_probability"].clamp(EVENT_EPS, 1.0 - EVENT_EPS)
                loss = F.binary_cross_entropy(prob, y_evt[ix])
            else:
                ret_loss = pinball_loss(y_ret[ix], out["return_quantiles"], levels) / loss_scales["return"]
                var_loss = qlike_loss(y_var[ix], out["variance"]) / loss_scales["variance"]
                prob = out["event_probability"].clamp(EVENT_EPS, 1.0 - EVENT_EPS)
                evt_loss = F.binary_cross_entropy(prob, y_evt[ix]) / loss_scales["event"]
                loss = (ret_loss + var_loss + evt_loss) / 3.0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()

        model.eval()
        ret_chunks, var_chunks, evt_chunks = [], [], []
        with torch.no_grad():
            for start in range(0, len(test), eval_chunk):
                ix = tensor(test[start:start + eval_chunk], torch.long)
                kw = {} if aux_v is None else {"auxiliary": aux_v[ix], "auxiliary_observed": aux_m[ix]}
                out = model(features[ix], observed[ix], shared_ids[ix], var_base_t[ix], **kw)
                ret_chunks.append(out["return_quantiles"].cpu().numpy())
                var_chunks.append(out["variance"].cpu().numpy())
                evt_chunks.append(out["event_probability"].cpu().numpy())

        ret_pred = (
            np.concatenate(ret_chunks, axis=0).astype(np.float64) * ret_std[None, :, None]
            + ret_mean[None, :, None]
        )
        var_pred = np.concatenate(var_chunks, axis=0).astype(np.float64)
        evt_pred = np.concatenate(evt_chunks, axis=0).astype(np.float64)

        pinball = _pinball_2d(ret_actual[test], ret_pred, levels)
        qlike = _qlike_2d(var_actual[test], var_pred)
        evt_losses = binary_event_losses(evt_actual[test], evt_pred)
        brier, log_loss = evt_losses["brier"], evt_losses["log_loss"]

        arm_losses_2d[name] = {
            "return_pinball": pinball,
            "variance_qlike": qlike,
            "event_brier": brier,
            "event_log_loss": log_loss,
        }
        arm_reports[name] = {
            "fusion": fusion,
            "objective": objective,
            "control": control,
            "parameters": param_count,
            "predictions": {
                "return_quantiles": ret_pred.tolist(),
                "variance": var_pred.tolist(),
                "event_probability": evt_pred.tolist(),
            },
            "return_pinball_by_origin": pinball.tolist(),
            "return_pinball_mean": float(pinball.mean()),
            "return_pinball_by_horizon": pinball.mean(axis=0).tolist(),
            "return_pinball_by_domain": _domain_means(pinball, test_domains, unique_test_domains),
            "variance_qlike_by_origin": qlike.tolist(),
            "variance_qlike_mean": float(qlike.mean()),
            "variance_qlike_by_horizon": qlike.mean(axis=0).tolist(),
            "variance_qlike_by_domain": _domain_means(qlike, test_domains, unique_test_domains),
            "event_brier_by_origin": brier.tolist(),
            "event_brier_mean": float(brier.mean()),
            "event_brier_by_horizon": brier.mean(axis=0).tolist(),
            "event_brier_by_domain": _domain_means(brier, test_domains, unique_test_domains),
            "event_log_loss_by_origin": log_loss.tolist(),
            "event_log_loss_mean": float(log_loss.mean()),
            "event_log_loss_by_horizon": log_loss.mean(axis=0).tolist(),
            "event_log_loss_by_domain": _domain_means(log_loss, test_domains, unique_test_domains),
        }

    def _origin_series(loss_2d):
        per_row = loss_2d.mean(axis=1)
        sums = np.zeros(len(unique_origins), dtype=np.float64)
        counts = np.zeros(len(unique_origins), dtype=np.int64)
        np.add.at(sums, origin_inverse, per_row)
        np.add.at(counts, origin_inverse, 1)
        return sums / counts

    def _paired_diff(baseline_arm, metric):
        comp = paired_bootstrap_compare(
            {
                baseline_arm: _origin_series(arm_losses_2d[baseline_arm][metric]),
                "multitask_attention": _origin_series(arm_losses_2d["multitask_attention"][metric]),
            },
            bootstrap_plan,
            baseline=baseline_arm,
        )
        candidate_row = comp["reports"]["multitask_attention"]
        return {
            "candidate": "multitask_attention",
            "baseline": baseline_arm,
            "metric": metric,
            "mean_loss": candidate_row["mean_loss"],
            "baseline_mean_loss": comp["reports"][baseline_arm]["mean_loss"],
            "difference_vs_baseline": candidate_row["difference_vs_baseline"],
            "difference_interval": candidate_row["difference_interval"],
            "plan_hash": comp["plan_hash"],
            "comparison_hash": comp["comparison_hash"],
            "lower_loss_is_better": True,
            "multiplicity_adjusted": False,
            "selection_claim": False,
        }

    paired_differences = {
        "multitask_attention_vs_single_return": {
            "return_pinball": _paired_diff("single_return", "return_pinball"),
        },
        "multitask_attention_vs_single_variance": {
            "variance_qlike": _paired_diff("single_variance", "variance_qlike"),
        },
        "multitask_attention_vs_single_event": {
            "event_brier": _paired_diff("single_event", "event_brier"),
            "event_log_loss": _paired_diff("single_event", "event_log_loss"),
        },
        "multitask_attention_vs_multitask_concat": {
            metric: _paired_diff("multitask_concat", metric)
            for metric in ("return_pinball", "variance_qlike", "event_brier", "event_log_loss")
        },
        "multitask_attention_vs_multitask_primary": {
            metric: _paired_diff("multitask_primary", metric)
            for metric in ("return_pinball", "variance_qlike", "event_brier", "event_log_loss")
        },
    }

    def keys(indices):
        return [[data["instrument"][i], int(data["origin"][i])] for i in indices]

    return {
        "schema_version": 1,
        "provenance": data["provenance"],
        "levels": list(levels),
        "cutoffs": [train_end, test_end, score_as_of],
        "seed": seed,
        "steps_per_arm": steps,
        "batch_size": batch_size,
        "model_parameters": model_parameters,
        "loss_scales": loss_scales,
        "domain_mapping": cohort["domain_mapping"],
        "eligible_counts": cohort["eligible_counts"],
        "sampled_counts": cohort["sampled_counts"],
        "train_keys": keys(train),
        "test_keys": keys(test),
        "update_draw_counts": {
            symbol: int((np.asarray(data["instrument"])[draws] == symbol).sum())
            for symbol in quotas
        },
        "update_schedule": [keys(batch) for batch in schedule],
        "planned_test_keys": keys(cohort["planned_test"]),
        "unscored_test_keys": keys(cohort["unscored_test"]),
        "feature_scaling": feature_scaling,
        "auxiliary_scaling": aux_scaling,
        "target_scaling": {"mean": ret_mean.tolist(), "std": ret_std.tolist()},
        "bootstrap_plan": {
            key: bootstrap_plan[key]
            for key in (
                "schema_version",
                "method",
                "rows",
                "label_overlap_span",
                "block_length",
                "resamples",
                "seed",
                "plan_hash",
                "limitations",
            )
        },
        "runtime": {"torch": str(torch.__version__), "numpy": np.__version__, "device": device},
        "baselines": baselines,
        "scores": arm_reports,
        "paired_differences": paired_differences,
        "selection_claim": False,
        "promotion_authorized": False,
    }
