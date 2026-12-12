"""E3: independently fitted, anchor-relative forecasts of intraday realized variance."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .fx_evidence import diebold_mariano_nw
from .intraday_rv_baselines import fit_predict_all_baselines
from .intraday_rv_evidence import _mcs, aggregate_panel_by_date, evaluate_e3_evidence
from .intraday_rv_panel import (
    CUTOFF_EPOCH, HISTORY, HORIZONS, PROFILE_CHANNELS, SCALE_CHANNEL, SCALE_FREE_CHANNELS,
    SPLIT_BOUNDS, TABULAR_FEATURES,
)
from .representation_audit import effective_rank
from .residual_volatility import ResidualVolatilityModel, qlike_loss

SEEDS = (76, 651, 2025)
DEFAULT_STEPS = 192
DEFAULT_BATCH_SIZE = 256
LR, WEIGHT_DECAY, GRAD_CLIP = 1e-3, 1e-2, 1.0
PATCH, WIDTH, HEADS, MLP_WIDTH = 2, 32, 2, 94
MAX_LOG_RATIO = 2.0
CHANNELS = (*SCALE_FREE_CHANNELS, *PROFILE_CHANNELS, SCALE_CHANNEL)
PRIMARY = "scale_free_residual"
AWARE = "scale_aware_residual"
PROFILE = "intraday_profile_residual"
FROZEN = "scale_free_random_frozen"
SHUFFLED = "scale_free_shuffled_labels"
TABULAR = "tabular_mlp_scale_free"
SEQUENCE_ARMS = (PRIMARY, AWARE, PROFILE, FROZEN, SHUFFLED)
ARMS = (*SEQUENCE_ARMS, TABULAR)
AUDITS = ("audit_in_universe", "audit_unseen_instruments", "audit_unseen_class")
NATIVE = "audit_crypto_native"
MANDATORY_FRONTIER = (
    "pooled_sf_har_ols_smear", "pooled_sf_har_rsv_cj_q_ols_smear", "pooled_quad_ridge_sf",
    "pooled_hist_gbdt_qlike_sf", "per_asset_har_expanding_ols_smear", "realized_garch",
)
_SEQ_KEYS = ("seq_scale_free", "seq_profile", "seq_log_a22")
_PROBES = (PRIMARY, TABULAR, PROFILE, AWARE)
_EVAL_BATCH = 512


class TabularResidualVolatilityModel(nn.Module):
    """Same bounded, baseline-initialized variance head, without sequence inputs."""

    def __init__(self, horizons=1, *, width=MLP_WIDTH, max_log_ratio=MAX_LOG_RATIO):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(len(TABULAR_FEATURES), width), nn.GELU(),
                                     nn.Linear(width, width), nn.GELU())
        self.head = nn.Linear(width, horizons)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.max_log_ratio = max_log_ratio

    def forward(self, features, baseline):
        raw = self.head(self.encoder(features))
        if baseline.shape != raw.shape:
            raise ValueError("expected a baseline per row and horizon")
        return baseline * torch.exp(self.max_log_ratio * torch.tanh(raw.to(baseline.dtype)))


def build_arm(arm, *, seed):
    """Initialize identical sequence weights without consuming the caller's RNG."""
    if arm not in ARMS:
        raise ValueError(f"unknown E3 arm: {arm}")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if arm == TABULAR:
            return TabularResidualVolatilityModel()
        model = ResidualVolatilityModel(len(CHANNELS), HISTORY, 1, patch=PATCH, width=WIDTH,
                                        heads=HEADS, layers=1, max_log_ratio=MAX_LOG_RATIO)
        if arm == FROZEN:
            model.projection.requires_grad_(False)
            model.position.requires_grad_(False)
            model.blocks.requires_grad_(False)
        return model


def _macs(arm, draws):
    if arm == TABULAR:
        return 3 * draws * MLP_WIDTH * (len(TABULAR_FEATURES) + MLP_WIDTH + 1)
    p = HISTORY // PATCH
    encoder = p * (2 * PATCH * len(CHANNELS) * WIDTH + 8 * WIDTH**2 + 2 * p * WIDTH)
    return draws * ((1 if arm == FROZEN else 3) * encoder + 3 * WIDTH)


def _schedule(train, seed, horizon, steps, batch_size):
    rng = np.random.default_rng([seed, horizon])
    classes = np.unique(train["asset_class"])
    sampled = rng.integers(len(classes), size=steps * batch_size)
    schedule = np.empty_like(sampled)
    for k, group in enumerate(classes):
        positions = np.flatnonzero(sampled == k)
        instruments = np.unique(train["instrument"][train["asset_class"] == group])
        chosen = rng.integers(len(instruments), size=len(positions))
        for i, symbol in enumerate(instruments):
            ix = positions[chosen == i]
            schedule[ix] = rng.choice(np.flatnonzero(train["instrument"] == symbol), size=len(ix))
    return schedule.reshape(steps, batch_size)


def shuffled_targets(train, anchor, seed):
    """Cycle dates within class, skipping missing dates for each instrument."""
    rng = np.random.default_rng([seed, 2])
    ratio = train["target_rv"] / anchor
    shuffled = np.empty_like(ratio)
    for group in np.unique(train["asset_class"]):
        rows = np.flatnonzero(train["asset_class"] == group)
        dates, date = np.unique(train["origin_date"][rows], return_inverse=True)
        order = rng.permutation(len(dates))
        rows = rows[np.argsort(order[date], kind="stable")]
        symbols = train["instrument"][rows]
        for symbol in np.unique(symbols):
            ix = rows[symbols == symbol]
            shuffled[ix] = anchor[ix] * ratio[np.roll(ix, 1)]
    return shuffled


def _standardize(split, scalers, device, dtype):
    def standard(key):
        scaler = scalers[key]
        values = split[key] - scaler["mean"]
        values /= scaler["std"]
        values[..., ~scaler["active_mask"]] = 0.0
        return values

    sequence = np.concatenate([standard(key) for key in _SEQ_KEYS], axis=-1)
    active = np.concatenate([scalers[key]["active_mask"] for key in _SEQ_KEYS])
    return (torch.as_tensor(sequence, dtype=dtype, device=device), torch.as_tensor(active, device=device),
            torch.as_tensor(standard("har_cjq_features"), dtype=dtype, device=device))


def _arm_inputs(arm, standardized):
    sequence, active, tabular = standardized
    if arm == TABULAR:
        return (tabular,)
    mask = active.clone()
    if arm != PROFILE:
        mask[len(SCALE_FREE_CHANNELS):-1] = False
    if arm != AWARE:
        mask[-1] = False
    return sequence.masked_fill(~mask, 0.0), mask.expand_as(sequence)


class _BudgetExpired(Exception):
    pass


def _check_time(deadline):
    if perf_counter() >= deadline:
        raise _BudgetExpired


def _fit(model, inputs, baseline, target, schedule, deadline):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    for ix in schedule:
        _check_time(deadline)
        optimizer.zero_grad(set_to_none=True)
        forecast = model(*(x[ix] for x in inputs), baseline[ix])
        qlike_loss(target[ix], forecast).backward()
        nn.utils.clip_grad_norm_(params, GRAD_CLIP, error_if_nonfinite=True)
        optimizer.step()
    model.eval()


@torch.no_grad()
def _diagnostics(model, inputs, baseline, arm, draws):
    encoded = []
    hook = model.head.register_forward_pre_hook(lambda module, args: encoded.append(args[0]))
    try:
        n = len(baseline)
        ix = torch.as_tensor(np.linspace(0, n - 1, min(n, _EVAL_BATCH), dtype=np.int64), device=baseline.device)
        model(*(x[ix] for x in inputs), baseline[ix])
    finally:
        hook.remove()
    digest = sha256()
    for p in model.parameters():
        digest.update(p.cpu().numpy())
    return {"weights_sha256": digest.hexdigest(), "training_rank": effective_rank(encoded[0].cpu().numpy()),
            "total_params": sum(p.numel() for p in model.parameters()),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "estimated_macs": _macs(arm, draws)}


@torch.no_grad()
def _predict(model, inputs, baseline, deadline):
    result = np.empty(len(baseline), dtype=np.float64)
    for offset in range(0, len(result), _EVAL_BATCH):
        _check_time(deadline)
        ix = slice(offset, offset + _EVAL_BATCH)
        result[ix] = model(*(x[ix] for x in inputs), baseline[ix])[:, 0].cpu().numpy()
    return result


def _fit_horizon(cohorts, scalers, anchors, forecasts, horizon, device, steps, batch_size, deadline):
    train = cohorts["train"]
    prepared = {name: _standardize(cohorts[name], scalers, device, torch.float32) for name in anchors}
    baseline = {name: torch.as_tensor(b[:, None], device=device) for name, b in anchors.items() if name != "train"}

    def relative(values):
        return torch.as_tensor((values / train["a22"])[:, None], dtype=torch.float32, device=device)

    b, y = relative(anchors["train"]), relative(train["target_rv"])
    schedules = {s: torch.as_tensor(_schedule(train, s, horizon, steps, batch_size), device=device) for s in SEEDS}
    diagnostics, models = {}, {}
    for arm in ARMS:
        inputs = {name: _arm_inputs(arm, data) for name, data in prepared.items()}
        diagnostics[arm] = {}
        if arm in _PROBES:
            models[arm] = {}
        for seed in SEEDS:
            _check_time(deadline)
            started = perf_counter()
            model = build_arm(arm, seed=seed).to(device)
            target = relative(shuffled_targets(train, anchors["train"], seed)) if arm == SHUFFLED else y
            _fit(model, inputs["train"], b, target, schedules[seed], deadline)
            info = _diagnostics(model, inputs["train"], b, arm, steps * batch_size)
            for name, out in forecasts.items():
                out[f"{arm}_seed{seed}"] = _predict(model, inputs[name], baseline[name], deadline)
            diagnostics[arm][str(seed)] = {**info, "elapsed_seconds": perf_counter() - started}
            if arm in models:
                models[arm][seed] = model
        for out in forecasts.values():
            out[arm] = sum(out[f"{arm}_seed{s}"] for s in SEEDS) / len(SEEDS)
    counts = {arm: diagnostics[arm][str(SEEDS[0])]["total_params"] for arm in ARMS}
    if len({counts[a] for a in SEQUENCE_ARMS}) != 1 or abs(counts[TABULAR] / counts[PRIMARY] - 1) > 0.05:
        raise ValueError("unmatched E3 model capacities")
    return diagnostics, models


@torch.no_grad()
def verify_scale_equivariance(models, split, anchor, scalers):
    """Probe the same input path and trained weights in float64, without changing the live models."""
    n = len(anchor)
    ix = np.linspace(0, n - 1, min(n, 64), dtype=np.int64)
    sample = {key: split[key][ix] for key in (*_SEQ_KEYS, "har_cjq_features", "a22")}
    base = _standardize(sample, scalers, "cpu", torch.float64)
    b = anchor[ix]
    _, groups = np.unique(split["instrument"][ix], return_inverse=True)
    factors = {"0.1": np.full(len(ix), 0.1), "10": np.full(len(ix), 10.0), "mixed": np.where(groups % 2, 10., 0.1)}
    probes = {arm: [deepcopy(models[arm][s]).cpu().double().eval() for s in SEEDS] for arm in _PROBES}

    def forecasts(arm, data, scale, baseline):
        inputs = _arm_inputs(arm, data)
        relative = torch.from_numpy((baseline / scale)[:, None])
        values = [m(*inputs, relative)[:, 0].numpy() * scale for m in probes[arm]]
        return np.stack([*values, sum(values) / len(values)])

    def scale_slot(data, scale, baseline):
        projected = []

        def capture(module, args):
            packed = args[0].reshape(len(ix), HISTORY, 2 * len(CHANNELS))
            projected.append(packed[..., [len(CHANNELS) - 1, -1]].numpy())

        inputs = _arm_inputs(AWARE, data)
        relative = torch.from_numpy((baseline / scale)[:, None])
        for model in probes[AWARE]:
            hook = model.projection.register_forward_pre_hook(capture)
            try:
                model(*inputs, relative)
            finally:
                hook.remove()
        slots = np.stack(projected)
        return slots[..., 0], bool((slots[..., 1] == 1).all())

    original = {arm: forecasts(arm, base, sample["a22"], b) for arm in (PRIMARY, TABULAR, PROFILE)}
    aware, passed = scale_slot(base, sample["a22"], b)
    checks = {}
    for name, c in factors.items():
        shift = 2 * np.log(c)
        scaled = {**sample, "a22": sample["a22"] * c**2,
                  "seq_log_a22": sample["seq_log_a22"] + shift[:, None, None]}
        data = _standardize(scaled, scalers, "cpu", torch.float64)
        scaled_b = b * c**2
        moved, observed = scale_slot(data, scaled["a22"], scaled_b)
        change = (moved - aware) * scalers["seq_log_a22"]["std"]
        error = float(np.abs(change - shift[:, None]).max())
        passed &= observed and error < 1e-6
        checks[name] = {AWARE: {"max_input_shift_error": error}}
        for arm, before in original.items():
            after = forecasts(arm, data, scaled["a22"], scaled_b)
            delta = np.abs(np.log(after / scaled_b) - np.log(before / b)).max(axis=1)
            ratio = np.abs(np.log(after / before) - shift).max(axis=1)
            passed &= bool((delta < 1e-6).all() and (ratio < 1e-6).all())
            checks[name][arm] = {str(key): {"max_delta_error": float(d), "max_log_ratio_error": float(r)}
                                 for key, d, r in zip((*SEEDS, "ensemble"), delta, ratio)}
    return {"equivariance_checks_passed": passed, "n_rows": len(ix), "checks": checks}


def _aggregate(split, forecasts, *, target="target_rv", keep=slice(None)):
    return aggregate_panel_by_date(split["instrument"][keep], split["asset_class"][keep], split["origin_date"][keep],
                                   split[target][keep], split["a22"][keep], {k: v[keep] for k, v in forecasts.items()})


def _best(means, regimes, eligible=("zero_shot", "adapted")):
    return min((m for m in means if regimes[m] in eligible), key=lambda m: (means[m]["qlike"], m), default=None)


def _restrictions(split, forecasts, regimes):
    models = {k: v for k, v in forecasts.items() if k != "oracle"}
    means = _aggregate(split, models)["means"]
    best = _best(means, regimes)
    delta = means[PRIMARY]["qlike"] - means[best]["qlike"]
    result = {"best_realistic_benchmark": best, "rv5_delta": delta}
    for key in ("target_rv10", "target_rv15", "target_full_96", "history_and_target_full_96"):
        noise = key in ("target_rv10", "target_rv15")
        target = key if noise else "target_rv"
        keep = np.isfinite(split[target]) & (split[target] > 0) if noise else split["target_full"]
        if key == "history_and_target_full_96":
            keep = keep & split["history_full"]
        rates = {str(s): float(keep[split["instrument"] == s].mean()) for s in np.unique(split["instrument"])}
        row = result[key] = {"retained_rows": int(keep.sum()), "selection_rates": rates}
        if keep.any():
            scores = _aggregate(split, models, target=target, keep=keep)["means"]
            diff = scores[PRIMARY]["qlike"] - scores[best]["qlike"]
            row.update(qlike={m: v["qlike"] for m, v in scores.items()}, delta_vs_frontier=diff,
                       ranking_reverses=diff * delta < 0)
            if noise:
                row["median_rv5_ratio"] = float(np.median(split["target_rv"][keep] / split[target][keep]))
    return result


def _stress(split, forecasts, regimes, h, *, native, mcs_resamples):
    grid = _aggregate(split, forecasts)
    means, series = grid["means"], grid["series"]
    best = _best(means, regimes)
    benchmarks = {*MANDATORY_FRONTIER, best} & means.keys()
    result = {"means": means, "best_realistic_benchmark": best, "n_dates": len(grid["dates"])}
    if native:
        for regime in ("adapted", "zero_shot"):
            name = result[f"best_{regime}"] = _best(means, regimes, (regime,))
            if name is not None:
                benchmarks.add(name)
        realistic = {m for m in means if regimes[m] in ("zero_shot", "adapted", "neural")}
        result["mcs90"] = _mcs(grid, realistic, PRIMARY, 44, mcs_resamples, 651) if len(grid["dates"]) >= 44 else None
    result["dm"] = {m: diebold_mariano_nw(series[PRIMARY]["qlike"], series[m]["qlike"], lag=max(h - 1, 43))
                    for m in sorted(benchmarks)}
    return result


def evaluate_e3_sensitivities(panel, predictions, model_regimes, *, mcs_resamples=5000):
    """Rescore the existing ledger. The RV5 winner stays fixed on every restricted sample."""
    result = {"primary": {}, "secondary": {}}
    for h, splits in predictions.items():
        for name, forecasts in splits.items():
            if name not in AUDITS and not (name == NATIVE and h == 1):
                continue
            split = panel["cohorts"][h][name]
            if not len(split["target_rv"]):
                continue
            if h == 1 and name in AUDITS:
                result["primary"][name] = _restrictions(split, forecasts, model_regimes)
            else:
                scores = _stress(split, forecasts, model_regimes, h, native=name == NATIVE, mcs_resamples=mcs_resamples)
                if name == NATIVE:
                    result[name] = scores
                else:
                    result["secondary"].setdefault(str(h), {})[name] = scores
    return result


def _leakage_checks(panel, cohorts, metadata):
    dev = set(panel["dev_instruments"])
    unseen = set(panel["unseen_instruments"])
    crypto = set(panel["unseen_class_instruments"])
    held_out = {"adapt_unseen_instruments": unseen, "audit_unseen_instruments": unseen,
                "adapt_unseen_class": crypto, "audit_unseen_class": crypto, "adapt_crypto_native": crypto, NATIVE: crypto}
    if dev & unseen or dev & crypto or unseen & crypto:
        return False
    for name, split in cohorts.items():
        start, end = SPLIT_BOUNDS[name]
        lower = int(np.datetime64(start, "s").astype(np.int64))
        upper = int(np.datetime64(end, "s").astype(np.int64)) + 86399
        origin, label = split["origin_close"], split["label_end"]
        if not ((lower <= origin) & (origin < label) & (label <= min(upper, CUTOFF_EPOCH))).all():
            return False
        if not set(split["instrument"]) <= held_out.get(name, dev):
            return False
    return all(record["max_label_end"] < int(np.datetime64("2019" if year == "frozen" else year, "s").astype(np.int64))
               for year, record in metadata.items())


def _ledger(panel, predictions):
    arrays = {"horizons": np.asarray(tuple(predictions))}
    fields = ("instrument", "asset_class", "origin_date", "origin_close", "label_end", "a22", "target_rv",
              "target_rv10", "target_rv15", "target_full", "history_full")
    for h, splits in predictions.items():
        for name, models in splits.items():
            prefix = f"h{h}/{name}/"
            split = panel["cohorts"][h][name]
            arrays.update({prefix + k: split[k] for k in fields})
            arrays.update({prefix + m: values for m, values in models.items()})
    return arrays


def _code_hashes():
    root = Path(__file__).resolve().parent
    modules = ("intraday_rv_study", "intraday_rv_panel", "intraday_rv_baselines", "intraday_rv_evidence",
               "fx_evidence", "representation_audit", "residual_volatility", "paired_evidence", "local_io")
    return {f"kronos_ops/{m}.py": sha256((root / f"{m}.py").read_bytes()).hexdigest() for m in modules}


def run_intraday_rv_study(panel, *, device="cpu", steps=DEFAULT_STEPS, batch_size=DEFAULT_BATCH_SIZE,
                          max_seconds=300., bootstrap_resamples=10000, mcs_resamples=5000, horizons=None):
    """Return the E3 receipt and keyed forecasts, or no scores or ledger after a timeout."""
    start = perf_counter()
    horizons = tuple(panel["horizons"] if horizons is None else horizons)
    if (1 not in horizons or len(set(horizons)) != len(horizons) or not set(horizons) <= set(HORIZONS)
            or not set(horizons) <= panel["cohorts"].keys() or any(type(h) is not int for h in horizons)):
        raise ValueError("expected distinct available E3 horizons including 1")
    if (type(steps) is not int or not 1 <= steps <= 2000 or type(batch_size) is not int or not 1 <= batch_size <= 256
            or not math.isfinite(max_seconds) or max_seconds < 0
            or any(type(n) is not int or n < 2 for n in (bootstrap_resamples, mcs_resamples))):
        raise ValueError("invalid E3 training, resampling or time budget")
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("requested device unavailable")
    deadline = start + max_seconds
    protocol = {"id": "E3", "primary_candidate": PRIMARY, "horizons": horizons, "seeds": SEEDS,
                "steps": steps, "batch_size": batch_size, "max_seconds": max_seconds, "history": HISTORY,
                "channels": CHANNELS, "tabular_features": TABULAR_FEATURES, "patch": PATCH, "width": WIDTH,
                "heads": HEADS, "layers": 1, "mlp_width": MLP_WIDTH, "max_log_ratio": MAX_LOG_RATIO,
                "lr": LR, "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP, "split_bounds": SPLIT_BOUNDS,
                "mandatory_frontier": MANDATORY_FRONTIER, "bootstrap_resamples": bootstrap_resamples,
                "mcs_resamples": mcs_resamples, "device": device, "macs_method": "dense + attention, backward ~2x forward"}
    timings = {}
    report = {"protocol": protocol, "selection_claim": False, "promotion_authorized": False,
              "code_sha256": _code_hashes(), "manifest_sha256": panel.get("manifest_sha256"),
              "sources": panel.get("sources", {}), "coverage": panel["coverage"], "timings": timings,
              "scalers": {k: {v: a.tolist() for v, a in scaler.items()} for k, scaler in panel["scalers"].items()},
              "q1_mean": panel["q1_mean"], "coverage_gate_passed": panel["coverage_gate_passed"],
              "session_coverage": {mode: {s: grid["coverage_stats"] for s, grid in group.items()}
                                   for mode, group in panel["sessions"].items()}}
    try:
        _check_time(deadline)
        baselines = fit_predict_all_baselines(panel, horizons=horizons)
        timings["baselines"] = perf_counter() - start
        _check_time(deadline)
        predictions, regimes = baselines["predictions"], baselines["regimes"]
        report.update({k: baselines[k] for k in ("anchor_fit_metadata", "garch_diagnostics", "fit_failures",
                                                "all_baselines_converged")})
        fits = [fit for group in baselines["garch_diagnostics"].values()
                for models in group.values() for fit in models.values()]
        report["garch_summary"] = {"fits": len(fits), "converged": sum(fit["converged"] for fit in fits)}
        regimes.update({m: "control" if m in (SHUFFLED, FROZEN) else "neural" for m in ARMS})
        regimes.update({f"{m}_seed{s}": "neural_seed" for m in ARMS for s in SEEDS})
        regimes["oracle"] = "control"
        leakage = all(_leakage_checks(panel, panel["cohorts"][h], meta)
                      for h, meta in baselines["anchor_fit_metadata"].items())
        arms, probes, validation = {}, {}, {}
        ready = leakage and set(predictions) == set(horizons)
        if ready:
            for h, splits in predictions.items():
                mark = perf_counter()
                cohorts, anchors = panel["cohorts"][h], baselines["prequential_anchors"][h]
                arms[str(h)], models = _fit_horizon(cohorts, panel["scalers"], anchors, splits, h, device,
                                                    steps, batch_size, deadline)
                timings[f"neural_h{h}"] = perf_counter() - mark
                mark = perf_counter()
                probes[str(h)] = verify_scale_equivariance(models, cohorts["val"], anchors["val"], panel["scalers"])
                timings[f"equivariance_h{h}"] = perf_counter() - mark
                for name, out in splits.items():
                    out["oracle"] = cohorts[name]["target_rv"]
                validation[str(h)] = _aggregate(cohorts["val"], splits["val"])["means"]
                _check_time(deadline)
        equivariance = ready and all(p["equivariance_checks_passed"] for p in probes.values())
        mark = perf_counter()
        sensitivities = evaluate_e3_sensitivities(panel, predictions, regimes, mcs_resamples=mcs_resamples) if ready else None
        timings["sensitivities"] = perf_counter() - mark
        _check_time(deadline)
        mark = perf_counter()
        actual = {k.removeprefix("audit_"): panel["cohorts"][1][k] for k in AUDITS if k in panel["cohorts"][1]}
        audit = {k.removeprefix("audit_"): v for k, v in predictions.get(1, {}).items() if k in AUDITS}
        evidence = evaluate_e3_evidence(
            actual, audit, regimes, mandatory_frontier=MANDATORY_FRONTIER,
            coverage_gate_passed=panel["coverage_gate_passed"] and len(actual) == len(AUDITS),
            all_baselines_converged=baselines["all_baselines_converged"], equivariance_checks_passed=equivariance,
            leakage_checks_passed=leakage, sensitivity_evaluations=sensitivities,
            bootstrap_resamples=bootstrap_resamples, mcs_resamples=mcs_resamples,
        )
        timings["evidence"] = perf_counter() - mark
        arrays = _ledger(panel, predictions) if ready else {}
        _check_time(deadline)
    except _BudgetExpired:
        return {**report, "status": "INCOMPLETE", "reason": "time budget exceeded", "evidence": None,
                "elapsed_seconds": perf_counter() - start}, {}
    report.update(status="COMPLETE", elapsed_seconds=perf_counter() - start, neural_arms=arms, model_regimes=regimes,
                  validation=validation, equivariance=probes, equivariance_checks_passed=equivariance,
                  leakage_checks_passed=leakage, evidence=evidence)
    return report, arrays
