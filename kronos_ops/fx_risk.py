"""E2: matched-budget residual and cross-market forecasts on daily FX reference marks."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .context_fusion import MultiContextForecaster, pinball_loss
from .context_multitask import EVENT_EPS, binary_event_losses
from .fx_baselines import EVALUATION_SPLITS, QUANTILE_LEVELS, compute_prequential_har_anchors
from .fx_evidence import evaluate_e2_evidence, mse_losses, qlike_losses
from .fx_panel import (FEATURE_CHANNELS, HISTORY, HORIZONS, SENSITIVITY_FLOORS, SPLIT_BOUNDS,
                       TRAIN_CURRENCIES, load_fx_panel)
from .representation_audit import effective_rank
from .representation_views import CLIP, MAX_VALUES, MODES, STEP, quantization_diagnostics
from .residual_volatility import ResidualVolatilityModel, qlike_loss

PATCH = 11
LAYERS = 1
MAX_LOG_RATIO = 2.0
SEEDS = (76, 651, 2025)
DEFAULT_STEPS = 192
DEFAULT_BATCH_SIZE = 256
LR = 1e-3
WEIGHT_DECAY = 1e-2
GRAD_CLIP = 1.0
EVAL_BATCH = 512
CHANNELS = 2 * len(FEATURE_CHANNELS)


@dataclass(frozen=True)
class Arm:
    width: int
    fusion: str
    view: str = "continuous"
    streams_mode: str = "all"
    variance_only: bool = False
    freeze_encoder: bool = False
    shuffle_labels: bool = False


ARM_SPECS = {
    "residual_continuous": Arm(19, "residual", variance_only=True),
    "residual_scalar_quantized": Arm(19, "residual", "scalar_quantized", variance_only=True),
    "residual_hybrid": Arm(19, "residual", "hybrid", variance_only=True),
    "residual_random_frozen": Arm(19, "residual", variance_only=True, freeze_encoder=True),
    "primary": Arm(18, "primary"),
    "mean": Arm(18, "mean"),
    "attention": Arm(16, "attention"),
    "concat": Arm(14, "concat"),
    "attention_variance_only": Arm(16, "attention", variance_only=True),
    "attention_no_secondary": Arm(16, "attention", streams_mode="no_secondary"),
    "attention_no_brent": Arm(16, "attention", streams_mode="no_brent"),
    "attention_delayed_66": Arm(16, "attention", streams_mode="delayed_66"),
    "attention_permuted_context": Arm(16, "attention", streams_mode="permuted_context"),
    "attention_shuffled_labels": Arm(16, "attention", shuffle_labels=True),
}


def build_arm(spec, *, seed, streams=2 + len(TRAIN_CURRENCIES)):
    """Initialize on CPU without advancing the caller's generator."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        common = dict(channels=CHANNELS, history=HISTORY, horizons=len(HORIZONS), patch=PATCH,
                      width=spec.width, layers=LAYERS, max_log_ratio=MAX_LOG_RATIO)
        if spec.fusion == "residual":
            model = ResidualVolatilityModel(**common, heads=1)
            if spec.freeze_encoder:
                model.projection.requires_grad_(False)
                model.position.requires_grad_(False)
                model.blocks.requires_grad_(False)
            return model
        return MultiContextForecaster(**common, streams=streams, heads=2, fusion=spec.fusion,
                                      domains=0, quantiles=QUANTILE_LEVELS)


def _macs(spec, streams, batch_size):
    """Dense projections and attention products; approximate backward by two forward passes."""
    w, p = spec.width, HISTORY // PATCH
    residual = spec.fusion == "residual"
    s = 1 if residual else streams
    encoder = s * (p * 2 * PATCH * CHANNELS * w + LAYERS * (8 * p * w**2 + 2 * p**2 * w))
    if spec.fusion == "attention":
        encoder += (2 + 2 * s) * w**2 + 2 * s * w
    elif spec.fusion == "concat":
        encoder += s * w**2
    heads = len(HORIZONS) * w
    aux = 0 if residual else heads * (1 + len(QUANTILE_LEVELS))
    return batch_size * ((1 if spec.freeze_encoder else 3) * encoder + 3 * heads
                         + (1 if spec.variance_only else 3) * aux)


def _grid_tensors(panel, device):
    grids = {k: torch.as_tensor(panel[k], device=device) for k in
             ("fx_std_grid", "fx_obs_grid", "brent_std_grid", "brent_obs_grid")}
    grids["offsets"] = torch.arange(1 - HISTORY, 1, device=device)
    grids["peers"] = torch.arange(len(panel["train_currencies"]), device=device)
    return grids


def _donor_dates(n, seed):
    t = np.arange(n)
    latest = t - 66
    earliest = np.minimum(latest, np.maximum(HISTORY - 1, t - 252))
    return np.random.default_rng([seed, 1]).integers(earliest, latest + 1)


def _gather_batch_views(grid_tensors, session_indices, currency_indices, *, mode, streams_mode,
                        donor_dates=None):
    """Gather one historical window per stream; never index through a negative date."""
    g, t, i = grid_tensors, session_indices, currency_indices
    n = len(g["peers"])
    streams = 1 if streams_mode == "single" else n + 2
    if mode not in MODES or len(t) * streams * HISTORY * len(FEATURE_CHANNELS) > MAX_VALUES:
        raise ValueError("invalid view or batch exceeds representation budget")
    history = t[:, None] + g["offsets"]
    values = g["fx_std_grid"][history, i[:, None]][:, None]
    observed = g["fx_obs_grid"][history, i[:, None]][:, None]
    if streams_mode != "single":
        if streams_mode == "delayed_66":
            secondary = history - 66
        elif streams_mode == "permuted_context":
            secondary = donor_dates[t, None] + g["offsets"]
        elif streams_mode in ("all", "no_brent", "no_secondary"):
            secondary = history
        else:
            raise ValueError("unknown stream control")
        ix = secondary.clamp_min(0)
        peers = g["fx_std_grid"][ix, :n].transpose(1, 2)
        peer_mask = g["fx_obs_grid"][ix, :n].transpose(1, 2)
        oil, oil_mask = g["brent_std_grid"][ix, None], g["brent_obs_grid"][ix, None]
        oil, oil_mask = oil.transpose(1, 2), oil_mask.transpose(1, 2)
        peer_mask &= (i[:, None] != g["peers"])[:, :, None, None]
        if streams_mode in ("no_brent", "no_secondary"):
            oil_mask.zero_()
        if streams_mode == "no_secondary":
            peer_mask.zero_()
        values = torch.cat((values, peers, oil), dim=1)
        observed = torch.cat((observed, peer_mask, oil_mask), dim=1)
        observed[:, 1:] &= (secondary >= 0)[:, None, :, None]
    clean = values.masked_fill(~observed, 0.)
    if mode == "continuous":
        left = right = clean
    else:
        right = torch.round(clean.clamp(-CLIP, CLIP) / STEP) * STEP
        left = right if mode == "scalar_quantized" else clean
    return torch.cat((left, right), dim=-1), torch.cat((observed, observed), dim=-1)


def _shuffle_dates(train, seed):
    """Permute dates within matching currency sets, even on an unbalanced training panel."""
    rng = np.random.default_rng([seed, 2])
    _, date = np.unique(train["session_index"], return_inverse=True)
    currency = train["currency_index"]
    rows = np.full((date.max() + 1, currency.max() + 1), -1, dtype=np.int64)
    rows[date, currency] = np.arange(len(date))
    _, groups = np.unique(rows >= 0, axis=0, return_inverse=True)
    donors = np.empty(len(rows), dtype=np.int64)
    for group in np.unique(groups):
        order = rng.permutation(np.flatnonzero(groups == group))
        donors[order] = np.roll(order, 1)
    return rows[donors[date], currency]


def _training_tensors(train, anchor, device):
    data = {k: torch.as_tensor(train[k], dtype=torch.float32, device=device)
            for k in ("variance", "norm_return", "downside")}
    y, event = data["norm_return"], data["downside"]
    levels = torch.tensor(QUANTILE_LEVELS, device=device, dtype=torch.float32)
    quantiles = torch.quantile(y, levels, dim=0).T.expand(len(y), -1, -1)
    rate = event.mean(dim=0).clamp(EVENT_EPS, 1 - EVENT_EPS).expand_as(event)
    scales = {"qlike": qlike_loss(data["variance"], anchor),
              "pinball": pinball_loss(y, quantiles, levels),
              "bce": F.binary_cross_entropy(rate, event)}
    if any(not 0 < float(v) < np.inf for v in scales.values()):
        raise ValueError("training loss scales must be positive and finite")
    return data, scales, levels


def _forward(model, spec, grids, rows, ix, donors):
    t, i, anchor = rows
    residual = spec.fusion == "residual"
    x, mask = _gather_batch_views(grids, t[ix], i[ix], mode=spec.view,
                                  streams_mode="single" if residual else spec.streams_mode,
                                  donor_dates=donors)
    if residual:
        return {"variance": model(x[:, 0], mask[:, 0], anchor[ix])}
    domains = t.new_full((len(x),), -1)
    return model(x, mask, domains, anchor[ix])


class _BudgetExpired(Exception):
    pass


def _check_time(deadline):
    if perf_counter() >= deadline:
        raise _BudgetExpired


def _fit(model, spec, grids, rows, training, schedule, donors, shuffle, deadline):
    targets, scales, levels = training
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    started = perf_counter()
    for ix in schedule:
        _check_time(deadline)
        optimizer.zero_grad(set_to_none=True)
        out = _forward(model, spec, grids, rows, ix, donors)
        labels = shuffle[ix] if spec.shuffle_labels else ix
        loss = qlike_loss(targets["variance"][labels], out["variance"])
        if not spec.variance_only:
            pinball = pinball_loss(targets["norm_return"][labels], out["return_quantiles"], levels)
            prob = out["event_probability"].clamp(EVENT_EPS, 1 - EVENT_EPS)
            bce = F.binary_cross_entropy(prob, targets["downside"][labels])
            loss = (loss / scales["qlike"] + pinball / scales["pinball"] + bce / scales["bce"]) / 3
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP, error_if_nonfinite=True)
        optimizer.step()
    if levels.is_cuda:
        torch.cuda.synchronize(levels.device)
    return perf_counter() - started


@torch.no_grad()
def _diagnostics(model, spec, grids, rows, donors):
    # The variance head receives the pooled encoder output in both architectures.
    head = model.head if spec.fusion == "residual" else model.variance
    encoded = []
    handle = head.register_forward_pre_hook(lambda module, inputs: encoded.append(inputs[0]))
    try:
        n = len(rows[0])
        ix = torch.as_tensor(np.linspace(0, n - 1, min(n, EVAL_BATCH), dtype=np.int64), device=rows[0].device)
        _forward(model, spec, grids, rows, ix, donors)
    finally:
        handle.remove()
    digest = sha256()
    for p in model.parameters():
        digest.update(p.cpu().numpy().tobytes())
    return {"weights_sha256": digest.hexdigest(), "training_rank": effective_rank(encoded[0].cpu().numpy())}


@torch.no_grad()
def _predict(model, spec, grids, rows, donors, deadline):
    keys = ("variance",) if spec.variance_only else ("variance", "return_quantiles", "event_probability")
    chunks = {k: [] for k in keys}
    for start in range(0, len(rows[0]), EVAL_BATCH):
        _check_time(deadline)
        out = _forward(model, spec, grids, rows, slice(start, start + EVAL_BATCH), donors)
        for k in keys:
            chunks[k].append(out[k])
    return {k: torch.cat(parts).cpu().numpy() for k, parts in chunks.items()}


def forecast_metrics(split, prediction):
    """Per-horizon scores on complete dates; return forecasts are in cumulative return units."""
    metrics = {}
    if "variance" in prediction:
        metrics["qlike"] = qlike_losses(split["variance"], prediction["variance"])
        metrics["mse"] = mse_losses(split["variance"], prediction["variance"])
    if "return_quantiles" in prediction:
        y, q = split["cum_return"], prediction["return_quantiles"]
        diff, levels = y[..., None] - q, np.asarray(QUANTILE_LEVELS)
        metrics["pinball"] = np.maximum(diff * levels, diff * (levels - 1)).mean(axis=-1)
        metrics["coverage_80"] = (q[..., 0] <= y) & (y <= q[..., -1])
    if "event_probability" in prediction:
        scores = binary_event_losses(split["downside"], prediction["event_probability"])
        metrics.update({k: scores[k] for k in ("brier", "log_loss")})
    return {str(h): {k: float(v[:, j].mean()) for k, v in metrics.items()} for j, h in enumerate(HORIZONS)}


def _prepare(panel, device):
    splits, anchors = panel["splits"], compute_prequential_har_anchors(panel)
    rows = {}
    for name, anchor in anchors.items():
        split = splits[name]
        if not len(anchor):
            raise ValueError(f"empty {name} cohort")
        rows[name] = (torch.as_tensor(split["session_index"], device=device),
                      torch.as_tensor(split["currency_index"], device=device),
                      torch.as_tensor(anchor, device=device, dtype=torch.float32))
    training = _training_tensors(splits["train"], rows["train"][2], device)
    return rows, training, anchors


def run_fx_risk_study(panel, *, device="cpu", seeds=SEEDS, steps=DEFAULT_STEPS,
                      batch_size=DEFAULT_BATCH_SIZE, max_seconds=600.0):
    """Fit the entire registry or return an incomplete receipt without a scoreable ledger."""
    started = perf_counter()
    seeds = tuple(seeds)
    if (not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
            or type(steps) is not int or not 1 <= steps <= 2000 or type(batch_size) is not int
            or not 1 <= batch_size <= DEFAULT_BATCH_SIZE or not np.isfinite(max_seconds) or max_seconds < 0):
        raise ValueError("invalid seeds, steps, batch size or time budget")
    deadline = started + max_seconds
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("requested device unavailable")
    n_train = len(panel["train_currencies"])
    streams = n_train + 2
    splits = panel["splits"]
    train = splits["train"]
    if (np.any(train["currency_index"] >= n_train) or np.any(splits["baseline_fit"]["currency_index"] >= n_train)
            or any(splits[name]["label_ends"].max() >= splits["val"]["origin"].min()
                   for name in ("train", "baseline_fit"))
            or any(splits["val"]["label_ends"].max() >= splits[name]["origin"].min()
                   for name in EVALUATION_SPLITS[1:])):
        raise ValueError("invalid training universe or overlapping split clocks")
    arms = {name: {"seeds": {}} for name in ARM_SPECS}
    result = {"status": "incomplete", "neural_arms": arms, "predictions": {},
              "macs_method": "Analytical forward + backward dense and attention MAC estimate per update"}
    ledger = {name: {} for name in EVALUATION_SPLITS}
    try:
        _check_time(deadline)
        grids = _grid_tensors(panel, device)
        rows, training, anchors = _prepare(panel, device)
        result["training_loss_scales"] = {k: float(v) for k, v in training[1].items()}
        lo, hi = np.array(SPLIT_BOUNDS["train"], dtype="datetime64[s]").astype(np.int64)
        mask = (panel["sessions"] >= lo) & (panel["sessions"] <= hi)
        result["quantization"] = quantization_diagnostics(panel["fx_std_grid"][mask, :n_train, None],
                                                          panel["fx_obs_grid"][mask, :n_train, None])
        for seed in seeds:
            draws = np.random.default_rng(seed).integers(len(train["origin"]), size=(steps, batch_size))
            schedule = torch.as_tensor(draws, device=device)
            donors = torch.as_tensor(_donor_dates(len(panel["sessions"]), seed), device=device)
            shuffle = torch.as_tensor(_shuffle_dates(train, seed), device=device)
            for name, spec in ARM_SPECS.items():
                _check_time(deadline)
                model = build_arm(spec, seed=seed, streams=streams).to(device)
                arm = arms[name]
                if seed == seeds[0]:
                    arm.update(param_count=sum(p.numel() for p in model.parameters()),
                               trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                               macs_per_step=_macs(spec, streams, batch_size))
                seconds = _fit(model, spec, grids, rows["train"], training, schedule, donors, shuffle, deadline)
                model.train(False)
                _check_time(deadline)
                info = _diagnostics(model, spec, grids, rows["train"], donors)
                info.update(training_seconds=seconds, updates_per_second=steps / seconds, metrics={}, saturation={})
                for split_name in EVALUATION_SPLITS:
                    split = splits[split_name]
                    pred = _predict(model, spec, grids, rows[split_name], donors, deadline)
                    if not spec.variance_only:
                        pred["return_quantiles"] = pred["return_quantiles"] * split["causal_scale"][..., None]
                    ledger[split_name][f"{name}_seed_{seed}"] = pred
                    info["metrics"][split_name] = forecast_metrics(split, pred)
                    correction = np.log(pred["variance"] / anchors[split_name])
                    info["saturation"][split_name] = float((np.abs(correction) >= 0.99 * MAX_LOG_RATIO).mean())
                arm["seeds"][str(seed)] = info
                _check_time(deadline)
            counts = [arm["param_count"] for arm in arms.values()]
            if max(counts) / min(counts) > 1.03:
                raise ValueError("neural parameter spread exceeds 3%")
        for name, arm in arms.items():
            arm["metrics"] = {}
            for split_name, forecasts in ledger.items():
                members = [forecasts[f"{name}_seed_{seed}"] for seed in seeds]
                forecasts[name] = {k: np.mean([m[k] for m in members], axis=0, dtype=np.float64) for k in members[0]}
                arm["metrics"][split_name] = forecast_metrics(splits[split_name], forecasts[name])
        _check_time(deadline)
        result.update(status="complete", predictions=ledger)
    except _BudgetExpired:
        result["reason"] = "max_seconds exceeded"
    result["elapsed_seconds"] = perf_counter() - started
    return result


def audit_actuals(panel):
    return {name.removeprefix("audit_"): {"currencies": split["currency"], "origins": split["origin"],
                                         "label_ends": split["label_ends"], "variance": split["variance"]}
            for name, split in panel["splits"].items() if name in EVALUATION_SPLITS[1:]}


def evaluate_floor_sensitivity(fx_source, brent_source, frozen_predictions, statistical_champion, *,
                               expected_hashes=None, **evidence_options):
    """Recompute targets and the same gate, holding all forecasts and the champion fixed."""
    reports = {}
    for floor in SENSITIVITY_FLOORS:
        panel = load_fx_panel(fx_source, brent_source, variance_floor=floor)
        if expected_hashes is not None and expected_hashes != {k: v["sha256"] for k, v in panel["sources"].items()}:
            raise ValueError("input hashes changed during sensitivity analysis")
        reports[str(floor)] = evaluate_e2_evidence(audit_actuals(panel), frozen_predictions,
                                                    statistical_champion=statistical_champion, **evidence_options)
    return reports
