"""Fixed-budget cross-market context ablations on caller-prepared research rows."""
from __future__ import annotations

import numpy as np
import torch

from .context_fusion import MAX_CONTEXT_VALUES, MultiContextForecaster, pinball_loss
from .representation_views import MODES, quantization_diagnostics, representation_views
from .research_weights import pack_research_weights
from .config_hash import hash_mapping


def context_cohort(instrument, domain, origin, label_end, label_ready, *,
                   train_end, test_end, score_as_of, quotas, seed=651,
                   holdout_domains=(), holdout_instruments=()):
    """Plan matched retrospective test rows and unique train draws per instrument.

    All instruments use one UTC cutoff. Training labels must already have
    arrived. Domains/instruments held out from training remain in the test
    cohort; a never-trained domain has ID -1. No duplicate cohort draws or test subsampling.
    The caller supplies actual source/calendar identities and target clocks.
    """
    if any(type(t) is not int for t in (train_end, test_end, score_as_of)) or not train_end < test_end <= score_as_of:
        raise ValueError("require ordered integer UTC cutoffs")
    if type(seed) is not int or not 0 <= seed < 2**32 - 1:
        raise ValueError("seed outside bounds")
    instrument, domain = tuple(instrument), tuple(domain)
    origin, end, ready = map(np.asarray, (origin, label_end, label_ready))
    if (origin.ndim != 1 or origin.dtype.kind != "i" or not 0 < len(origin) <= 10000
            or end.ndim != 2 or end.shape != ready.shape or end.shape[0] != len(origin)
            or not 1 <= end.shape[1] <= 128 or end.dtype.kind != "i" or ready.dtype.kind != "i"
            or (end <= origin[:, None]).any() or (ready < end).any()
            or (end[:, 1:] <= end[:, :-1]).any()
            or len(instrument) != len(origin) or len(domain) != len(origin)):
        raise ValueError("invalid origin or label clock arrays")
    if any(not isinstance(v, str) or not v.strip() for v in (*instrument, *domain)):
        raise ValueError("require nonempty instrument and domain identifiers")
    groups, domains = {}, {}
    for i, (symbol, kind) in enumerate(zip(instrument, domain)):
        if symbol in domains and domains[symbol] != kind:
            raise ValueError("instrument domain changed")
        if symbol in groups and origin[groups[symbol][-1]] >= origin[i]:
            raise ValueError("instrument origins must be strictly ordered")
        groups.setdefault(symbol, []).append(i)
        domains[symbol] = kind
    if (not set(holdout_domains) <= set(domain) or not set(holdout_instruments) <= set(instrument)
            or not isinstance(quotas, dict)):
        raise ValueError("unknown holdout or invalid quotas")
    eligible = (origin <= train_end) & (ready.max(axis=1) <= train_end)
    pools = {}
    for symbol, indices in sorted(groups.items()):
        if symbol in holdout_instruments or domains[symbol] in holdout_domains:
            continue
        ix = np.array(indices, dtype=np.int64)
        if eligible[ix].any():
            pools[symbol] = ix[eligible[ix]]
    if not pools or set(quotas) != set(pools):
        raise ValueError("quotas must name every eligible training instrument and no others")
    rng = np.random.default_rng(seed)
    draws = []
    for symbol, ix in pools.items():
        count = quotas[symbol]
        if type(count) is not int or not 1 <= count <= len(ix):
            raise ValueError("quota must fit unique eligible rows; no replay")
        draws.extend(rng.choice(ix, size=count, replace=False).tolist())
    train = np.array(sorted(draws), dtype=np.int64)
    planned = (origin > train_end) & (end.max(axis=1) <= test_end)
    test = np.flatnonzero(planned & (ready.max(axis=1) <= score_as_of))
    if len(train) < 16 or not len(test):
        raise ValueError("insufficient train or test cohort")
    known = {kind: i for i, kind in enumerate(sorted({domain[i] for i in train}))}
    if len(known) > 32:
        raise ValueError("at most 32 training domains")
    return {"train": train, "test": test, "planned_test": np.flatnonzero(planned),
            "unscored_test": np.flatnonzero(planned & (ready.max(axis=1) > score_as_of)),
            "domain_ids": np.array([known.get(kind, -1) for kind in domain], dtype=np.int64),
            "domain_mapping": known, "eligible_counts": {s: len(ix) for s, ix in pools.items()},
            "sampled_counts": dict(quotas)}


def update_schedule(rows, *, steps, seed, batch_size=32):
    """Fixed-step batches from successive shuffled epochs, including the tail.

    Within an epoch every selected row is used exactly once. Replays are
    explicit across epochs; all candidate arms consume the same schedule.
    """
    rows = np.asarray(rows)
    if (rows.ndim != 1 or rows.dtype.kind != "i" or not len(rows) or len(rows) > 10000
            or (rows < 0).any() or len(np.unique(rows)) != len(rows)):
        raise ValueError("schedule requires unique nonnegative row indices")
    if (type(steps) is not int or not 1 <= steps <= 2000 or type(batch_size) is not int
            or not 1 <= batch_size <= 256 or type(seed) is not int or not 0 <= seed < 2**32 - 1):
        raise ValueError("invalid schedule budget or seed")
    rng = np.random.default_rng(seed)
    batches = []
    while len(batches) < steps:
        epoch = rng.permutation(rows)
        batches.extend(epoch[i:i + batch_size].copy() for i in range(0, len(epoch), batch_size))
    return tuple(batches[:steps])


def _scale_context(values, observed, train):
    x, mask = np.asarray(values), np.asarray(observed)
    if (x.dtype.kind != "f" or mask.shape != x.shape or mask.dtype.kind != "b"
            or not np.isfinite(x[mask]).all()):
        raise ValueError("invalid observed context values")
    # All axes except the last are observations of the same channel schema.
    flat = x[train].reshape(-1, x.shape[-1]).astype(np.float64)
    seen = mask[train].reshape(flat.shape)
    count = seen.sum(axis=0)
    divisor = np.maximum(count, 1)
    mean = np.where(seen, flat, 0.).sum(axis=0) / divisor
    centered = np.where(seen, flat - mean, 0.)
    std = np.maximum(np.sqrt(np.square(centered).sum(axis=0) / divisor), 1e-6)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("training context scaling is nonfinite")
    usable = mask & (count > 0)
    scaled = np.where(usable, (np.where(usable, x, mean) - mean) / std, 0.).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise ValueError("scaled context is nonfinite")
    return scaled, usable, {"mean": mean.tolist(), "std": std.tolist(), "train_seen": count.tolist()}


def run_context_return_pilot(data, *, train_end, test_end, score_as_of, quotas,
                             holdout_domains=(), holdout_instruments=(), seed=651,
                             steps=100, device="cpu", representation_ablation=False, retain_arm=None):
    """Train separate return-quantile arms on the same cross-market draws.

    Prepared rows must be joined at their decision clocks; observed numeric
    auxiliary context must also be available then. This runner does not build
    historical news vintages or authenticate data rights. Only pinball loss
    is trained: variance and event heads are unused, not implicitly targets.
    """
    if type(representation_ablation) is not bool:
        raise ValueError("representation_ablation must be boolean")
    if retain_arm is not None and (not isinstance(retain_arm, str) or not retain_arm):
        raise ValueError("retain_arm must name a predeclared neural arm")
    if type(steps) is not int or not 1 <= steps <= 2000:
        raise ValueError("invalid fixed update budget")
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("device must be cpu or available cuda; no fallback")
    if not isinstance(data.get("provenance"), str) or not data["provenance"].strip():
        raise ValueError("require a caller-declared input snapshot identity")
    p = context_cohort(data["instrument"], data["domain"], data["origin"], data["label_end"], data["label_ready"],
                       train_end=train_end, test_end=test_end, score_as_of=score_as_of, quotas=quotas,
                       holdout_domains=holdout_domains, holdout_instruments=holdout_instruments, seed=seed)
    train, test = p["train"], p["test"]
    x, mask = np.asarray(data["values"]), np.asarray(data["observed"])
    n = len(data["origin"])
    if (x.ndim != 4 or len(x) != n or x.size > MAX_CONTEXT_VALUES
            or not 1 <= x.shape[1] <= 16 or not x.shape[2] or x.shape[2] % 2 or not x.shape[3]):
        raise ValueError("require bounded [rows,streams,even history,channels]")
    x, mask, scaling = _scale_context(x, mask, train)
    if not mask[np.r_[train, test], 0].any(axis=(1, 2)).all():
        raise ValueError("primary stream must have observed training-supported channels")
    aux, aux_mask, aux_scaling = None, None, None
    if ("auxiliary" in data) != ("auxiliary_observed" in data):
        raise ValueError("auxiliary features require an observed mask")
    if "auxiliary" in data:
        aux = np.asarray(data["auxiliary"])
        if aux.ndim != 2 or len(aux) != n or not 1 <= aux.shape[1] <= 256:
            raise ValueError("invalid auxiliary feature shape")
        aux, aux_mask, aux_scaling = _scale_context(aux, data["auxiliary_observed"], train)
    actual = np.asarray(data["return_target"], dtype=np.float64)
    if actual.shape != np.asarray(data["label_end"]).shape or not np.isfinite(actual[np.r_[train, test]]).all():
        raise ValueError("selected targets must be aligned and finite")
    mean, std = actual[train].mean(axis=0), np.maximum(actual[train].std(axis=0), 1e-6)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("training target scaling is nonfinite")
    levels = (.1, .5, .9)
    q = np.asarray(levels)
    h = actual.shape[1]
    forecasts = {"zero_return": np.zeros((len(test), h, len(q))),
                 "historical_quantiles": np.broadcast_to(np.quantile(actual[train], q, axis=0).T,
                                                          (len(test), h, len(q))).copy()}
    def tensor(v, dtype):
        return torch.as_tensor(v, dtype=dtype, device=device)
    xv, mv = tensor(x, torch.float32), tensor(mask, torch.bool)
    av = None if aux is None else tensor(aux, torch.float32)
    am = None if aux_mask is None else tensor(aux_mask, torch.bool)
    scaled_targets = np.zeros_like(actual)
    scaled_targets[train] = (actual[train] - mean) / std
    y = tensor(scaled_targets, torch.float32)
    schedule = update_schedule(train, steps=steps, seed=seed, batch_size=32)
    draws = np.concatenate(schedule)
    ids = tensor(p["domain_ids"], torch.long)
    params = {}
    arms = [(name, fusion, adapted, None) for name, fusion, adapted in
            (("primary", "primary", False), ("mean", "mean", False),
             ("attention", "attention", False), ("domain_adapted", "attention", True))]
    if representation_ablation:
        arms.extend((f"representation_{mode}", "attention", False, mode) for mode in MODES)
        # Validate the full transformed context budget before training any arm.
        representation_views(x, mask, mode="continuous")
    if retain_arm is not None and retain_arm not in {name for name, _, _, _ in arms}:
        raise ValueError("retain_arm must name a predeclared neural arm")
    checkpoint = None
    def keys(indices):
        return [[data["instrument"][i], int(data["origin"][i])] for i in indices]
    for name, fusion, adapted, mode in arms:
        features, observed = xv, mv
        if mode is not None:
            values, seen = representation_views(x, mask, mode=mode)
            features, observed = tensor(values, torch.float32), tensor(seen, torch.bool)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = MultiContextForecaster(*features.shape[1:], h, patch=2, width=16, heads=2, layers=1,
                                           domains=len(p["domain_mapping"]) if adapted else 0,
                                           aux_channels=0 if aux is None else aux.shape[1], fusion=fusion).to(device)
        model_ids = ids if adapted else torch.full_like(ids, -1)
        params[name] = sum(v.numel() for v in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        def predict(ix):
            kw = {} if av is None else {"auxiliary": av[ix], "auxiliary_observed": am[ix]}
            return model.forecast_returns(features[ix], observed[ix], model_ids[ix], **kw)
        for batch in schedule:
            ix = tensor(batch, torch.long)
            opt.zero_grad(set_to_none=True)
            pinball_loss(y[ix], predict(ix), levels).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        if name == retain_arm:
            constructor = {"streams": int(features.shape[1]), "history": int(features.shape[2]),
                           "channels": int(features.shape[3]), "horizons": int(h),
                           "patch": 2, "width": 16, "heads": 2, "layers": 1, "adapter_rank": 4,
                           "domains": len(p["domain_mapping"]) if adapted else 0,
                           "aux_channels": 0 if aux is None else int(aux.shape[1]), "fusion": fusion}
            checkpoint = pack_research_weights(model, model_spec={
                "family": "multi_context_return_pilot_v1", "arm": name, "constructor": constructor,
                "representation": mode, "quantile_levels": list(levels),
                **{key: data[key] for key in ("feature_schema", "protocol_sha256") if key in data},
                "domain_mapping": p["domain_mapping"] if adapted else {},
                "instrument_domains": {data["instrument"][i]: data["domain"][i] for i in train},
                "feature_scaling": scaling, "auxiliary_scaling": aux_scaling,
                "target_scaling": {"mean": mean.tolist(), "std": std.tolist()},
                "provenance": data["provenance"], "train_cutoff": train_end, "seed": seed, "steps": steps,
                "training_plan_sha256": hash_mapping({"train_keys": keys(train),
                                                       "update_schedule": [keys(batch) for batch in schedule]}),
            })
        model.eval()
        with torch.no_grad():
            scaled = torch.cat([predict(tensor(test[i:i+32], torch.long)) for i in range(0, len(test), 32)]).cpu().numpy()
        forecasts[name] = scaled.astype(np.float64) * std[None, :, None] + mean[None, :, None]
    reports = {}
    for name, forecast in forecasts.items():
        error = actual[test, :, None] - forecast
        loss = np.maximum(q * error, (q - 1) * error).mean(axis=-1)
        if not np.isfinite(loss).all():
            raise ValueError("nonfinite return loss")
        per_domain = {kind: loss[np.array(data["domain"])[test] == kind].mean(axis=0).tolist()
                      for kind in sorted({data["domain"][i] for i in test})}
        reports[name] = {"quantiles": forecast.tolist(), "pinball_by_origin": loss.tolist(), "mean_by_domain": per_domain}
    report = {"schema_version": 1, "provenance": data["provenance"], "levels": list(levels),
            "cutoffs": [train_end, test_end, score_as_of], "seed": seed, "steps_per_arm": steps,
            "model_parameters": params, "domain_mapping": p["domain_mapping"], "eligible_counts": p["eligible_counts"],
            "sampled_counts": p["sampled_counts"], "train_keys": keys(train), "test_keys": keys(test),
            "update_draw_counts": {symbol: int((np.asarray(data["instrument"])[draws] == symbol).sum())
                                   for symbol in quotas},
            "update_schedule": [keys(batch) for batch in schedule],
            "planned_test_keys": keys(p["planned_test"]), "unscored_test_keys": keys(p["unscored_test"]),
            "label_end": np.asarray(data["label_end"])[test].tolist(), "actual": actual[test].tolist(),
            "feature_scaling": scaling, "auxiliary_scaling": aux_scaling,
            "target_scaling": {"mean": mean.tolist(), "std": std.tolist()},
            "runtime": {"torch": str(torch.__version__), "numpy": np.__version__, "device": device},
            "scores": reports, "selection_claim": False, "promotion_authorized": False}
    if representation_ablation:
        report["representation_diagnostics"] = {"train": quantization_diagnostics(x[train], mask[train]),
                                                "test": quantization_diagnostics(x[test], mask[test])}
    if retain_arm is not None:
        report["research_checkpoint"] = checkpoint
    return report
