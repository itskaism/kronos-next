"""Replay a retained V2 return candidate on byte-pinned, label-free inputs."""
from __future__ import annotations

import numpy as np
import torch

from .context_fusion import MAX_CONTEXT_VALUES, MultiContextForecaster
from .context_snapshot import context_keys, decode_context_forecast_snapshot
from .representation_views import MODES, representation_views
from .research_weights import restore_research_weights


def apply_training_scaling(values, observed, scaling):
    """Apply the exact stored train-only transform; never refit on replay rows."""
    x, mask = np.asarray(values), np.asarray(observed)
    if (x.ndim < 2 or not all(x.shape) or x.dtype.kind != "f"
            or mask.shape != x.shape or mask.dtype.kind != "b" or not np.isfinite(x[mask]).all()
            or not isinstance(scaling, dict) or set(scaling) != {"mean", "std", "train_seen"}):
        raise ValueError("invalid replay features or scaling")
    mean, std = (np.asarray(scaling[k], dtype=np.float64) for k in ("mean", "std"))
    count = np.asarray(scaling["train_seen"])
    if (any(a.shape != (x.shape[-1],) for a in (mean, std, count))
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std < 1e-6).any()
            or count.dtype.kind != "i" or (count < 0).any()):
        raise ValueError("invalid training scaling statistics")
    usable = mask & (count > 0)
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = np.where(usable, (np.where(usable, x, mean) - mean) / std, 0.).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise ValueError("scaled context is nonfinite")
    return scaled, usable


def _architecture(spec, x, aux_channels, horizons):
    """Construct only the known small pilot family, not arbitrary metadata classes."""
    mode = spec.get("representation")
    arm = spec.get("arm")
    modes = {f"representation_{m}": m for m in MODES}
    if arm not in ("primary", "mean", "attention", "domain_adapted", *modes) or mode != modes.get(arm):
        raise ValueError("unsupported pilot arm or representation")
    mapping = spec.get("domain_mapping")
    if (not isinstance(mapping, dict) or len(mapping) > 32
            or any(not isinstance(k, str) or not k.strip() or type(v) is not int for k, v in mapping.items())
            or sorted(mapping.values()) != list(range(len(mapping)))
            or bool(mapping) != (arm == "domain_adapted")):
        raise ValueError("invalid pilot domain mapping")
    channels = x.shape[3] * (2 if mode is not None else 1)
    expected = {"streams": x.shape[1], "history": x.shape[2], "channels": channels,
                "horizons": horizons, "patch": 2, "width": 16, "heads": 2, "layers": 1,
                "adapter_rank": 4, "domains": len(mapping), "aux_channels": aux_channels,
                "fusion": arm if arm in ("primary", "mean") else "attention"}
    constructor = spec.get("constructor")
    if (not isinstance(constructor, dict) or constructor != expected
            or any(type(constructor[k]) is not int for k in expected if k != "fusion")
            or spec.get("quantile_levels") != [.1, .5, .9]):
        raise ValueError("input shape or constructor does not match the retained pilot")
    return expected, mapping, mode


def forecast_context_candidate(bundle, *, expected_bundle_sha256, snapshot, expected_snapshot_sha256, device="cpu"):
    """Use the frozen candidate and original scaling without any labels or fitting.

    The caller pins a previously registered bundle digest and input snapshot
    digest. Feature identifiers bind order and declared semantics, not the
    truth of upstream feature availability or data rights.
    """
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("device must be cpu or available cuda; no fallback")
    data, receipt = decode_context_forecast_snapshot(snapshot, expected_sha256=expected_snapshot_sha256)
    spec = bundle.get("model_spec") if isinstance(bundle, dict) else None
    if (not isinstance(spec, dict) or spec.get("family") != "multi_context_return_pilot_v1"
            or spec.get("feature_schema") != data["feature_schema"]
            or type(spec.get("train_cutoff")) is not int):
        raise ValueError("require a schema-bound retained context pilot")
    o, ends = data["origin"], data["label_end"]
    keys = context_keys(data["instrument"], data["domain"], o, ends)
    if (o <= spec["train_cutoff"]).any():
        raise ValueError("forecast origins must follow training cutoff")
    x, mask = data["values"], data["observed"]
    if x.size > MAX_CONTEXT_VALUES:
        raise ValueError("context exceeds replay budget")
    aux_channels = data["auxiliary"].shape[1] if "auxiliary" in data else 0
    constructor, mapping, mode = _architecture(spec, x, aux_channels, ends.shape[1])
    inst_domains = spec.get("instrument_domains")
    if (not isinstance(inst_domains, dict) or not inst_domains or len(inst_domains) > 1024
            or any(not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
                   for k, v in inst_domains.items())
            or (mapping and any(v not in mapping for v in inst_domains.values()))):
        raise ValueError("invalid trained instrument domain mapping")
    if any(inst in inst_domains and inst_domains[inst] != kind for inst, kind in zip(data["instrument"], data["domain"])):
        raise ValueError("trained instrument domain mismatch")
    x, mask = apply_training_scaling(x, mask, spec.get("feature_scaling"))
    if mode is not None:
        x, mask = representation_views(x, mask, mode=mode)
    if not mask[:, 0].any(axis=(1, 2)).all():
        raise ValueError("primary stream must have observed training-supported channels")
    aux, aux_mask = None, None
    if aux_channels:
        aux, aux_mask = apply_training_scaling(data["auxiliary"], data["auxiliary_observed"],
                                               spec.get("auxiliary_scaling"))
    elif spec.get("auxiliary_scaling") is not None:
        raise ValueError("unexpected retained auxiliary scaling")
    target = spec.get("target_scaling")
    if not isinstance(target, dict) or set(target) != {"mean", "std"}:
        raise ValueError("invalid target scaling")
    mean, std = (np.asarray(target[k], dtype=np.float64) for k in ("mean", "std"))
    if (mean.shape != (ends.shape[1],) or std.shape != mean.shape or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or (std < 1e-6).any()):
        raise ValueError("invalid target scaling")
    with torch.random.fork_rng(devices=[]):
        model = MultiContextForecaster(**constructor).float()
    restore_research_weights(model, bundle, expected_sha256=expected_bundle_sha256, expected_spec=spec)
    model = model.to(device).eval()
    ids = np.asarray([mapping.get(kind, -1) for kind in data["domain"]], dtype=np.int64)
    predictions = []
    with torch.no_grad():
        for start in range(0, len(x), 32):
            ix = slice(start, start + 32)
            def tensor(a):
                return torch.as_tensor(a[ix], device=device)
            kw = {} if aux is None else {"auxiliary": tensor(aux), "auxiliary_observed": tensor(aux_mask)}
            result = model.forecast_returns(tensor(x), tensor(mask), tensor(ids), **kw)
            predictions.append(result.cpu().numpy())
    with np.errstate(over="ignore", invalid="ignore"):
        forecast = np.concatenate(predictions).astype(np.float64) * std[None, :, None] + mean[None, :, None]
    if not np.isfinite(forecast).all():
        raise ValueError("nonfinite inverse-scaled quantiles")
    return {"schema_version": 1, "kind": "context_return_forecast", "model_sha256": expected_bundle_sha256,
            "input_snapshot_sha256": receipt["snapshot_sha256"], "feature_schema": data["feature_schema"],
            "keys": keys, "domains": data["domain"], "label_end": ends.tolist(),
            "levels": [.1, .5, .9], "quantiles": forecast.tolist(), "runtime": {"device": device,
            "torch": str(torch.__version__), "numpy": np.__version__},
            "research_use_only": True, "promotion_authorized": False}
