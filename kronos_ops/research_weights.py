"""Small research-only weight envelopes. No pickle, execution or release authority."""
from __future__ import annotations

import base64
import binascii
from hashlib import sha256
import json
import re

import torch
from safetensors import SafetensorError
from safetensors.torch import load, save


MAX_WEIGHT_BYTES = 2_000_000
MAX_SPEC_BYTES = 256_000
FIELDS = {"schema_version", "model_spec", "weights_base64", "weights_sha256",
          "research_use_only", "promotion_authorized", "bundle_sha256"}


def _json(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("require finite JSON-compatible model metadata") from exc


def _spec(value):
    if not isinstance(value, dict) or not value or len(_json(value)) > MAX_SPEC_BYTES:
        raise ValueError("require a bounded explicit model specification")
    # Copy through JSON so the envelope is independent of caller mutation.
    return json.loads(_json(value))


def _state(model):
    if not isinstance(model, torch.nn.Module):
        raise ValueError("require an explicitly constructed torch model")
    state = model.state_dict()
    if (not state or any(not isinstance(t, torch.Tensor) or t.dtype != torch.float32 for t in state.values())
            or sum(t.numel()*t.element_size() for t in state.values()) > MAX_WEIGHT_BYTES):
        raise ValueError("research envelope requires bounded float32 state tensors")
    return state


def pack_research_weights(model, *, model_spec):
    """Export exact safetensors bytes and bind the declared model specification."""
    spec = _spec(model_spec)
    state = {k: t.detach().cpu().contiguous().clone() for k, t in _state(model).items()}
    if any(not bool(torch.isfinite(t).all()) for t in state.values()):
        raise ValueError("nonfinite research weights")
    raw = save(state)
    if len(raw) > MAX_WEIGHT_BYTES:
        raise ValueError("safetensors payload exceeds the research budget")
    payload = {"schema_version": 1, "model_spec": spec,
               "weights_base64": base64.b64encode(raw).decode("ascii"),
               "weights_sha256": sha256(raw).hexdigest(), "research_use_only": True,
               "promotion_authorized": False}
    return {**payload, "bundle_sha256": sha256(_json(payload)).hexdigest()}


def restore_research_weights(model, bundle, *, expected_sha256, expected_spec):
    """Restore only after exact bundle/spec, weight bytes and tensor checks.

    The caller constructs the specified architecture. Matching tensor shapes
    alone do not authenticate a model's forward implementation. No optimizer
    or exact-resume state is supplied; this is inference-only research data.
    """
    if (not isinstance(bundle, dict) or set(bundle) != FIELDS
            or type(bundle["schema_version"]) is not int or bundle["schema_version"] != 1
            or bundle["research_use_only"] is not True or bundle["promotion_authorized"] is not False
            or not isinstance(expected_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None
            or bundle["bundle_sha256"] != expected_sha256):
        raise ValueError("invalid research bundle identity or flags")
    spec = _spec(bundle["model_spec"])
    if _json(spec) != _json(_spec(expected_spec)):
        raise ValueError("model specification mismatch")
    encoded = bundle["weights_base64"]
    if not isinstance(encoded, str) or not 0 < len(encoded) <= 4*((MAX_WEIGHT_BYTES+2)//3):
        raise ValueError("invalid or oversized encoded weights")
    payload = {k: v for k, v in bundle.items() if k != "bundle_sha256"}
    if sha256(_json(payload)).hexdigest() != expected_sha256:
        raise ValueError("bundle digest mismatch")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("invalid base64 weights") from exc
    if len(raw) > MAX_WEIGHT_BYTES or sha256(raw).hexdigest() != bundle["weights_sha256"]:
        raise ValueError("weights digest or size mismatch")
    try:
        state = load(raw)
    except SafetensorError as exc:
        raise ValueError("invalid safetensors payload") from exc
    expected = _state(model)
    if (set(state) != set(expected) or any(t.shape != expected[k].shape or t.dtype != expected[k].dtype
            or not bool(torch.isfinite(t).all()) for k, t in state.items())):
        raise ValueError("weight keys, shapes, dtype or finite values do not match")
    model.load_state_dict(state, strict=True)
    return spec
