"""Bounded JSON input snapshots for the research-only context pilot."""
from __future__ import annotations

import hashlib
import re

import numpy as np

from .local_io import parse_json_strict


SNAPSHOT_LIMIT = 32 * 1024 * 1024
PROTOCOL_LIMIT = 65536
MAX_VALUES = 4_000_000


def _decode(raw, expected, limit):
    if (not isinstance(raw, bytes) or not 0 < len(raw) <= limit
            or not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None):
        raise ValueError("require bounded bytes and a lowercase SHA-256 digest")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected:
        raise ValueError("snapshot or protocol SHA-256 mismatch")
    obj = parse_json_strict(raw.decode("utf-8"), label="context research artifact")
    if not isinstance(obj, dict):
        raise ValueError("artifact must be a JSON object")
    return obj, digest


def _names(value, count=None, *, unique=False):
    if (not isinstance(value, list) or (count is not None and len(value) != count)
            or any(not isinstance(v, str) or not v.strip() for v in value)
            or (unique and len(set(value)) != len(value))):
        raise ValueError("invalid ordered identifiers")
    return value.copy()


def _array(value, kind):
    obj = np.asarray(value, dtype=object)
    if not 0 < obj.size <= MAX_VALUES or obj.ndim == 0:
        raise ValueError("invalid or oversized array")
    if kind == "clock":
        if any(type(v) is not int or not -2**63 <= v < 2**63 for v in obj.flat):
            raise ValueError("clocks require signed 64-bit UTC epoch seconds")
        return obj.astype(np.int64)
    if kind == "mask":
        if any(type(v) is not bool for v in obj.flat):
            raise ValueError("masks require JSON booleans")
        return obj.astype(bool)
    if any(v is not None and type(v) not in (int, float) for v in obj.flat):
        raise ValueError("values require JSON numbers or null")
    try:
        x = obj.astype(np.float64)
    except (OverflowError, TypeError) as exc:
        raise ValueError("numeric values cannot be represented") from exc
    if np.isinf(x).any():
        raise ValueError("numeric overflow")
    return x


def decode_context_snapshot(raw, *, expected_sha256):
    """Return arrays and a byte-bound receipt; source/rights remain declarations.

    Null means missing. Missing features must have false observed masks;
    missing labels remain NaN until the pilot's selected-target validation.
    """
    return _decode_snapshot(raw, expected_sha256, labelled=True)


def decode_context_forecast_snapshot(raw, *, expected_sha256):
    """Decode prepared inputs and planned target clocks, never target values."""
    return _decode_snapshot(raw, expected_sha256, labelled=False)


def _decode_snapshot(raw, expected_sha256, *, labelled):
    obj, digest = _decode(raw, expected_sha256, SNAPSHOT_LIMIT)
    if set(obj) != {"schema_version", "metadata", "rows"} or type(obj["schema_version"]) is not int or obj["schema_version"] != 1:
        raise ValueError("unsupported context snapshot schema")
    meta, rows = obj["metadata"], obj["rows"]
    required = {"kind", "source", "rights_reference", "source_manifest_sha256", "stream_ids",
                "feature_names", "horizon_ids", "auxiliary_names"}
    if not isinstance(meta, dict) or set(meta) != required or meta["kind"] not in ("market", "synthetic"):
        raise ValueError("invalid snapshot metadata")
    for key in ("source", "rights_reference"):
        if not isinstance(meta[key], str) or not meta[key].strip():
            raise ValueError("require source and rights declarations")
    if not isinstance(meta["source_manifest_sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", meta["source_manifest_sha256"]) is None:
        raise ValueError("require declared source manifest digest")
    keys = {"instrument", "domain", "origin", "label_end", "values", "observed"}
    if labelled:
        keys |= {"label_ready", "return_target"}
    if not isinstance(rows, dict) or set(rows) not in (keys, keys | {"auxiliary", "auxiliary_observed"}):
        raise ValueError("invalid context row schema")
    d = {k: _array(rows[k], "clock") for k in ("origin", "label_end")}
    d["values"] = _array(rows["values"], "numeric")
    if labelled:
        d["label_ready"] = _array(rows["label_ready"], "clock")
        d["return_target"] = _array(rows["return_target"], "numeric")
    d["observed"] = _array(rows["observed"], "mask")
    x, mask, origin = d["values"], d["observed"], d["origin"]
    if (origin.ndim != 1 or not 1 <= len(origin) <= 10000 or x.ndim != 4 or x.shape[0] != len(origin)
            or not all(x.shape) or mask.shape != x.shape or not np.isfinite(x[mask]).all()
            or d["label_end"].ndim != 2 or d["label_end"].shape[0] != len(origin)
            or (labelled and (d["label_ready"].shape != d["label_end"].shape
                              or d["return_target"].shape != d["label_end"].shape))):
        raise ValueError("misaligned context, observed values or target arrays")
    d["instrument"] = _names(rows["instrument"], len(origin))
    d["domain"] = _names(rows["domain"], len(origin))
    for key, count in (("stream_ids", x.shape[1]), ("feature_names", x.shape[3]),
                       ("horizon_ids", d["label_end"].shape[1])):
        _names(meta[key], count, unique=True)
    if "auxiliary" in rows:
        aux, seen = _array(rows["auxiliary"], "numeric"), _array(rows["auxiliary_observed"], "mask")
        if (aux.ndim != 2 or aux.shape[0] != len(origin) or aux.shape != seen.shape
                or not np.isfinite(aux[seen]).all() or not 1 <= aux.shape[1] <= 256):
            raise ValueError("misaligned auxiliary features")
        _names(meta["auxiliary_names"], aux.shape[1], unique=True)
        d.update(auxiliary=aux, auxiliary_observed=seen)
    else:
        _names(meta["auxiliary_names"], 0, unique=True)
    d["feature_schema"] = {"kind": meta["kind"], **{key: meta[key].copy() for key in
                           ("stream_ids", "feature_names", "horizon_ids", "auxiliary_names")}}
    d["provenance"] = f"sha256:{digest}"
    return d, {"snapshot_sha256": digest, "metadata": meta, "rights_verified": False}


def context_keys(instrument, domain, origin, label_end):
    """Validate per-instrument order and the planned horizon clocks."""
    if (origin.ndim != 1 or origin.dtype.kind != "i" or not 1 <= len(origin) <= 10000
            or label_end.ndim != 2 or label_end.shape[0] != len(origin)
            or not 1 <= label_end.shape[1] <= 128 or label_end.dtype.kind != "i"
            or (label_end <= origin[:, None]).any() or (label_end[:, 1:] <= label_end[:, :-1]).any()
            or len(instrument) != len(origin) or len(domain) != len(origin)):
        raise ValueError("invalid planned decision or target clocks")
    last, kinds, keys = {}, {}, []
    for symbol, kind, stamp in zip(instrument, domain, origin):
        if any(not isinstance(v, str) or not v.strip() for v in (symbol, kind)):
            raise ValueError("invalid instrument or domain identity")
        if symbol in last and (stamp <= last[symbol] or kind != kinds[symbol]):
            raise ValueError("instrument origins must be ordered and domain stable")
        last[symbol], kinds[symbol] = stamp, kind
        keys.append([symbol, int(stamp)])
    return keys


def decode_context_protocol(raw, *, expected_sha256):
    """Bind the complete explicit runner arguments without defaults or eval."""
    obj, digest = _decode(raw, expected_sha256, PROTOCOL_LIMIT)
    required = {"train_end", "test_end", "score_as_of", "quotas", "holdout_domains", "holdout_instruments",
                "seed", "steps", "device"}
    optional = {"representation_ablation", "retain_arm"}
    if not required <= set(obj) <= required | optional or obj["device"] not in ("cpu", "cuda"):
        raise ValueError("protocol must specify every required runner argument")
    if "representation_ablation" in obj and type(obj["representation_ablation"]) is not bool:
        raise ValueError("representation_ablation must be boolean")
    if "retain_arm" in obj and (not isinstance(obj["retain_arm"], str) or not obj["retain_arm"]):
        raise ValueError("retain_arm must name a predeclared neural arm")
    for key in ("holdout_domains", "holdout_instruments"):
        obj[key] = tuple(_names(obj[key], unique=True))
    if any(type(obj[key]) is not int for key in ("train_end", "test_end", "score_as_of", "seed", "steps")):
        raise ValueError("cutoffs, seed and steps require JSON integers")
    if (not isinstance(obj["quotas"], dict) or not obj["quotas"]
            or any(not key.strip() or type(v) is not int or v < 1 for key, v in obj["quotas"].items())):
        raise ValueError("require positive integer quotas")
    return obj, digest
