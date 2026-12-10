"""Content-addressed corpus manifests; storage and source validation are separate.

All provenance and rights claims remain declarations. Hashing bytes does not
prove that a dataset is point-in-time, authorized, complete or correctly parsed.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import re

from .local_io import parse_json_strict


LAYERS = ("bronze", "silver", "gold")
MAX_MANIFEST_BYTES = 1_000_000
MAX_SHARDS = 2048
FIELDS = {"id", "layer", "format", "sha256", "size_bytes", "instrument", "domain", "timeframe",
          "source", "rights_reference", "kind", "availability_basis", "captured_at", "parents"}


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("require lowercase SHA-256 digest")
    return value


def _name(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 512:
        raise ValueError("require bounded nonempty metadata text")
    return value


def _id(value):
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value) is None:
        raise ValueError("shard IDs must be bounded logical identifiers, not paths")
    return value


@dataclass(frozen=True)
class CorpusShard:
    id: str
    layer: str
    format: str
    sha256: str
    size_bytes: int
    instrument: str
    domain: str
    timeframe: str
    source: str
    rights_reference: str
    kind: str
    availability_basis: str
    captured_at: int
    parents: tuple[str, ...]


@dataclass(frozen=True)
class CorpusManifest:
    sha256: str
    shards: tuple[CorpusShard, ...]


def decode_corpus_manifest(raw, *, expected_sha256):
    """Bind exact manifest bytes, validate identities and adjacent-layer lineage.

    A derived artifact cannot upgrade synthetic/assumed availability to observed
    or silently change the declared source kind. This validates declarations,
    not source semantics. Captured_at is a UTC epoch-second snapshot clock.
    """
    _digest(expected_sha256)
    if (not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_MANIFEST_BYTES
            or sha256(raw).hexdigest() != expected_sha256):
        raise ValueError("manifest size or digest mismatch")
    obj = parse_json_strict(raw.decode("utf-8"), label="research corpus manifest")
    if (not isinstance(obj, dict) or set(obj) != {"schema_version", "shards"}
            or type(obj["schema_version"]) is not int or obj["schema_version"] != 1
            or not isinstance(obj["shards"], list) or not 1 <= len(obj["shards"]) <= MAX_SHARDS):
        raise ValueError("unsupported corpus manifest schema")
    shards, by_id, digests = [], {}, set()
    for row in obj["shards"]:
        if not isinstance(row, dict) or set(row) != FIELDS:
            raise ValueError("invalid shard fields")
        ident = _id(row["id"])
        digest = _digest(row["sha256"])
        if ident in by_id or digest in digests:
            raise ValueError("duplicate shard identity or exact payload")
        for key in ("instrument", "domain", "timeframe", "source", "rights_reference"):
            _name(row[key])
        if (row["layer"] not in LAYERS or row["format"] not in ("csv", "json", "parquet", "arrow")
                or row["kind"] not in ("market", "synthetic")
                or row["availability_basis"] not in ("observed", "assumed", "synthetic")
                or (row["kind"] == "synthetic") != (row["availability_basis"] == "synthetic")
                or type(row["size_bytes"]) is not int or not 0 < row["size_bytes"] < 2**63
                or type(row["captured_at"]) is not int or not 0 <= row["captured_at"] < 2**63):
            raise ValueError("invalid layer, format, availability, clock or byte count")
        parents = row["parents"]
        if not isinstance(parents, list):
            raise ValueError("parents must be a list of logical shard IDs")
        for parent in parents:
            _id(parent)
        if len(set(parents)) != len(parents) or (row["layer"] == "bronze") != (not parents):
            raise ValueError("invalid or duplicate lineage parents")
        shard = CorpusShard(**{**row, "parents": tuple(parents)})
        shards.append(shard)
        by_id[ident] = shard
        digests.add(digest)
    for shard in shards:
        for parent_id in shard.parents:
            parent = by_id.get(parent_id)
            if (parent is None or LAYERS.index(parent.layer) != LAYERS.index(shard.layer) - 1
                    or parent.kind != shard.kind or parent.captured_at > shard.captured_at
                    or (shard.availability_basis == "observed" and parent.availability_basis != "observed")):
                raise ValueError("invalid lineage or upgraded availability")
    return CorpusManifest(expected_sha256, tuple(shards))


def verify_corpus_shard(manifest, shard_id, payload):
    """Verify one shard's exact bytes; no bulk corpus load or format parsing."""
    if not isinstance(manifest, CorpusManifest) or not isinstance(payload, bytes):
        raise ValueError("require a decoded manifest and exact shard bytes")
    matches = [s for s in manifest.shards if s.id == shard_id]
    if len(matches) != 1:
        raise ValueError("unknown or ambiguous shard ID")
    shard = matches[0]
    if len(payload) != shard.size_bytes or sha256(payload).hexdigest() != shard.sha256:
        raise ValueError("shard size or digest mismatch")
    return {"manifest_sha256": manifest.sha256, "shard_id": shard.id, "sha256": shard.sha256,
            "size_bytes": shard.size_bytes, "layer": shard.layer, "kind": shard.kind,
            "availability_basis": shard.availability_basis, "rights_verified": False,
            "semantics_verified": False}
