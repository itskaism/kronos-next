"""Deterministic checkpoint and tokenizer manifest verification receipts.

The manifest is tracked evidence. This module validates its exact, fail-closed
shape and compares caller-supplied observations with that evidence. It performs
no I/O and imports only the standard library plus the canonical config hash.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any, Mapping, Sequence

from .config_hash import hash_mapping
from .local_io import parse_json_strict


__all__ = [
    "CHECKPOINT_MANIFEST_SCHEMA_VERSION_ALLOW_LIST",
    "build_checkpoint_verification_receipt",
    "parse_json_strict",
    "recompute_checkpoint_manifest_hash",
    "recompute_checkpoint_verification_hash",
    "validate_checkpoint_manifest",
    "validate_checkpoint_verification_receipt",
]

_SCHEMA_VERSION = 1
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_REPO_ID_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$"
)
_ALLOWED_ROLES = ("checkpoint", "tokenizer")
_MANIFEST_KEYS = frozenset(
    {"schema_version", "host", "artifacts", "policy", "manifest_hash"}
)
_ARTIFACT_KEYS = frozenset(
    {
        "role",
        "repo_id",
        "revision",
        "files",
        "license_evidence",
        "corpus_provenance",
    }
)
_FILE_KEYS = frozenset({"path", "size_bytes", "sha256"})
_LICENSE_KEYS = frozenset(
    {
        "declared_license",
        "declaration_source",
        "evidence_path",
        "evidence_sha256",
        "independent_legal_review",
        "redistribution_authorized",
    }
)
_CORPUS_KEYS = frozenset(
    {
        "description",
        "source_disclosure",
        "window_disclosure",
        "provenance_risk_acknowledged",
        "no_leakage_claim",
    }
)
_POLICY_KEYS = frozenset(
    {
        "research_use_only",
        "checkpoint_promotion_authorized",
        "redistribution_authorized",
        "no_leakage_claim",
        "blocking_reasons",
    }
)
_OBSERVATION_KEYS = frozenset(
    {
        "role",
        "repo_id",
        "requested_revision",
        "resolved_revision",
        "declared_license",
        "files",
    }
)
_RECEIPT_KEYS = frozenset(
    {
        "schema_version",
        "manifest_hash",
        "artifacts",
        "integrity_verified",
        "declared_license_verified",
        "authorization",
        "verification_hash",
    }
)
_AUTHORIZATION_KEYS = frozenset(
    {
        "research_use_only",
        "checkpoint_promotion_authorized",
        "redistribution_authorized",
        "no_leakage_claim",
    }
)

CHECKPOINT_MANIFEST_SCHEMA_VERSION_ALLOW_LIST = frozenset({_SCHEMA_VERSION})


def _ensure_ascii(label: str, value: str) -> str:
    try:
        value.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} must be ASCII-only") from exc
    return value


def _non_empty_ascii(label: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return _ensure_ascii(label, value)


def _exact_keys(label: str, value: Mapping[str, Any], expected: frozenset[str]) -> None:
    missing = sorted(expected - set(value))
    unknown = sorted(set(value) - expected)
    if missing:
        raise ValueError(f"{label} missing required keys: {missing}")
    if unknown:
        raise ValueError(f"{label} has unknown keys: {unknown}")


def _mapping(label: str, value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _strict_bool(label: str, value: Any, *, required: bool) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    if value is not required:
        raise ValueError(f"{label} must be {required}")
    return value


def _hex40(label: str, value: Any) -> str:
    if not isinstance(value, str) or not _HEX40_RE.fullmatch(value):
        raise ValueError(f"{label} must be a 40-char lowercase hex revision")
    return value


def _hex64(label: str, value: Any) -> str:
    if not isinstance(value, str) or not _HEX64_RE.fullmatch(value):
        raise ValueError(f"{label} must be 64-char lowercase hex")
    return value


def _relative_file_path(label: str, value: Any) -> str:
    candidate = _non_empty_ascii(label, value)
    if "\\" in candidate or ":" in candidate:
        raise ValueError(
            f"{label} must use portable POSIX path components"
        )
    if any(ord(character) < 32 or ord(character) == 127 for character in candidate):
        raise ValueError(f"{label} must contain printable ASCII only")
    path = PurePosixPath(candidate)
    if (
        path.is_absolute()
        or candidate in {".", ".."}
        or ".." in path.parts
        or path.as_posix() != candidate
    ):
        raise ValueError(f"{label} must be a canonical contained relative path")
    return candidate


def _validate_file_records(value: Any, *, label: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty list")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(value):
        record = _mapping(f"{label}[{index}]", raw)
        _exact_keys(f"{label}[{index}]", record, _FILE_KEYS)
        path = _relative_file_path(f"{label}[{index}].path", record["path"])
        if path in seen:
            raise ValueError(f"{label} contains duplicate path: {path!r}")
        seen.add(path)
        size = record["size_bytes"]
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"{label}[{index}].size_bytes must be a positive integer")
        digest = _hex64(f"{label}[{index}].sha256", record["sha256"])
        normalized.append({"path": path, "size_bytes": size, "sha256": digest})
    paths = [item["path"] for item in normalized]
    if paths != sorted(paths):
        raise ValueError(f"{label} must be sorted by path")
    return normalized


def _validate_license_evidence(
    value: Any, *, files: Sequence[Mapping[str, Any]], label: str
) -> dict[str, Any]:
    evidence = _mapping(label, value)
    _exact_keys(label, evidence, _LICENSE_KEYS)
    declared = _non_empty_ascii(f"{label}.declared_license", evidence["declared_license"])
    if declared != declared.lower():
        raise ValueError(f"{label}.declared_license must be lowercase")
    source = _non_empty_ascii(f"{label}.declaration_source", evidence["declaration_source"])
    if source != "hugging-face-model-card-front-matter":
        raise ValueError(
            f"{label}.declaration_source must identify model-card front matter"
        )
    evidence_path = _relative_file_path(f"{label}.evidence_path", evidence["evidence_path"])
    if evidence_path != "README.md":
        raise ValueError(f"{label}.evidence_path must be 'README.md'")
    evidence_hash = _hex64(f"{label}.evidence_sha256", evidence["evidence_sha256"])
    file_map = {item["path"]: item for item in files}
    if evidence_path not in file_map:
        raise ValueError(f"{label}.evidence_path must reference a listed file")
    if file_map[evidence_path]["sha256"] != evidence_hash:
        raise ValueError(f"{label}.evidence_sha256 must match the evidence file")
    _strict_bool(
        f"{label}.independent_legal_review",
        evidence["independent_legal_review"],
        required=False,
    )
    _strict_bool(
        f"{label}.redistribution_authorized",
        evidence["redistribution_authorized"],
        required=False,
    )
    return dict(evidence)


def _validate_corpus_provenance(value: Any, *, label: str) -> dict[str, Any]:
    provenance = _mapping(label, value)
    _exact_keys(label, provenance, _CORPUS_KEYS)
    _non_empty_ascii(f"{label}.description", provenance["description"])
    source_disclosure = _non_empty_ascii(
        f"{label}.source_disclosure", provenance["source_disclosure"]
    )
    if source_disclosure not in {"aggregate-only", "not-disclosed"}:
        raise ValueError(f"{label}.source_disclosure is not fail-closed")
    if provenance["window_disclosure"] != "not-disclosed":
        raise ValueError(f"{label}.window_disclosure must be 'not-disclosed'")
    _strict_bool(
        f"{label}.provenance_risk_acknowledged",
        provenance["provenance_risk_acknowledged"],
        required=True,
    )
    _strict_bool(
        f"{label}.no_leakage_claim",
        provenance["no_leakage_claim"],
        required=False,
    )
    return dict(provenance)


def _validate_artifact(value: Any, *, index: int) -> dict[str, Any]:
    label = f"artifacts[{index}]"
    artifact = _mapping(label, value)
    _exact_keys(label, artifact, _ARTIFACT_KEYS)
    role = artifact["role"]
    if role not in _ALLOWED_ROLES:
        raise ValueError(f"{label}.role must be one of {_ALLOWED_ROLES}")
    repo_id = _non_empty_ascii(f"{label}.repo_id", artifact["repo_id"])
    if not _REPO_ID_RE.fullmatch(repo_id):
        raise ValueError(f"{label}.repo_id must be an owner/name identifier")
    revision = _hex40(f"{label}.revision", artifact["revision"])
    files = _validate_file_records(artifact["files"], label=f"{label}.files")
    license_evidence = _validate_license_evidence(
        artifact["license_evidence"], files=files, label=f"{label}.license_evidence"
    )
    corpus_provenance = _validate_corpus_provenance(
        artifact["corpus_provenance"], label=f"{label}.corpus_provenance"
    )
    return {
        "role": role,
        "repo_id": repo_id,
        "revision": revision,
        "files": files,
        "license_evidence": license_evidence,
        "corpus_provenance": corpus_provenance,
    }


def _validate_policy(value: Any) -> dict[str, Any]:
    policy = _mapping("policy", value)
    _exact_keys("policy", policy, _POLICY_KEYS)
    _strict_bool("policy.research_use_only", policy["research_use_only"], required=True)
    _strict_bool(
        "policy.checkpoint_promotion_authorized",
        policy["checkpoint_promotion_authorized"],
        required=False,
    )
    _strict_bool(
        "policy.redistribution_authorized",
        policy["redistribution_authorized"],
        required=False,
    )
    _strict_bool(
        "policy.no_leakage_claim", policy["no_leakage_claim"], required=False
    )
    reasons = policy["blocking_reasons"]
    if not isinstance(reasons, list) or len(reasons) < 2:
        raise ValueError("policy.blocking_reasons must contain at least two reasons")
    normalized_reasons = [
        _non_empty_ascii(f"policy.blocking_reasons[{index}]", reason)
        for index, reason in enumerate(reasons)
    ]
    if len(set(normalized_reasons)) != len(normalized_reasons):
        raise ValueError("policy.blocking_reasons must be unique")
    return {
        "research_use_only": True,
        "checkpoint_promotion_authorized": False,
        "redistribution_authorized": False,
        "no_leakage_claim": False,
        "blocking_reasons": normalized_reasons,
    }


def recompute_checkpoint_manifest_hash(payload: Mapping[str, Any]) -> str:
    if not isinstance(payload, Mapping):
        raise ValueError("checkpoint manifest must be a mapping")
    body = {key: value for key, value in payload.items() if key != "manifest_hash"}
    return hash_mapping(body)


def validate_checkpoint_manifest(payload: Mapping[str, Any]) -> dict[str, Any]:
    manifest = _mapping("checkpoint manifest", payload)
    _exact_keys("checkpoint manifest", manifest, _MANIFEST_KEYS)
    stored_hash = manifest["manifest_hash"]
    _hex64("manifest_hash", stored_hash)
    expected_hash = recompute_checkpoint_manifest_hash(manifest)
    if stored_hash != expected_hash:
        raise ValueError("manifest_hash mismatch with recomputed checkpoint manifest hash")
    schema_version = manifest["schema_version"]
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise ValueError("schema_version must be an integer")
    if schema_version not in CHECKPOINT_MANIFEST_SCHEMA_VERSION_ALLOW_LIST:
        raise ValueError("schema_version is not supported")
    if manifest["host"] != "huggingface.co":
        raise ValueError("host must be 'huggingface.co'")
    raw_artifacts = manifest["artifacts"]
    if not isinstance(raw_artifacts, list) or len(raw_artifacts) != len(_ALLOWED_ROLES):
        raise ValueError("artifacts must contain exactly checkpoint and tokenizer entries")
    artifacts = [
        _validate_artifact(artifact, index=index)
        for index, artifact in enumerate(raw_artifacts)
    ]
    roles = [artifact["role"] for artifact in artifacts]
    if roles != list(_ALLOWED_ROLES):
        raise ValueError(f"artifacts must be ordered as {list(_ALLOWED_ROLES)}")
    policy = _validate_policy(manifest["policy"])
    return {
        "schema_version": _SCHEMA_VERSION,
        "host": "huggingface.co",
        "artifacts": artifacts,
        "policy": policy,
        "manifest_hash": stored_hash,
    }


def _validate_observation(value: Any, *, index: int) -> dict[str, Any]:
    label = f"observations[{index}]"
    observation = _mapping(label, value)
    _exact_keys(label, observation, _OBSERVATION_KEYS)
    role = observation["role"]
    if role not in _ALLOWED_ROLES:
        raise ValueError(f"{label}.role must be one of {_ALLOWED_ROLES}")
    repo_id = _non_empty_ascii(f"{label}.repo_id", observation["repo_id"])
    if not _REPO_ID_RE.fullmatch(repo_id):
        raise ValueError(f"{label}.repo_id must be an owner/name identifier")
    requested = _hex40(
        f"{label}.requested_revision", observation["requested_revision"]
    )
    resolved = _hex40(f"{label}.resolved_revision", observation["resolved_revision"])
    declared_license = _non_empty_ascii(
        f"{label}.declared_license", observation["declared_license"]
    )
    if declared_license != declared_license.lower():
        raise ValueError(f"{label}.declared_license must be lowercase")
    files = _validate_file_records(observation["files"], label=f"{label}.files")
    return {
        "role": role,
        "repo_id": repo_id,
        "requested_revision": requested,
        "resolved_revision": resolved,
        "declared_license": declared_license,
        "files": files,
    }


def _compare_observation(
    artifact: Mapping[str, Any], observation: Mapping[str, Any]
) -> None:
    role = artifact["role"]
    if observation["role"] != role:
        raise ValueError(f"observed role mismatch for {role}")
    if observation["repo_id"] != artifact["repo_id"]:
        raise ValueError(f"observed repo id mismatch for {role}")
    if observation["requested_revision"] != artifact["revision"]:
        raise ValueError(f"requested revision mismatch for {role}")
    if observation["resolved_revision"] != artifact["revision"]:
        raise ValueError(f"resolved revision mismatch for {role}")
    if observation["declared_license"] != artifact["license_evidence"]["declared_license"]:
        raise ValueError(f"declared license mismatch for {role}")
    expected_files = artifact["files"]
    observed_files = observation["files"]
    expected_paths = [item["path"] for item in expected_files]
    observed_paths = [item["path"] for item in observed_files]
    if observed_paths != expected_paths:
        raise ValueError(f"observed file set mismatch for {role}")
    for expected, observed in zip(expected_files, observed_files, strict=True):
        if observed["size_bytes"] != expected["size_bytes"]:
            raise ValueError(f"observed file size mismatch for {role}:{expected['path']}")
        if observed["sha256"] != expected["sha256"]:
            raise ValueError(f"observed file hash mismatch for {role}:{expected['path']}")


def recompute_checkpoint_verification_hash(payload: Mapping[str, Any]) -> str:
    if not isinstance(payload, Mapping):
        raise ValueError("checkpoint verification receipt must be a mapping")
    body = {key: value for key, value in payload.items() if key != "verification_hash"}
    return hash_mapping(body)


def build_checkpoint_verification_receipt(
    manifest: Mapping[str, Any], observations: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    validated_manifest = validate_checkpoint_manifest(manifest)
    if isinstance(observations, (str, bytes)) or not isinstance(observations, Sequence):
        raise ValueError("observations must be a sequence")
    if len(observations) != len(validated_manifest["artifacts"]):
        raise ValueError("observations must contain checkpoint and tokenizer entries")
    normalized = [
        _validate_observation(observation, index=index)
        for index, observation in enumerate(observations)
    ]
    roles = [observation["role"] for observation in normalized]
    if roles != list(_ALLOWED_ROLES):
        raise ValueError(f"observations must be ordered as {list(_ALLOWED_ROLES)}")
    for artifact, observation in zip(
        validated_manifest["artifacts"], normalized, strict=True
    ):
        _compare_observation(artifact, observation)
    policy = validated_manifest["policy"]
    receipt: dict[str, Any] = {
        "schema_version": _SCHEMA_VERSION,
        "manifest_hash": validated_manifest["manifest_hash"],
        "artifacts": normalized,
        "integrity_verified": True,
        "declared_license_verified": True,
        "authorization": {
            "checkpoint_promotion_authorized": policy[
                "checkpoint_promotion_authorized"
            ],
            "no_leakage_claim": policy["no_leakage_claim"],
            "redistribution_authorized": policy["redistribution_authorized"],
            "research_use_only": policy["research_use_only"],
        },
    }
    receipt["verification_hash"] = recompute_checkpoint_verification_hash(receipt)
    return receipt


def validate_checkpoint_verification_receipt(
    payload: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    validated_manifest = validate_checkpoint_manifest(manifest)
    receipt = _mapping("checkpoint verification receipt", payload)
    _exact_keys("checkpoint verification receipt", receipt, _RECEIPT_KEYS)
    stored_hash = receipt["verification_hash"]
    _hex64("verification_hash", stored_hash)
    expected_hash = recompute_checkpoint_verification_hash(receipt)
    if stored_hash != expected_hash:
        raise ValueError("verification_hash mismatch with recomputed receipt hash")
    schema_version = receipt["schema_version"]
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise ValueError("schema_version must be an integer")
    if schema_version != _SCHEMA_VERSION:
        raise ValueError("schema_version is not supported")
    _hex64("manifest_hash", receipt["manifest_hash"])
    if receipt["manifest_hash"] != validated_manifest["manifest_hash"]:
        raise ValueError("receipt manifest_hash does not match tracked manifest")
    artifacts = receipt["artifacts"]
    if not isinstance(artifacts, list) or len(artifacts) != len(_ALLOWED_ROLES):
        raise ValueError("artifacts must contain checkpoint and tokenizer observations")
    normalized = [
        _validate_observation(observation, index=index)
        for index, observation in enumerate(artifacts)
    ]
    if [item["role"] for item in normalized] != list(_ALLOWED_ROLES):
        raise ValueError(f"artifacts must be ordered as {list(_ALLOWED_ROLES)}")
    for artifact, observation in zip(
        validated_manifest["artifacts"], normalized, strict=True
    ):
        _compare_observation(artifact, observation)
    _strict_bool("integrity_verified", receipt["integrity_verified"], required=True)
    _strict_bool(
        "declared_license_verified",
        receipt["declared_license_verified"],
        required=True,
    )
    authorization = _mapping("authorization", receipt["authorization"])
    _exact_keys("authorization", authorization, _AUTHORIZATION_KEYS)
    _strict_bool(
        "authorization.research_use_only",
        authorization["research_use_only"],
        required=True,
    )
    for key in (
        "checkpoint_promotion_authorized",
        "redistribution_authorized",
        "no_leakage_claim",
    ):
        _strict_bool(f"authorization.{key}", authorization[key], required=False)
    expected_authorization = {
        "checkpoint_promotion_authorized": validated_manifest["policy"][
            "checkpoint_promotion_authorized"
        ],
        "no_leakage_claim": validated_manifest["policy"]["no_leakage_claim"],
        "redistribution_authorized": validated_manifest["policy"][
            "redistribution_authorized"
        ],
        "research_use_only": validated_manifest["policy"]["research_use_only"],
    }
    if dict(authorization) != expected_authorization:
        raise ValueError("receipt authorization does not match tracked manifest policy")
    return {
        "schema_version": _SCHEMA_VERSION,
        "manifest_hash": receipt["manifest_hash"],
        "artifacts": normalized,
        "integrity_verified": True,
        "declared_license_verified": True,
        "authorization": dict(authorization),
        "verification_hash": stored_hash,
    }
