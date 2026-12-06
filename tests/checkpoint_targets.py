from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kronos_ops.checkpoint_manifest import (
    parse_json_strict,
    validate_checkpoint_manifest,
    validate_checkpoint_verification_receipt,
)
from kronos_ops.local_io import (
    StableDirectorySnapshot,
    read_regular_bytes_nofollow,
    snapshot_directory_nofollow,
)


ROOT = Path(os.path.abspath(Path(__file__).parent.parent))
MANIFEST_PATH = ROOT / "evidence" / "checkpoint-manifest.json"
SNAPSHOT_ENV = "KRONOS_CHECKPOINT_SNAPSHOT"
RECEIPT_ENV = "KRONOS_CHECKPOINT_RECEIPT"
_EXPECTED_MANIFEST_HASH = (
    "88d2d9cb930ae964137e95ef09679634050212155af3ba687535452b311ac5fd"
)
_LOAD_PATHS = frozenset({"config.json", "model.safetensors"})
_MAX_JSON_BYTES = 1024 * 1024
_MAX_SNAPSHOT_FILES_PER_ROLE = 16
_MAX_SNAPSHOT_FILE_BYTES = 128 * 1024 * 1024
_MAX_SNAPSHOT_TOTAL_BYTES = 192 * 1024 * 1024


@dataclass(frozen=True)
class VerifiedCheckpointPayload:
    config: bytes
    weights: bytes


def _read_bytes(
    path: Path,
    *,
    label: str,
    expected_size: int | None = None,
    max_bytes: int | None = None,
) -> bytes:
    try:
        payload = read_regular_bytes_nofollow(
            path, expected_size=expected_size, max_bytes=max_bytes
        )
    except OSError as exc:
        raise ValueError(f"{label} failed stable read: {exc}") from exc
    if payload is None:
        raise ValueError(f"{label} must be a stable singly linked regular file: {path}")
    return payload


def _read_json(path: Path, *, label: str) -> Any:
    payload = _read_bytes(path, label=label, max_bytes=_MAX_JSON_BYTES)
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} must be valid UTF-8") from exc
    return parse_json_strict(text, label=label)


def _snapshot_directory(
    path: Path, *, label: str, max_entries: int
) -> StableDirectorySnapshot:
    try:
        snapshot = snapshot_directory_nofollow(path, max_entries=max_entries)
    except OSError as exc:
        if "directory exceeds entry limit" in str(exc):
            raise ValueError(f"{label} file set mismatch: {exc}") from exc
        raise ValueError(f"{label} failed stable listing: {exc}") from exc
    if snapshot is None:
        raise ValueError(f"{label} must be a stable directory: {path}")
    return snapshot


def _absolute_env_path(name: str) -> Path:
    raw = os.environ.get(name)
    if not raw:
        raise ValueError(f"{name} must name an absolute verified path")
    path = Path(raw)
    if not path.is_absolute():
        raise ValueError(f"{name} must be absolute")
    if Path(os.path.abspath(path)) != path:
        raise ValueError(f"{name} must be lexically canonical")
    return path


def load_checkpoint_manifest() -> dict[str, Any]:
    manifest = validate_checkpoint_manifest(
        _read_json(MANIFEST_PATH, label="checkpoint manifest")
    )
    if manifest["manifest_hash"] != _EXPECTED_MANIFEST_HASH:
        raise ValueError("checkpoint manifest does not match the reviewed identity")
    return manifest


def _validate_snapshot_resource_budget(manifest: dict[str, Any]) -> None:
    total_bytes = 0
    for artifact in manifest["artifacts"]:
        role = artifact["role"]
        files = artifact["files"]
        if len(files) > _MAX_SNAPSHOT_FILES_PER_ROLE:
            raise ValueError(
                f"verified {role} snapshot exceeds file-count limit: "
                f"limit={_MAX_SNAPSHOT_FILES_PER_ROLE} observed={len(files)}"
            )
        for record in files:
            if "/" in record["path"]:
                raise ValueError(f"verified {role} snapshot entries must be flat")
            size_bytes = record["size_bytes"]
            if size_bytes > _MAX_SNAPSHOT_FILE_BYTES:
                raise ValueError(
                    f"verified {role} snapshot entry exceeds byte limit: "
                    f"{record['path']}"
                )
            total_bytes += size_bytes
            if total_bytes > _MAX_SNAPSHOT_TOTAL_BYTES:
                raise ValueError("verified checkpoint snapshot exceeds total byte limit")


def verified_checkpoint_payloads() -> dict[str, VerifiedCheckpointPayload]:
    """Return immutable bytes whose exact hashes were verified in this call."""
    manifest = load_checkpoint_manifest()
    _validate_snapshot_resource_budget(manifest)
    receipt_path = _absolute_env_path(RECEIPT_ENV)
    receipt = validate_checkpoint_verification_receipt(
        _read_json(receipt_path, label="checkpoint verification receipt"),
        manifest,
    )
    snapshot_root = _absolute_env_path(SNAPSHOT_ENV)
    expected_roles = tuple(sorted(item["role"] for item in manifest["artifacts"]))
    root_entries = _snapshot_directory(
        snapshot_root,
        label="verified checkpoint snapshot root",
        max_entries=len(expected_roles),
    )
    if root_entries.entries != expected_roles:
        raise ValueError(
            "verified checkpoint snapshot root set mismatch: "
            f"expected={list(expected_roles)} observed={list(root_entries.entries)}"
        )

    payloads: dict[str, VerifiedCheckpointPayload] = {}
    observations = {item["role"]: item for item in receipt["artifacts"]}
    for artifact in manifest["artifacts"]:
        role = artifact["role"]
        role_directory = snapshot_root / role
        expected_paths = tuple(item["path"] for item in artifact["files"])
        role_entries = _snapshot_directory(
            role_directory,
            label=f"verified {role} snapshot directory",
            max_entries=len(expected_paths),
        )
        if role_entries.entries != expected_paths:
            raise ValueError(
                f"verified {role} snapshot file set mismatch: "
                f"expected={list(expected_paths)} observed={list(role_entries.entries)}"
            )

        load_payloads: dict[str, bytes] = {}
        observed_records = {
            item["path"]: item for item in observations[role]["files"]
        }
        for expected in artifact["files"]:
            relative_path = expected["path"]
            payload = _read_bytes(
                role_directory / relative_path,
                label=f"verified {role} snapshot entry",
                expected_size=expected["size_bytes"],
                max_bytes=_MAX_SNAPSHOT_FILE_BYTES,
            )
            size_bytes = len(payload)
            sha256 = hashlib.sha256(payload).hexdigest()
            if size_bytes != expected["size_bytes"] or sha256 != expected["sha256"]:
                raise ValueError(f"verified {role} snapshot drift: {relative_path}")
            if observed_records[relative_path] != expected:
                raise ValueError(f"receipt file mismatch for {role}:{relative_path}")
            if relative_path in _LOAD_PATHS:
                load_payloads[relative_path] = payload

        if load_payloads.keys() != _LOAD_PATHS:
            raise ValueError(f"verified {role} snapshot lacks required model payloads")
        payloads[role] = VerifiedCheckpointPayload(
            config=load_payloads["config.json"],
            weights=load_payloads["model.safetensors"],
        )
        if (
            _snapshot_directory(
                role_directory,
                label=f"verified {role} snapshot directory",
                max_entries=len(expected_paths),
            )
            != role_entries
        ):
            raise ValueError(f"verified {role} snapshot directory changed during read")

    if (
        _snapshot_directory(
            snapshot_root,
            label="verified checkpoint snapshot root",
            max_entries=len(expected_roles),
        )
        != root_entries
    ):
        raise ValueError("verified checkpoint snapshot root changed during read")
    return payloads


def _load_model_from_payload(
    model_type: type[Any], payload: VerifiedCheckpointPayload, *, role: str
) -> Any:
    from safetensors.torch import load as load_safetensors

    try:
        config_text = payload.config.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"verified {role} config must be valid UTF-8") from exc
    config = parse_json_strict(config_text, label=f"verified {role} config")
    if type(config) is not dict:
        raise ValueError(f"verified {role} config must be a JSON object")

    model = model_type(**config)
    state_dict = load_safetensors(payload.weights)
    expected_state = model.state_dict()
    expected_keys = set(expected_state)
    observed_keys = set(state_dict)
    if observed_keys != expected_keys:
        raise ValueError(
            f"verified {role} state keys mismatch: "
            f"missing={sorted(expected_keys - observed_keys)} "
            f"unexpected={sorted(observed_keys - expected_keys)}"
        )
    for name in sorted(expected_keys):
        expected_tensor = expected_state[name]
        observed_tensor = state_dict[name]
        if observed_tensor.shape != expected_tensor.shape:
            raise ValueError(
                f"verified {role} tensor shape mismatch for {name}: "
                f"expected={tuple(expected_tensor.shape)} "
                f"observed={tuple(observed_tensor.shape)}"
            )
        if observed_tensor.dtype != expected_tensor.dtype:
            raise ValueError(
                f"verified {role} tensor dtype mismatch for {name}: "
                f"expected={expected_tensor.dtype} observed={observed_tensor.dtype}"
            )
    model.load_state_dict(state_dict, strict=True)
    model._hub_mixin_config = dict(config)
    return model


def load_verified_checkpoint_models() -> dict[str, Any]:
    """Construct models only from immutable bytes verified in this call."""
    from model import Kronos, KronosTokenizer

    payloads = verified_checkpoint_payloads()
    expected_roles = {"checkpoint", "tokenizer"}
    if payloads.keys() != expected_roles:
        raise ValueError(
            f"verified checkpoint roles mismatch: expected={sorted(expected_roles)} "
            f"observed={sorted(payloads)}"
        )
    return {
        "checkpoint": _load_model_from_payload(
            Kronos, payloads["checkpoint"], role="checkpoint"
        ),
        "tokenizer": _load_model_from_payload(
            KronosTokenizer, payloads["tokenizer"], role="tokenizer"
        ),
    }
