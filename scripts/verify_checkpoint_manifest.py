#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import threading
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

import yaml

from kronos_ops.checkpoint_manifest import (
    build_checkpoint_verification_receipt,
    parse_json_strict,
    validate_checkpoint_manifest,
)
from kronos_ops.local_io import (
    atomic_create_text,
    release_created_files,
    serialize_json_strict,
)


_CANONICAL_HUB_ENDPOINT = "https://huggingface.co"
_HUB_ENVIRONMENT_LOCK = threading.RLock()


@contextmanager
def _without_ssl_keylog() -> Iterator[None]:
    with _HUB_ENVIRONMENT_LOCK:
        previous = os.environ.pop("SSLKEYLOGFILE", None)
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("SSLKEYLOGFILE", None)
            else:
                os.environ["SSLKEYLOGFILE"] = previous


def _environment_isolated_hub_session() -> Any:
    with _without_ssl_keylog():
        import requests

        session = requests.Session()
        session.trust_env = False
        return session


def _environment_isolated_hub_download(
    *, _download: Callable[..., str], **kwargs: Any
) -> str:
    with _without_ssl_keylog():
        import huggingface_hub.constants as hub_constants

        previous_disable_xet = os.environ.get("HF_HUB_DISABLE_XET")
        previous_hf_transfer = hub_constants.HF_HUB_ENABLE_HF_TRANSFER
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        hub_constants.HF_HUB_ENABLE_HF_TRANSFER = False
        try:
            return _download(**kwargs)
        finally:
            hub_constants.HF_HUB_ENABLE_HF_TRANSFER = previous_hf_transfer
            if previous_disable_xet is None:
                os.environ.pop("HF_HUB_DISABLE_XET", None)
            else:
                os.environ["HF_HUB_DISABLE_XET"] = previous_disable_xet


def _canonical_hub_clients() -> tuple[Any, Callable[..., str]]:
    with _without_ssl_keylog():
        from huggingface_hub import HfApi, configure_http_backend, hf_hub_download

        configure_http_backend(backend_factory=_environment_isolated_hub_session)
        api = HfApi(endpoint=_CANONICAL_HUB_ENDPOINT, token=False)
        downloader = partial(
            _environment_isolated_hub_download,
            _download=hf_hub_download,
            endpoint=_CANONICAL_HUB_ENDPOINT,
            token=False,
        )
    return api, downloader


def _new_snapshot_root(path: Path) -> Path:
    absolute = Path(os.path.abspath(path))
    parent = absolute.parent.resolve(strict=True)
    if parent != absolute.parent:
        raise ValueError("snapshot directory parent must not contain symlinks")
    if absolute.exists() or absolute.is_symlink():
        raise FileExistsError(f"snapshot directory already exists: {absolute}")
    absolute.mkdir(mode=0o700)
    return absolute


def _snapshot_and_fingerprint(
    source: Path,
    destination: Path,
    *,
    capture_bytes: bool = False,
) -> tuple[int, str, bytes | None]:
    if not source.is_file():
        raise ValueError(f"downloaded Hub path must be a file: {source}")
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"snapshot target already exists: {destination}")

    digest = hashlib.sha256()
    size_bytes = 0
    captured = bytearray() if capture_bytes else None
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with source.open("rb") as source_handle, os.fdopen(
            file_descriptor, "wb"
        ) as destination_handle:
            for chunk in iter(lambda: source_handle.read(1024 * 1024), b""):
                size_bytes += len(chunk)
                digest.update(chunk)
                destination_handle.write(chunk)
                if captured is not None:
                    captured.extend(chunk)
            destination_handle.flush()
            os.fsync(destination_handle.fileno())
        os.replace(temporary_path, destination)
        destination.chmod(0o400)
    except BaseException:
        try:
            os.close(file_descriptor)
        except OSError:
            pass
        temporary_path.unlink(missing_ok=True)
        raise

    payload = bytes(captured) if captured is not None else None
    return size_bytes, digest.hexdigest(), payload


def _declared_license(card_data: Any) -> str:
    if isinstance(card_data, Mapping):
        value = card_data.get("license")
    elif hasattr(card_data, "to_dict"):
        value = card_data.to_dict().get("license")
    else:
        value = getattr(card_data, "license", None)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("model card does not declare a license")
    return value.strip().lower()


def _sibling_name(sibling: Any) -> str:
    if isinstance(sibling, Mapping):
        value = sibling.get("rfilename") or sibling.get("path")
    else:
        value = getattr(sibling, "rfilename", None)
    if not isinstance(value, str) or not value:
        raise ValueError("Hub metadata contains a sibling without a path")
    return value


def _reject_ambiguous_yaml_mappings(
    node: yaml.Node | None,
    *,
    active: set[int] | None = None,
    visited: set[int] | None = None,
) -> None:
    if node is None:
        return
    if active is None:
        active = set()
    if visited is None:
        visited = set()
    node_id = id(node)
    if node_id in active:
        raise ValueError("model card evidence must not use recursive YAML aliases")
    if node_id in visited:
        raise ValueError("model card evidence must not use YAML aliases")

    active.add(node_id)
    try:
        if isinstance(node, yaml.MappingNode):
            seen: set[str] = set()
            for key_node, value_node in node.value:
                if not isinstance(key_node, yaml.ScalarNode):
                    raise ValueError("model card YAML mapping keys must be scalars")
                key = key_node.value
                if key == "<<" or key_node.tag == "tag:yaml.org,2002:merge":
                    raise ValueError(
                        "model card evidence must not use YAML merge keys"
                    )
                if key in seen:
                    raise ValueError(f"duplicate YAML key: {key}")
                seen.add(key)
                _reject_ambiguous_yaml_mappings(
                    key_node,
                    active=active,
                    visited=visited,
                )
                _reject_ambiguous_yaml_mappings(
                    value_node,
                    active=active,
                    visited=visited,
                )
        elif isinstance(node, yaml.SequenceNode):
            for item in node.value:
                _reject_ambiguous_yaml_mappings(
                    item,
                    active=active,
                    visited=visited,
                )
    finally:
        active.remove(node_id)
        visited.add(node_id)


def _front_matter_declared_license(payload: bytes) -> str:
    try:
        lines = payload.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError("model card evidence must be valid UTF-8") from exc
    if not lines or lines[0] != "---":
        raise ValueError("model card evidence is missing YAML front matter")
    closing_index = next(
        (
            index
            for index, line in enumerate(lines[1:], start=1)
            if line in {"---", "..."}
        ),
        None,
    )
    if closing_index is None:
        raise ValueError("model card evidence has unterminated YAML front matter")
    front_matter_text = "\n".join(lines[1:closing_index])
    try:
        parsed_node = yaml.compose(front_matter_text, Loader=yaml.SafeLoader)
        _reject_ambiguous_yaml_mappings(parsed_node)
        front_matter = yaml.safe_load(front_matter_text)
    except RecursionError as exc:
        raise ValueError(
            "model card evidence has recursive YAML aliases or excessive nesting"
        ) from exc
    except yaml.YAMLError as exc:
        raise ValueError("model card evidence has invalid YAML front matter") from exc
    return _declared_license(front_matter)


def collect_huggingface_observations(
    manifest: Mapping[str, Any],
    *,
    api: Any,
    downloader: Callable[..., str],
    snapshot_root: Path,
) -> list[dict[str, Any]]:
    validated = validate_checkpoint_manifest(manifest)
    snapshot_root = _new_snapshot_root(snapshot_root)
    observations: list[dict[str, Any]] = []
    for artifact in validated["artifacts"]:
        repo_id = artifact["repo_id"]
        revision = artifact["revision"]
        with _without_ssl_keylog():
            info = api.model_info(repo_id, revision=revision, files_metadata=True)
        resolved_revision = getattr(info, "sha", None)
        if resolved_revision != revision:
            raise ValueError(
                f"resolved revision mismatch for {artifact['role']}: "
                f"expected={revision} observed={resolved_revision}"
            )

        expected_paths = [item["path"] for item in artifact["files"]]
        observed_paths = sorted(_sibling_name(item) for item in info.siblings)
        if observed_paths != expected_paths:
            raise ValueError(
                f"remote file set mismatch for {artifact['role']}: "
                f"expected={expected_paths} observed={observed_paths}"
            )

        declared_license = _declared_license(info.card_data)
        expected_license = artifact["license_evidence"]["declared_license"]
        if declared_license != expected_license:
            raise ValueError(
                f"declared license mismatch for {artifact['role']}: "
                f"expected={expected_license} observed={declared_license}"
            )

        observed_files: list[dict[str, Any]] = []
        evidence_path = artifact["license_evidence"]["evidence_path"]
        evidence_license: str | None = None
        for expected_file in artifact["files"]:
            with _without_ssl_keylog():
                local_path = Path(
                    downloader(
                        repo_id=repo_id,
                        filename=expected_file["path"],
                        revision=revision,
                    )
                )
            is_evidence = expected_file["path"] == evidence_path
            snapshot_path = snapshot_root / artifact["role"] / expected_file["path"]
            size_bytes, sha256, evidence_bytes = _snapshot_and_fingerprint(
                local_path, snapshot_path, capture_bytes=is_evidence
            )
            observed_files.append(
                {
                    "path": expected_file["path"],
                    "size_bytes": size_bytes,
                    "sha256": sha256,
                }
            )
            if size_bytes != expected_file["size_bytes"]:
                raise ValueError(
                    f"observed file size mismatch for {artifact['role']}:"
                    f"{expected_file['path']}"
                )
            if sha256 != expected_file["sha256"]:
                raise ValueError(
                    f"observed file hash mismatch for {artifact['role']}:"
                    f"{expected_file['path']}"
                )
            if is_evidence:
                if evidence_bytes is None:
                    raise RuntimeError("model card evidence bytes were not captured")
                evidence_license = _front_matter_declared_license(evidence_bytes)

        if evidence_license != expected_license:
            raise ValueError(
                f"model card front matter license mismatch for {artifact['role']}: "
                f"expected={expected_license} observed={evidence_license}"
            )

        observations.append(
            {
                "role": artifact["role"],
                "repo_id": repo_id,
                "requested_revision": revision,
                "resolved_revision": resolved_revision,
                "declared_license": declared_license,
                "files": observed_files,
            }
        )
    return observations


def verify_huggingface_checkpoint_manifest(
    manifest: Mapping[str, Any],
    *,
    api: Any,
    downloader: Callable[..., str],
    snapshot_root: Path,
) -> dict[str, Any]:
    observations = collect_huggingface_observations(
        manifest,
        api=api,
        downloader=downloader,
        snapshot_root=snapshot_root,
    )
    return build_checkpoint_verification_receipt(manifest, observations)


def write_checkpoint_verification_receipt(
    receipt: Mapping[str, Any], output_path: Path
) -> None:
    text = serialize_json_strict(
        dict(receipt),
        label="checkpoint verification receipt",
        indent=2,
        sort_keys=True,
    ) + "\n"
    absolute = Path(os.path.abspath(output_path))
    parent = absolute.parent.resolve(strict=True)
    if parent != absolute.parent:
        raise ValueError("receipt output parent must not contain symlinks")
    target = parent / absolute.name
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"receipt output already exists: {target}")
    created = atomic_create_text(target, text)
    release_created_files((created,))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify exact Hugging Face revisions, files, hashes, and declared "
            "licenses against the tracked checkpoint manifest."
        )
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    manifest = parse_json_strict(
        args.manifest.read_text(encoding="utf-8"),
        label="checkpoint manifest",
    )
    api, downloader = _canonical_hub_clients()
    receipt = verify_huggingface_checkpoint_manifest(
        manifest,
        api=api,
        downloader=downloader,
        snapshot_root=args.snapshot_dir,
    )
    write_checkpoint_verification_receipt(receipt, args.output)
    print(
        serialize_json_strict(
            {
                "artifact_count": len(receipt["artifacts"]),
                "authorization": receipt["authorization"],
                "integrity_verified": receipt["integrity_verified"],
                "manifest_hash": receipt["manifest_hash"],
                "output": str(args.output.resolve()),
                "verification_hash": receipt["verification_hash"],
            },
            label="checkpoint verifier summary",
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
