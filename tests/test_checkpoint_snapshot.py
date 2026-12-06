from __future__ import annotations

import copy
import hashlib
import json
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save as save_safetensors

from kronos_ops.checkpoint_manifest import (
    build_checkpoint_verification_receipt,
    parse_json_strict,
    recompute_checkpoint_manifest_hash,
)
from tests import checkpoint_targets


def _fixture(tmp_path: Path) -> tuple[dict, Path, Path]:
    artifacts = []
    observations = []
    snapshot = tmp_path / "snapshot"
    for index, role in enumerate(("checkpoint", "tokenizer"), start=1):
        role_dir = snapshot / role
        role_dir.mkdir(parents=True)
        files = []
        config = b'{"width": 1}\n'
        weights = save_safetensors(
            {"weight": torch.tensor([float(index)], dtype=torch.float32)}
        )
        for name, payload in (
            ("README.md", b"card\n"),
            ("config.json", config),
            ("model.safetensors", weights),
        ):
            path = role_dir / name
            path.write_bytes(payload)
            files.append(
                {
                    "path": name,
                    "size_bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
        artifacts.append(
            {
                "role": role,
                "repo_id": f"org/{role}",
                "revision": str(index) * 40,
                "files": files,
                "license_evidence": {
                    "declared_license": "mit",
                    "declaration_source": "hugging-face-model-card-front-matter",
                    "evidence_path": "README.md",
                    "evidence_sha256": files[0]["sha256"],
                    "independent_legal_review": False,
                    "redistribution_authorized": False,
                },
                "corpus_provenance": {
                    "description": "Aggregate corpus description only",
                    "source_disclosure": "aggregate-only",
                    "window_disclosure": "not-disclosed",
                    "provenance_risk_acknowledged": True,
                    "no_leakage_claim": False,
                },
            }
        )
        observations.append(
            {
                "role": role,
                "repo_id": f"org/{role}",
                "requested_revision": str(index) * 40,
                "resolved_revision": str(index) * 40,
                "declared_license": "mit",
                "files": copy.deepcopy(files),
            }
        )
    manifest = {
        "schema_version": 1,
        "host": "huggingface.co",
        "artifacts": artifacts,
        "policy": {
            "research_use_only": True,
            "checkpoint_promotion_authorized": False,
            "redistribution_authorized": False,
            "no_leakage_claim": False,
            "blocking_reasons": ["No legal review.", "Corpus window unknown."],
        },
    }
    manifest["manifest_hash"] = recompute_checkpoint_manifest_hash(manifest)
    receipt = build_checkpoint_verification_receipt(manifest, observations)
    manifest_path = tmp_path / "manifest.json"
    receipt_path = tmp_path / "receipt.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    return manifest, snapshot, receipt_path


def _configure(
    monkeypatch,
    tmp_path: Path,
    snapshot: Path,
    receipt: Path,
    *,
    reviewed_hash: str | None = None,
) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    monkeypatch.setattr(checkpoint_targets, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(
        checkpoint_targets,
        "_EXPECTED_MANIFEST_HASH",
        reviewed_hash or manifest["manifest_hash"],
    )
    monkeypatch.setenv(checkpoint_targets.SNAPSHOT_ENV, str(snapshot))
    monkeypatch.setenv(checkpoint_targets.RECEIPT_ENV, str(receipt))


def test_verified_snapshot_is_rehashed_before_use(tmp_path: Path, monkeypatch) -> None:
    _manifest, snapshot, receipt = _fixture(tmp_path)
    _configure(monkeypatch, tmp_path, snapshot, receipt)
    payloads = checkpoint_targets.verified_checkpoint_payloads()
    assert payloads["checkpoint"].config == b'{"width": 1}\n'
    assert payloads["checkpoint"].weights == (
        snapshot / "checkpoint" / "model.safetensors"
    ).read_bytes()

    (snapshot / "checkpoint" / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="size mismatch"):
        checkpoint_targets.verified_checkpoint_payloads()


def test_verified_snapshot_rejects_symlinks_and_extra_files(
    tmp_path: Path, monkeypatch
) -> None:
    _manifest, snapshot, receipt = _fixture(tmp_path)
    _configure(monkeypatch, tmp_path, snapshot, receipt)
    victim = snapshot / "checkpoint" / "config.json"
    victim.unlink()
    victim.symlink_to(snapshot / "tokenizer" / "config.json")
    with pytest.raises(ValueError, match="regular file"):
        checkpoint_targets.verified_checkpoint_payloads()

    victim.unlink()
    victim.write_bytes(b"{}\n")
    (snapshot / "checkpoint" / "extra.bin").write_bytes(b"extra")
    with pytest.raises(ValueError, match="file set mismatch"):
        checkpoint_targets.verified_checkpoint_payloads()


def test_verified_snapshot_rejects_same_layout_role_directory_substitution(
    tmp_path: Path, monkeypatch
) -> None:
    _manifest, snapshot, receipt = _fixture(tmp_path)
    _configure(monkeypatch, tmp_path, snapshot, receipt)
    role_directory = snapshot / "checkpoint"
    replacement = tmp_path / "replacement-checkpoint"
    replacement.mkdir()
    for source in role_directory.iterdir():
        (replacement / source.name).write_bytes(b"attacker")
    displaced = tmp_path / "displaced-checkpoint"
    real_snapshot = checkpoint_targets._snapshot_directory
    calls = 0

    def substitute_before_role_recheck(path: Path, *, label: str, max_entries: int):
        nonlocal calls
        calls += 1
        if calls == 3:
            role_directory.rename(displaced)
            replacement.rename(role_directory)
        return real_snapshot(path, label=label, max_entries=max_entries)

    monkeypatch.setattr(
        checkpoint_targets, "_snapshot_directory", substitute_before_role_recheck
    )
    with pytest.raises(ValueError, match="directory changed during read"):
        checkpoint_targets.verified_checkpoint_payloads()

    assert calls == 3
    assert sorted(path.name for path in role_directory.iterdir()) == sorted(
        path.name for path in displaced.iterdir()
    )
    assert (role_directory / "config.json").read_bytes() == b"attacker"


def test_verified_snapshot_paths_must_be_absolute(tmp_path: Path, monkeypatch) -> None:
    _manifest, snapshot, receipt = _fixture(tmp_path)
    _configure(monkeypatch, tmp_path, snapshot, receipt)
    monkeypatch.setenv(checkpoint_targets.SNAPSHOT_ENV, "relative")
    with pytest.raises(ValueError, match="must be absolute"):
        checkpoint_targets.verified_checkpoint_payloads()


def test_self_consistent_manifest_substitution_rejects_unreviewed_identity(
    tmp_path: Path, monkeypatch
) -> None:
    manifest, snapshot, receipt = _fixture(tmp_path)
    reviewed_hash = manifest["manifest_hash"]
    manifest["artifacts"][0]["revision"] = "f" * 40
    _rewrite_manifest(tmp_path, manifest)
    _configure(
        monkeypatch,
        tmp_path,
        snapshot,
        receipt,
        reviewed_hash=reviewed_hash,
    )
    _forbid_receipt_lookup(monkeypatch)

    with pytest.raises(ValueError, match="reviewed identity"):
        checkpoint_targets.verified_checkpoint_payloads()


def _rewrite_manifest(tmp_path: Path, manifest: dict) -> None:
    manifest["manifest_hash"] = recompute_checkpoint_manifest_hash(manifest)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _forbid_receipt_lookup(monkeypatch) -> None:
    def unexpected_lookup(name: str) -> Path:
        raise AssertionError(f"resource budget must fail before environment lookup: {name}")

    monkeypatch.setattr(checkpoint_targets, "_absolute_env_path", unexpected_lookup)


def test_snapshot_resource_budget_rejects_oversized_entry_before_receipt(
    tmp_path: Path, monkeypatch
) -> None:
    manifest, snapshot, receipt = _fixture(tmp_path)
    manifest["artifacts"][0]["files"][-1]["size_bytes"] = (
        checkpoint_targets._MAX_SNAPSHOT_FILE_BYTES + 1
    )
    _rewrite_manifest(tmp_path, manifest)
    _configure(monkeypatch, tmp_path, snapshot, receipt)
    _forbid_receipt_lookup(monkeypatch)

    with pytest.raises(ValueError, match="entry exceeds byte limit"):
        checkpoint_targets.verified_checkpoint_payloads()


def test_snapshot_resource_budget_rejects_excess_file_count_before_receipt(
    tmp_path: Path, monkeypatch
) -> None:
    manifest, snapshot, receipt = _fixture(tmp_path)
    files = manifest["artifacts"][0]["files"]
    for index in range(checkpoint_targets._MAX_SNAPSHOT_FILES_PER_ROLE):
        files.append(
            {
                "path": f"extra-{index:02d}.bin",
                "size_bytes": 1,
                "sha256": "0" * 64,
            }
        )
    files.sort(key=lambda item: item["path"])
    _rewrite_manifest(tmp_path, manifest)
    _configure(monkeypatch, tmp_path, snapshot, receipt)
    _forbid_receipt_lookup(monkeypatch)

    with pytest.raises(ValueError, match="file-count limit"):
        checkpoint_targets.verified_checkpoint_payloads()


def test_snapshot_resource_budget_rejects_aggregate_size_before_receipt(
    tmp_path: Path, monkeypatch
) -> None:
    manifest, snapshot, receipt = _fixture(tmp_path)
    for artifact in manifest["artifacts"]:
        for record in artifact["files"]:
            if record["path"] == "model.safetensors":
                record["size_bytes"] = 100 * 1024 * 1024
    _rewrite_manifest(tmp_path, manifest)
    _configure(monkeypatch, tmp_path, snapshot, receipt)
    _forbid_receipt_lookup(monkeypatch)

    with pytest.raises(ValueError, match="total byte limit"):
        checkpoint_targets.verified_checkpoint_payloads()


def test_checkpoint_manifest_json_limit_rejects_before_parsing(
    tmp_path: Path, monkeypatch
) -> None:
    _manifest, snapshot, receipt = _fixture(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_bytes(
        manifest_path.read_bytes()
        + b" " * (checkpoint_targets._MAX_JSON_BYTES + 1)
    )
    _configure(monkeypatch, tmp_path, snapshot, receipt)

    with pytest.raises(ValueError, match="exceeds byte limit"):
        checkpoint_targets.load_checkpoint_manifest()


def test_model_loading_uses_verified_bytes_after_path_replacement(
    tmp_path: Path, monkeypatch
) -> None:
    _manifest, snapshot, receipt = _fixture(tmp_path)
    _configure(monkeypatch, tmp_path, snapshot, receipt)
    real_verify = checkpoint_targets.verified_checkpoint_payloads

    def verify_then_replace():
        payloads = real_verify()
        for role in ("checkpoint", "tokenizer"):
            role_dir = snapshot / role
            replacement_config = role_dir / "replacement-config.json"
            replacement_weights = role_dir / "replacement-model.safetensors"
            replacement_config.write_bytes(b'{"width": 2}\n')
            replacement_weights.write_bytes(
                save_safetensors({"weight": torch.tensor([99.0, 100.0])})
            )
            replacement_config.replace(role_dir / "config.json")
            replacement_weights.replace(role_dir / "model.safetensors")
        return payloads

    class TinyModel(torch.nn.Module):
        def __init__(self, width: int) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(width))

    fake_model = types.ModuleType("model")
    fake_model.Kronos = TinyModel
    fake_model.KronosTokenizer = TinyModel
    monkeypatch.setitem(sys.modules, "model", fake_model)
    monkeypatch.setattr(
        checkpoint_targets, "verified_checkpoint_payloads", verify_then_replace
    )

    models = checkpoint_targets.load_verified_checkpoint_models()
    torch.testing.assert_close(models["checkpoint"].weight, torch.tensor([1.0]))
    torch.testing.assert_close(models["tokenizer"].weight, torch.tensor([2.0]))
    assert (snapshot / "checkpoint" / "config.json").read_bytes() == b'{"width": 2}\n'


@pytest.mark.parametrize(
    ("state_dict", "message"),
    [
        ({}, "state keys mismatch"),
        (
            {
                "weight": torch.tensor([1.0]),
                "unexpected": torch.tensor([2.0]),
            },
            "state keys mismatch",
        ),
        ({"weight": torch.tensor([1.0, 2.0])}, "tensor shape mismatch"),
        ({"weight": torch.tensor([1.0], dtype=torch.float64)}, "tensor dtype mismatch"),
    ],
)
def test_byte_loader_rejects_incompatible_state_before_mutation(
    state_dict: dict[str, torch.Tensor], message: str
) -> None:
    class TinyModel(torch.nn.Module):
        def __init__(self, width: int) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(width))

    payload = checkpoint_targets.VerifiedCheckpointPayload(
        config=b'{"width":1}',
        weights=save_safetensors(state_dict),
    )
    with pytest.raises(ValueError, match=message):
        checkpoint_targets._load_model_from_payload(
            TinyModel, payload, role="checkpoint"
        )


def test_checkpoint_json_rejects_duplicate_keys_and_non_finite_numbers() -> None:
    with pytest.raises(ValueError, match="duplicate key"):
        parse_json_strict('{"host":"evil","host":"huggingface.co"}')
    with pytest.raises(ValueError, match="non-finite"):
        parse_json_strict('{"size":NaN}')
    with pytest.raises(ValueError, match="non-finite"):
        parse_json_strict('{"size":1e400}')
