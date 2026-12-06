from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from tests import checkpoint_targets
from kronos_ops.checkpoint_manifest import (
    build_checkpoint_verification_receipt,
    recompute_checkpoint_manifest_hash,
    recompute_checkpoint_verification_hash,
    validate_checkpoint_manifest,
    validate_checkpoint_verification_receipt,
)


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "evidence" / "checkpoint-manifest.json"
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_TARGETS = {
    "checkpoint": (
        "NeoQuasar/Kronos-small",
        "901c26c1332695a2a8f243eb2f37243a37bea320",
        "b082dfcbd8e8c142a725c8bbb99781802f38fec81210e13479effb32b3c3e020",
    ),
    "tokenizer": (
        "NeoQuasar/Kronos-Tokenizer-base",
        "0e0117387f39004a9016484a186a908917e22426",
        "59d85f6af76a2c3b8240ea06cb21db4213b4eeca053f246b23e29cf832fc6bee",
    ),
}


def _load() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _rehash(payload: dict) -> dict:
    payload["manifest_hash"] = recompute_checkpoint_manifest_hash(payload)
    return payload


def _observations(manifest: dict) -> list[dict]:
    return [
        {
            "role": artifact["role"],
            "repo_id": artifact["repo_id"],
            "requested_revision": artifact["revision"],
            "resolved_revision": artifact["revision"],
            "declared_license": artifact["license_evidence"]["declared_license"],
            "files": copy.deepcopy(artifact["files"]),
        }
        for artifact in manifest["artifacts"]
    ]


def test_checkpoint_manifest_is_valid_and_hash_bound() -> None:
    manifest = _load()
    assert validate_checkpoint_manifest(manifest) == manifest
    assert HEX64.fullmatch(manifest["manifest_hash"])
    assert recompute_checkpoint_manifest_hash(manifest) == manifest["manifest_hash"]
    assert checkpoint_targets._EXPECTED_MANIFEST_HASH == manifest["manifest_hash"]


def test_checkpoint_manifest_pins_exact_regression_targets_and_all_revision_files() -> None:
    artifacts = {item["role"]: item for item in _load()["artifacts"]}
    assert set(artifacts) == set(EXPECTED_TARGETS)
    for role, (repo_id, revision, weight_sha256) in EXPECTED_TARGETS.items():
        artifact = artifacts[role]
        assert artifact["repo_id"] == repo_id
        assert artifact["revision"] == revision
        assert HEX40.fullmatch(revision)
        files = {item["path"]: item for item in artifact["files"]}
        assert set(files) == {
            ".gitattributes",
            "README.md",
            "config.json",
            "model.safetensors",
        }
        assert files["model.safetensors"]["sha256"] == weight_sha256
        assert all(HEX64.fullmatch(item["sha256"]) for item in files.values())
        assert all(item["size_bytes"] > 0 for item in files.values())


def test_license_and_corpus_uncertainty_fail_closed() -> None:
    manifest = _load()
    policy = manifest["policy"]
    assert policy["research_use_only"] is True
    assert policy["checkpoint_promotion_authorized"] is False
    assert policy["redistribution_authorized"] is False
    assert policy["no_leakage_claim"] is False
    assert len(policy["blocking_reasons"]) >= 2
    for artifact in manifest["artifacts"]:
        license_evidence = artifact["license_evidence"]
        files = {item["path"]: item for item in artifact["files"]}
        assert license_evidence["declared_license"] == "mit"
        assert license_evidence["declaration_source"] == (
            "hugging-face-model-card-front-matter"
        )
        assert license_evidence["evidence_path"] == "README.md"
        assert license_evidence["evidence_sha256"] == files["README.md"]["sha256"]
        assert license_evidence["independent_legal_review"] is False
        assert license_evidence["redistribution_authorized"] is False
        provenance = artifact["corpus_provenance"]
        assert provenance["source_disclosure"] == "aggregate-only"
        assert provenance["window_disclosure"] == "not-disclosed"
        assert provenance["provenance_risk_acknowledged"] is True
        assert provenance["no_leakage_claim"] is False


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda payload: payload["artifacts"][0].update(revision="main"),
            "revision",
        ),
        (
            lambda payload: payload["artifacts"][0]["files"][0].update(
                path="../escape"
            ),
            "path",
        ),
        (
            lambda payload: payload["artifacts"][0]["license_evidence"].update(
                redistribution_authorized=True
            ),
            "redistribution_authorized",
        ),
        (
            lambda payload: payload["artifacts"][0]["corpus_provenance"].update(
                no_leakage_claim=True
            ),
            "no_leakage_claim",
        ),
        (
            lambda payload: payload["policy"].update(
                checkpoint_promotion_authorized=True
            ),
            "checkpoint_promotion_authorized",
        ),
    ],
)
def test_manifest_refuses_mutable_or_overclaimed_evidence(mutator, match: str) -> None:
    manifest = _load()
    mutator(manifest)
    _rehash(manifest)
    with pytest.raises(ValueError, match=match):
        validate_checkpoint_manifest(manifest)


def test_manifest_refuses_hash_tampering() -> None:
    manifest = _load()
    manifest["artifacts"][0]["files"][-1]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="manifest_hash"):
        validate_checkpoint_manifest(manifest)


def test_verification_receipt_is_deterministic_and_fail_closed() -> None:
    manifest = _load()
    observations = _observations(manifest)
    first = build_checkpoint_verification_receipt(manifest, observations)
    second = build_checkpoint_verification_receipt(manifest, observations)
    assert first == second
    assert validate_checkpoint_verification_receipt(first, manifest) == first
    assert first["integrity_verified"] is True
    assert first["declared_license_verified"] is True
    assert first["authorization"] == {
        "checkpoint_promotion_authorized": False,
        "no_leakage_claim": False,
        "redistribution_authorized": False,
        "research_use_only": True,
    }
    assert recompute_checkpoint_verification_hash(first) == first["verification_hash"]


def test_verification_receipt_refuses_observed_revision_license_or_file_drift() -> None:
    manifest = _load()
    mutations = (
        ("resolved revision", lambda observed: observed[0].update(resolved_revision="0" * 40)),
        ("declared license", lambda observed: observed[0].update(declared_license="apache-2.0")),
        ("file hash", lambda observed: observed[0]["files"][-1].update(sha256="0" * 64)),
    )
    for match, mutate in mutations:
        observed = _observations(manifest)
        mutate(observed)
        with pytest.raises(ValueError, match=match):
            build_checkpoint_verification_receipt(manifest, observed)


def test_verification_receipt_refuses_tampering() -> None:
    manifest = _load()
    receipt = build_checkpoint_verification_receipt(manifest, _observations(manifest))
    receipt["integrity_verified"] = False
    with pytest.raises(ValueError, match="verification_hash"):
        validate_checkpoint_verification_receipt(receipt, manifest)


def test_checkpoint_manifest_module_is_stdlib_only_and_network_free() -> None:
    source = (ROOT / "kronos_ops" / "checkpoint_manifest.py").read_text(
        encoding="utf-8"
    )
    for token in (
        "huggingface_hub",
        "requests",
        "urllib.request",
        "socket",
        "torch",
        "subprocess",
    ):
        assert token not in source


def test_verification_receipt_refuses_a_different_tracked_manifest() -> None:
    manifest = _load()
    receipt = build_checkpoint_verification_receipt(manifest, _observations(manifest))
    other = copy.deepcopy(manifest)
    other["policy"]["blocking_reasons"].append(
        "Independent review remains required."
    )
    _rehash(other)
    with pytest.raises(ValueError, match="manifest_hash"):
        validate_checkpoint_verification_receipt(receipt, other)


def test_regression_consumes_the_tracked_manifest() -> None:
    loader = (ROOT / "tests" / "checkpoint_targets.py").read_text(encoding="utf-8")
    assert "checkpoint-manifest.json" in loader
    assert "validate_checkpoint_manifest" in loader
    assert "read_regular_bytes_nofollow" in loader
    assert "snapshot_directory_nofollow" in loader
    assert ".resolve(" not in loader
    assert ".rglob(" not in loader
    assert "load_safetensors(payload.weights)" in loader
    assert "observed_tensor.shape != expected_tensor.shape" in loader
    assert "observed_tensor.dtype != expected_tensor.dtype" in loader
    assert "load_state_dict(state_dict, strict=True)" in loader
    for relative_path in (
        "tests/test_kronos_regression.py",
    ):
        source = (ROOT / relative_path).read_text(encoding="utf-8")
        assert "tests.checkpoint_targets" in source
        assert "load_verified_checkpoint_models" in source
        assert "from_pretrained(" not in source
        assert "MODEL_REPO_ID" not in source
        assert "TOKENIZER_REPO_ID" not in source
        for _, revision, _ in EXPECTED_TARGETS.values():
            assert revision not in source



@pytest.mark.parametrize("target", ["manifest", "receipt"])
def test_schema_version_rejects_boolean(target: str) -> None:
    manifest = _load()
    if target == "manifest":
        manifest["schema_version"] = True
        _rehash(manifest)
        with pytest.raises(ValueError, match="schema_version must be an integer"):
            validate_checkpoint_manifest(manifest)
        return
    receipt = build_checkpoint_verification_receipt(manifest, _observations(manifest))
    receipt["schema_version"] = True
    receipt["verification_hash"] = recompute_checkpoint_verification_hash(receipt)
    with pytest.raises(ValueError, match="schema_version must be an integer"):
        validate_checkpoint_verification_receipt(receipt, manifest)


@pytest.mark.parametrize("path", ["nested//file", "line\nfeed", "tab\tfile"])
def test_manifest_rejects_noncanonical_or_control_character_paths(path: str) -> None:
    manifest = _load()
    manifest["artifacts"][0]["files"][0]["path"] = path
    _rehash(manifest)
    with pytest.raises(ValueError, match="path.*(canonical|printable)"):
        validate_checkpoint_manifest(manifest)
