"""Offline consistency of pinned registry evidence; no fabricated verification receipts."""

import hashlib
import json
from pathlib import Path

import pytest

from kronos_ops.checkpoint_manifest import validate_checkpoint_manifest
from kronos_ops.checkpoint_pairing import PUBLISHED_PAIRS
from kronos_ops.checkpoint_registry import PINNED_HUB_REVISIONS, RELEASED_PAIR_MANIFESTS
from kronos_ops.config_hash import hash_mapping


ROOT = Path(__file__).resolve().parents[1]
NEW_WEIGHT_HASHES = {
    "NeoQuasar/Kronos-mini": "a7d5f37e2e9fbd9891f7d7d4f72574512dd1f704fee14223e0a8cd0fbf54197c",
    "NeoQuasar/Kronos-base": "abff193acab6db1a0368e9773e75799d11403b6d054ee6d5f0a11aeabc5f4b83",
    "NeoQuasar/Kronos-Tokenizer-2k": "b97ec46b3b72160509e289183eaf7bdf5f0dac5bb9b49522f6d46638a99a8717",
}


def _manifests():
    return {
        name: validate_checkpoint_manifest(json.loads((ROOT / path).read_text()))
        for name, path in RELEASED_PAIR_MANIFESTS.items()
    }


def test_every_released_pair_has_a_complete_valid_manifest_and_exact_pins():
    manifests = _manifests()
    assert set(manifests) == set(PUBLISHED_PAIRS)
    revisions = {}
    for name, manifest in manifests.items():
        checkpoint, tokenizer = manifest["artifacts"]
        assert checkpoint["repo_id"] == f"NeoQuasar/{name}"
        assert tokenizer["repo_id"] == f"NeoQuasar/{PUBLISHED_PAIRS[name]}"
        for artifact in manifest["artifacts"]:
            assert revisions.setdefault(artifact["repo_id"], artifact["revision"]) == artifact["revision"]
            assert {item["path"] for item in artifact["files"]} == {
                ".gitattributes", "README.md", "config.json", "model.safetensors",
            }
            if artifact["repo_id"] in NEW_WEIGHT_HASHES:
                weights = next(item for item in artifact["files"] if item["path"] == "model.safetensors")
                assert weights["sha256"] == NEW_WEIGHT_HASHES[artifact["repo_id"]]
        assert manifest["policy"]["checkpoint_promotion_authorized"] is False
        assert manifest["policy"]["no_leakage_claim"] is False
    assert dict(PINNED_HUB_REVISIONS) == revisions


def test_registry_mappings_are_immutable_and_do_not_guess_unknown_revisions():
    with pytest.raises(TypeError):
        PINNED_HUB_REVISIONS["NeoQuasar/Kronos-mini"] = "main"
    with pytest.raises(TypeError):
        RELEASED_PAIR_MANIFESTS["Kronos-mini"] = "other.json"
    assert PINNED_HUB_REVISIONS.get("local/custom-checkpoint") is None
    with pytest.raises(KeyError):
        PINNED_HUB_REVISIONS["NeoQuasar/Kronos-large"]


def test_source_observations_distinguish_lfs_metadata_from_verified_weight_bytes():
    sources = json.loads((ROOT / "evidence/checkpoint-registry-sources.json").read_text())
    digest = sources.pop("metadata_hash")
    assert hash_mapping(sources) == digest
    assert sources["schema_version"] == 1
    assert sources["kind"] == "revision-metadata-and-small-file-observations"
    assert sources["weight_payloads_verified"] is False
    assert set(sources) == {"schema_version", "observed_on", "kind", "weight_payloads_verified", "artifacts"}
    expected = {
        artifact["repo_id"]: artifact
        for manifest in _manifests().values() for artifact in manifest["artifacts"]
    }
    assert {artifact["repo_id"] for artifact in sources["artifacts"]} == set(NEW_WEIGHT_HASHES)
    for observed in sources["artifacts"]:
        repo_id, revision = observed["repo_id"], observed["revision"]
        assert revision == expected[repo_id]["revision"] == PINNED_HUB_REVISIONS[repo_id]
        assert observed["metadata_url"] == f"https://huggingface.co/api/models/{repo_id}/revision/{revision}?blobs=true"
        assert [{key: file[key] for key in ("path", "sha256", "size_bytes")} for file in observed["files"]] == expected[repo_id]["files"]
        for file in observed["files"]:
            assert file["source_url"] == f"https://huggingface.co/{repo_id}/raw/{revision}/{file['path']}"
            if file["path"] == "model.safetensors":
                assert file["source"] == "git-lfs-pointer"
                assert file["payload_downloaded"] is False
                pointer = (
                    "version https://git-lfs.github.com/spec/v1\n"
                    f"oid sha256:{file['sha256']}\nsize {file['size_bytes']}\n"
                ).encode("ascii")
                assert hashlib.sha256(pointer).hexdigest() == file["source_sha256"]
                assert hashlib.sha1(f"blob {len(pointer)}\0".encode() + pointer).hexdigest() == file["git_blob_sha1"]
            else:
                assert file["source"] == "downloaded-bytes"
                assert file["payload_downloaded"] is True
                assert file["source_sha256"] == file["sha256"]


def test_new_pair_ci_verifies_full_bytes_and_uploads_receipts_without_weights():
    import yaml

    workflow = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text())
    job = workflow["jobs"]["checkpoint-registry"]
    verify = next(step for step in job["steps"] if step.get("name") == "Verify all additional released pairs")
    assert "for variant in mini base" in verify["run"]
    assert "scripts/verify_checkpoint_manifest.py" in verify["run"]
    assert '"evidence/checkpoint-manifest-$variant.json"' in verify["run"]
    assert "--snapshot-dir" in verify["run"]
    upload = next(step for step in job["steps"] if step.get("name") == "Upload additional pair verification receipts")
    assert upload["with"]["if-no-files-found"] == "error"
    assert upload["with"]["path"].splitlines() == [
        "${{ runner.temp }}/checkpoint-mini-verification.json",
        "${{ runner.temp }}/checkpoint-base-verification.json",
    ]
