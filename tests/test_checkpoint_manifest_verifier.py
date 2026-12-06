from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kronos_ops.checkpoint_manifest import recompute_checkpoint_manifest_hash
from scripts.verify_checkpoint_manifest import (
    collect_huggingface_observations,
    verify_huggingface_checkpoint_manifest,
    write_checkpoint_verification_receipt,
)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _fixture(tmp_path: Path):
    revisions = {"checkpoint": "1" * 40, "tokenizer": "2" * 40}
    repos = {"checkpoint": "org/checkpoint", "tokenizer": "org/tokenizer"}
    paths: dict[tuple[str, str], Path] = {}
    artifacts = []
    for role in ("checkpoint", "tokenizer"):
        files = []
        for name in (".gitattributes", "README.md", "config.json", "model.safetensors"):
            if name == "README.md":
                payload = f"---\nlicense: mit\n---\n{role} model card\n".encode("ascii")
            else:
                payload = f"{role}:{name}\n".encode("ascii")
            path = tmp_path / role / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            paths[(repos[role], name)] = path
            files.append(
                {
                    "path": name,
                    "size_bytes": len(payload),
                    "sha256": _sha256(payload),
                }
            )
        artifacts.append(
            {
                "role": role,
                "repo_id": repos[role],
                "revision": revisions[role],
                "files": files,
                "license_evidence": {
                    "declared_license": "mit",
                    "declaration_source": "hugging-face-model-card-front-matter",
                    "evidence_path": "README.md",
                    "evidence_sha256": next(
                        item["sha256"] for item in files if item["path"] == "README.md"
                    ),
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
    manifest = {
        "schema_version": 1,
        "host": "huggingface.co",
        "artifacts": artifacts,
        "policy": {
            "research_use_only": True,
            "checkpoint_promotion_authorized": False,
            "redistribution_authorized": False,
            "no_leakage_claim": False,
            "blocking_reasons": [
                "No independent legal review.",
                "Corpus time window is not disclosed.",
            ],
        },
    }
    manifest["manifest_hash"] = recompute_checkpoint_manifest_hash(manifest)

    class FakeApi:
        def __init__(self):
            self.overrides: dict[str, dict] = {}

        def model_info(self, repo_id, *, revision, files_metadata):
            assert files_metadata is True
            override = self.overrides.get(repo_id, {})
            siblings = [
                SimpleNamespace(rfilename=item["path"])
                for item in next(
                    artifact for artifact in artifacts if artifact["repo_id"] == repo_id
                )["files"]
            ]
            return SimpleNamespace(
                sha=override.get("sha", revision),
                card_data={"license": override.get("license", "mit")},
                siblings=override.get("siblings", siblings),
            )

    def downloader(*, repo_id, filename, revision):
        assert revision in revisions.values()
        return str(paths[(repo_id, filename)])

    return manifest, FakeApi(), downloader, paths


def test_collect_observations_and_receipt_are_deterministic(tmp_path: Path) -> None:
    manifest, api, downloader, _ = _fixture(tmp_path)
    observations = collect_huggingface_observations(
        manifest,
        api=api,
        downloader=downloader,
        snapshot_root=tmp_path / "observations",
    )
    first = verify_huggingface_checkpoint_manifest(
        manifest,
        api=api,
        downloader=downloader,
        snapshot_root=tmp_path / "first",
    )
    second = verify_huggingface_checkpoint_manifest(
        manifest,
        api=api,
        downloader=downloader,
        snapshot_root=tmp_path / "second",
    )
    assert first == second
    assert first["artifacts"] == observations
    assert first["integrity_verified"] is True
    assert first["declared_license_verified"] is True
    assert first["authorization"]["checkpoint_promotion_authorized"] is False
    assert first["authorization"]["redistribution_authorized"] is False


def test_receipt_write_is_stable_and_has_no_local_artifact_paths(tmp_path: Path) -> None:
    manifest, api, downloader, paths = _fixture(tmp_path)
    receipt = verify_huggingface_checkpoint_manifest(
        manifest,
        api=api,
        downloader=downloader,
        snapshot_root=tmp_path / "snapshot",
    )
    output = tmp_path / "receipt.json"
    write_checkpoint_verification_receipt(receipt, output)
    persisted = output.read_text(encoding="utf-8")
    assert persisted == json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    assert json.loads(persisted) == receipt
    assert all(str(path) not in persisted for path in paths.values())


@pytest.mark.parametrize(
    ("kind", "match"),
    [
        ("revision", "resolved revision mismatch"),
        ("license", "declared license mismatch"),
        ("siblings", "remote file set mismatch"),
    ],
)
def test_hub_metadata_drift_fails_closed(
    tmp_path: Path, kind: str, match: str
) -> None:
    manifest, api, downloader, _ = _fixture(tmp_path)
    repo_id = manifest["artifacts"][0]["repo_id"]
    if kind == "revision":
        api.overrides[repo_id] = {"sha": "0" * 40}
    elif kind == "license":
        api.overrides[repo_id] = {"license": "apache-2.0"}
    else:
        api.overrides[repo_id] = {"siblings": []}
    with pytest.raises(ValueError, match=match):
        verify_huggingface_checkpoint_manifest(
            manifest,
            api=api,
            downloader=downloader,
            snapshot_root=tmp_path / "snapshot",
        )


def test_downloaded_file_drift_fails_closed(tmp_path: Path) -> None:
    manifest, api, downloader, paths = _fixture(tmp_path)
    target = paths[(manifest["artifacts"][0]["repo_id"], "model.safetensors")]
    target.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="observed file (size|hash) mismatch"):
        verify_huggingface_checkpoint_manifest(
            manifest,
            api=api,
            downloader=downloader,
            snapshot_root=tmp_path / "snapshot",
        )


def test_verifier_source_keeps_hub_access_outside_kronos_ops() -> None:
    root = Path(__file__).resolve().parents[1]
    adapter = (root / "scripts" / "verify_checkpoint_manifest.py").read_text(
        encoding="utf-8"
    )
    core = (root / "kronos_ops" / "checkpoint_manifest.py").read_text(
        encoding="utf-8"
    )
    assert "huggingface_hub" in adapter
    assert "huggingface_hub" not in core


def test_hashed_model_card_front_matter_must_match_api_license(tmp_path: Path) -> None:
    manifest, api, downloader, paths = _fixture(tmp_path)
    artifact = manifest["artifacts"][0]
    readme = paths[(artifact["repo_id"], "README.md")]
    payload = b"---\nlicense: apache-2.0\n---\n"
    readme.write_bytes(payload)
    record = next(item for item in artifact["files"] if item["path"] == "README.md")
    record["size_bytes"] = len(payload)
    record["sha256"] = _sha256(payload)
    artifact["license_evidence"]["evidence_sha256"] = record["sha256"]
    manifest["manifest_hash"] = recompute_checkpoint_manifest_hash(manifest)

    with pytest.raises(ValueError, match="front matter.*license mismatch"):
        verify_huggingface_checkpoint_manifest(
            manifest,
            api=api,
            downloader=downloader,
            snapshot_root=tmp_path / "snapshot",
        )


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        (b"no front matter\n", "missing YAML front matter"),
        (b"---\nlicense: [\n---\n", "invalid YAML front matter"),
        (
            b"---\nlicense: apache-2.0\nlicense: mit\n---\n",
            "duplicate YAML key",
        ),
        (
            b"---\nbase: &base\n  license: apache-2.0\n"
            b"!!merge ignored: *base\nlicense: mit\n---\n",
            "YAML merge keys",
        ),
        (
            b"---\nkey_name: &license_key license\n*license_key: mit\n---\n",
            "YAML aliases",
        ),
        (
            b"---\ncycle: &cycle\n  again: *cycle\nlicense: mit\n---\n",
            "recursive YAML alias",
        ),
        (
            b"---\ncycle: &cycle [*cycle]\nlicense: mit\n---\n",
            "recursive YAML alias",
        ),
    ],
)
def test_model_card_front_matter_must_be_parseable(
    tmp_path: Path, payload: bytes, match: str
) -> None:
    manifest, api, downloader, paths = _fixture(tmp_path)
    artifact = manifest["artifacts"][0]
    readme = paths[(artifact["repo_id"], "README.md")]
    readme.write_bytes(payload)
    record = next(item for item in artifact["files"] if item["path"] == "README.md")
    record["size_bytes"] = len(payload)
    record["sha256"] = _sha256(payload)
    artifact["license_evidence"]["evidence_sha256"] = record["sha256"]
    manifest["manifest_hash"] = recompute_checkpoint_manifest_hash(manifest)

    with pytest.raises(ValueError, match=match):
        verify_huggingface_checkpoint_manifest(
            manifest,
            api=api,
            downloader=downloader,
            snapshot_root=tmp_path / "snapshot",
        )


def test_canonical_hub_clients_ignore_endpoint_and_token_environment(monkeypatch) -> None:
    from functools import partial

    from scripts.verify_checkpoint_manifest import (
        _CANONICAL_HUB_ENDPOINT,
        _canonical_hub_clients,
    )

    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.invalid")
    monkeypatch.setenv("HF_TOKEN", "secret-should-not-be-used")
    api, downloader = _canonical_hub_clients()
    assert api.endpoint == _CANONICAL_HUB_ENDPOINT
    assert api.token is False
    assert isinstance(downloader, partial)
    assert downloader.keywords["endpoint"] == _CANONICAL_HUB_ENDPOINT
    assert downloader.keywords["token"] is False


def test_canonical_hub_client_import_and_configuration_isolate_ssl_key_logging(
    monkeypatch, tmp_path: Path
) -> None:
    import builtins
    import os

    import huggingface_hub

    from scripts.verify_checkpoint_manifest import _canonical_hub_clients

    hostile = str(tmp_path / "injected-keys.log")
    observed: list[tuple[str, str | None]] = []
    original_import = builtins.__import__

    def observing_import(name, *args, **kwargs):
        if name == "huggingface_hub":
            observed.append(("import", os.environ.get("SSLKEYLOGFILE")))
        return original_import(name, *args, **kwargs)

    def observing_configure_http_backend(*, backend_factory):
        observed.append(("configure", os.environ.get("SSLKEYLOGFILE")))
        assert callable(backend_factory)

    monkeypatch.setenv("SSLKEYLOGFILE", hostile)
    monkeypatch.setattr(builtins, "__import__", observing_import)
    monkeypatch.setattr(
        huggingface_hub,
        "configure_http_backend",
        observing_configure_http_backend,
    )

    _canonical_hub_clients()

    import_observations = [item for item in observed if item[0] == "import"]
    assert import_observations
    assert all(value is None for _kind, value in import_observations)
    assert observed.count(("configure", None)) == 1
    assert os.environ["SSLKEYLOGFILE"] == hostile


def test_canonical_hub_clients_ignore_netrc_and_proxy_environment(
    monkeypatch, tmp_path: Path
) -> None:
    from huggingface_hub.utils import get_session
    from requests import Request

    from scripts.verify_checkpoint_manifest import (
        _CANONICAL_HUB_ENDPOINT,
        _canonical_hub_clients,
    )

    netrc = tmp_path / "netrc"
    netrc.write_text(
        "machine huggingface.co login injected-user password injected-secret\n",
        encoding="ascii",
    )
    netrc.chmod(0o600)
    monkeypatch.setenv("NETRC", str(netrc))
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:8080")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:8080")
    monkeypatch.setenv("ALL_PROXY", "socks5://proxy.invalid:1080")
    monkeypatch.delenv("NO_PROXY", raising=False)

    _canonical_hub_clients()
    session = get_session()
    request = session.prepare_request(
        Request("GET", f"{_CANONICAL_HUB_ENDPOINT}/api/models")
    )
    environment = session.merge_environment_settings(
        request.url, {}, stream=None, verify=None, cert=None
    )

    assert session.trust_env is False
    assert "Authorization" not in request.headers
    assert not environment["proxies"]


def test_hub_observation_calls_isolate_ssl_key_logging(
    monkeypatch, tmp_path: Path
) -> None:
    import os

    manifest, api, downloader, _paths = _fixture(tmp_path)
    observed: list[tuple[str, str | None]] = []
    original_model_info = api.model_info

    def observing_model_info(*args, **kwargs):
        observed.append(("metadata", os.environ.get("SSLKEYLOGFILE")))
        return original_model_info(*args, **kwargs)

    def observing_downloader(**kwargs):
        observed.append(("download", os.environ.get("SSLKEYLOGFILE")))
        return downloader(**kwargs)

    api.model_info = observing_model_info
    monkeypatch.setenv("SSLKEYLOGFILE", str(tmp_path / "injected-keys.log"))
    collect_huggingface_observations(
        manifest,
        api=api,
        downloader=observing_downloader,
        snapshot_root=tmp_path / "ssl-isolated-snapshot",
    )

    assert observed
    assert {kind for kind, _value in observed} == {"metadata", "download"}
    assert all(value is None for _kind, value in observed)
    assert os.environ["SSLKEYLOGFILE"] == str(tmp_path / "injected-keys.log")


def test_canonical_hub_downloader_import_isolates_ssl_key_logging(
    monkeypatch, tmp_path: Path
) -> None:
    import builtins
    import os

    from scripts.verify_checkpoint_manifest import (
        _environment_isolated_hub_download,
    )

    hostile = str(tmp_path / "injected-keys.log")
    observed: list[tuple[str, str | None]] = []
    original_import = builtins.__import__

    def observing_import(name, *args, **kwargs):
        if name == "huggingface_hub.constants":
            observed.append(("import", os.environ.get("SSLKEYLOGFILE")))
        return original_import(name, *args, **kwargs)

    def observing_download(**kwargs):
        observed.append(("download", os.environ.get("SSLKEYLOGFILE")))
        assert kwargs == {"repo_id": "owner/repo"}
        return "/tmp/fake-hub-download"

    monkeypatch.setenv("SSLKEYLOGFILE", hostile)
    monkeypatch.setattr(builtins, "__import__", observing_import)

    result = _environment_isolated_hub_download(
        _download=observing_download,
        repo_id="owner/repo",
    )

    assert result == "/tmp/fake-hub-download"
    import_observations = [item for item in observed if item[0] == "import"]
    assert import_observations
    assert all(value is None for _kind, value in import_observations)
    assert observed.count(("download", None)) == 1
    assert os.environ["SSLKEYLOGFILE"] == hostile


def test_canonical_hub_downloader_disables_xet_transport(monkeypatch) -> None:
    import os

    import huggingface_hub.constants as hub_constants
    from huggingface_hub.file_download import is_xet_available

    from scripts.verify_checkpoint_manifest import _canonical_hub_clients

    monkeypatch.setenv("HF_HUB_DISABLE_XET", "0")
    monkeypatch.setattr(hub_constants, "HF_HUB_ENABLE_HF_TRANSFER", True)
    observed: dict[str, object] = {}

    def fake_download(**kwargs):
        observed["xet_available"] = is_xet_available()
        observed["disable_xet"] = os.environ.get("HF_HUB_DISABLE_XET")
        observed["hf_transfer"] = hub_constants.HF_HUB_ENABLE_HF_TRANSFER
        observed["kwargs"] = kwargs
        return "/tmp/fake-hub-download"

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    _api, downloader = _canonical_hub_clients()
    result = downloader(
        repo_id="owner/repo",
        filename="model.safetensors",
        revision="a" * 40,
    )

    assert result == "/tmp/fake-hub-download"
    assert observed["xet_available"] is False
    assert observed["disable_xet"] == "1"
    assert observed["hf_transfer"] is False
    assert os.environ["HF_HUB_DISABLE_XET"] == "0"
    assert hub_constants.HF_HUB_ENABLE_HF_TRANSFER is True


def test_verifier_creates_regular_read_only_snapshot_files(tmp_path: Path) -> None:
    manifest, api, downloader, paths = _fixture(tmp_path)
    snapshot = tmp_path / "snapshot"
    verify_huggingface_checkpoint_manifest(
        manifest,
        api=api,
        downloader=downloader,
        snapshot_root=snapshot,
    )
    for artifact in manifest["artifacts"]:
        for expected in artifact["files"]:
            source = paths[(artifact["repo_id"], expected["path"])]
            target = snapshot / artifact["role"] / expected["path"]
            assert target.is_file()
            assert not target.is_symlink()
            assert target.read_bytes() == source.read_bytes()
            assert target.stat().st_mode & 0o777 == 0o400

    with pytest.raises(FileExistsError, match="already exists"):
        verify_huggingface_checkpoint_manifest(
            manifest,
            api=api,
            downloader=downloader,
            snapshot_root=snapshot,
        )


def test_receipt_writer_refuses_existing_or_symlink_targets(tmp_path: Path) -> None:
    receipt = {"status": "fixture"}
    existing = tmp_path / "existing.json"
    existing.write_text("do not overwrite", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists"):
        write_checkpoint_verification_receipt(receipt, existing)
    assert existing.read_text(encoding="utf-8") == "do not overwrite"

    victim = tmp_path / "victim.json"
    victim.write_text("victim", encoding="utf-8")
    link = tmp_path / "receipt.json"
    link.symlink_to(victim)
    with pytest.raises(FileExistsError, match="already exists"):
        write_checkpoint_verification_receipt(receipt, link)
    assert victim.read_text(encoding="utf-8") == "victim"


def test_receipt_writer_refuses_symlinked_parent_directory(tmp_path: Path) -> None:
    receipt = {"status": "fixture"}
    outside = tmp_path / "outside"
    outside.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="parent must not contain symlinks"):
        write_checkpoint_verification_receipt(receipt, linked / "receipt.json")

    assert list(outside.iterdir()) == []
