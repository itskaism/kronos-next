"""The optional mirror must provide the pinned config and safetensors bytes."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import parse_qs, urlparse

import pytest
import torch

from kronos_ops import modelscope_loader as loader
from tests.test_core_numerics import tiny_pair


def record(folder):
    return {"files": {name: {"sha256": hashlib.sha256((folder / name).read_bytes()).hexdigest(),
                             "size_bytes": (folder / name).stat().st_size}
                      for name in ("config.json", "model.safetensors")}}


def snapshots(tmp_path, monkeypatch):
    model, tokenizer = tiny_pair()
    model.save_pretrained(tmp_path / "model")
    tokenizer.save_pretrained(tmp_path / "tokenizer")
    files = {"Kronos-small": tmp_path / "model", "Kronos-Tokenizer-base": tmp_path / "tokenizer"}
    monkeypatch.setattr(loader, "_ARTIFACTS", {name: record(folder) for name, folder in files.items()})
    calls = []
    def download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return files[repo_id.split("/")[-1]]
    monkeypatch.setattr(loader, "_download_snapshot", download)
    return model, tokenizer, files, calls


def test_optional_provider_is_not_imported_by_module_import():
    result = subprocess.run([sys.executable, "-c",
        "import sys; import kronos_ops.modelscope_loader; "
        "assert not any(k.startswith(('modelscope', 'modelscope_hub')) for k in sys.modules)"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_missing_optional_dependency_has_an_install_hint(monkeypatch):
    def missing_worker(command, **kwargs):
        arguments = json.loads(command[3])
        Path(arguments["result_file"]).write_text(json.dumps({"missing_dependency": True}))
    monkeypatch.setattr(loader.subprocess, "run", missing_worker)
    with pytest.raises(ImportError, match=r"kronos-next\[modelscope\]"):
        loader._download_snapshot("AI-ModelScope/Kronos-small", revision="master", cache_dir=None)


def test_real_sdk_disables_metadata_probes_and_stored_auth_without_mutating_parent(tmp_path, monkeypatch):
    sdk = pytest.importorskip("modelscope_hub")
    from modelscope_hub._download import DownloadManager
    import requests
    from kronos_ops import _modelscope_download as worker

    monkeypatch.setenv("MODELSCOPE_DOWNLOAD_INTRA_CLOUD", "true")
    monkeypatch.setenv("INTRA_CLOUD_ACCELERATION", "true")
    monkeypatch.setenv("MODELSCOPE_DOWNLOAD_INTER_CLOUD_REGIONS", "parent-region")
    monkeypatch.setenv("INTER_CLOUD_ACCELERATION_REGIONS", "parent-legacy-region")
    monkeypatch.setenv("MODELSCOPE_ENDPOINT", "https://unused.invalid")
    monkeypatch.setenv("MODELSCOPE_API_TOKEN", "parent-token-must-not-be-used")
    original_environment = os.environ.copy()
    calls = []

    def forbidden_probe(*args, **kwargs):
        pytest.fail("Anonymous public downloads must not probe metadata or authenticate")

    monkeypatch.setattr(DownloadManager, "_detect_region", forbidden_probe)
    monkeypatch.setattr(requests.Session, "request", forbidden_probe)

    def download(api, repo_id, repo_type, **kwargs):
        assert api._config.endpoint == "https://modelscope.cn"
        assert api._config.token == ""
        assert api._config._token_overridden
        assert not Path(os.environ["NETRC"]).exists()
        headers = api.downloader._build_download_headers()
        assert "x-aliyun-region-id" not in headers
        assert api.downloader._get_inter_cloud_regions() == []
        assert api.legacy._token == ""
        calls.append((repo_id, repo_type, kwargs))
        return tmp_path / "public-snapshot"

    monkeypatch.setattr(sdk.HubApi, "download_repo", download)
    real_run = subprocess.run

    def run(command, **kwargs):
        if command[:2] != [sys.executable, "-I"]:
            return real_run(command, **kwargs)
        check, env, stdout = kwargs["check"], kwargs["env"], kwargs["stdout"]
        assert command[:2] == [sys.executable, "-I"]
        assert Path(command[2]).name == "_modelscope_download.py"
        assert check and stdout is sys.stderr
        # Run the actual worker and pinned SDK setup under the exact child
        # settings, while refusing all requests. No process-wide setting leaks.
        with monkeypatch.context() as child:
            for key, value in env.items():
                child.setenv(key, value)
            worker.download(json.loads(command[3]))

    monkeypatch.setattr(loader.subprocess, "run", run)
    result = loader._download_snapshot("AI-ModelScope/Kronos-small",
                                      revision="explicit-revision", cache_dir=str(tmp_path / "cache"))
    assert result == str(tmp_path / "public-snapshot")
    assert os.environ == original_environment
    assert calls == [("AI-ModelScope/Kronos-small", "model", {
        "revision": "explicit-revision", "cache_dir": str(tmp_path / "cache"),
        "allow_patterns": ["config.json", "model.safetensors"],
    })]


def test_real_sdk_downloads_artifacts_without_credential_fallback_or_discovery(tmp_path, monkeypatch):
    sdk = pytest.importorskip("modelscope_hub")
    from modelscope_hub._download import DownloadManager
    import requests
    from urllib3.response import HTTPResponse
    from kronos_ops import _modelscope_download as worker

    fixture_netrc = tmp_path / "fixture-netrc"
    fixture_netrc.write_text("machine modelscope.cn login fixture_user password fixture_password\n")
    monkeypatch.setenv("NETRC", str(fixture_netrc))
    request = requests.Request("GET", "https://modelscope.cn/api/v1/models/example")
    # Demonstrate that the parent's fixture credential would otherwise be used.
    with requests.Session() as session:
        assert "Authorization" in session.prepare_request(request).headers
    monkeypatch.setenv("MODELSCOPE_API_TOKEN", "fixture-token-must-not-be-used")
    monkeypatch.setenv("MODELSCOPE_ENDPOINT", "https://unused.invalid")
    monkeypatch.setenv("MODELSCOPE_DOMAIN", "unused.invalid")
    monkeypatch.setenv("MODELSCOPE_HOME", str(tmp_path / "must-not-read-config"))
    monkeypatch.setenv("MODELSCOPE_DOWNLOAD_INTRA_CLOUD", "true")
    monkeypatch.setenv("INTRA_CLOUD_ACCELERATION", "true")
    monkeypatch.setenv("MODELSCOPE_DOWNLOAD_INTER_CLOUD_REGIONS", "parent-region")
    monkeypatch.setenv("INTER_CLOUD_ACCELERATION_REGIONS", "parent-legacy-region")
    original_environment = os.environ.copy()

    def forbidden(*args, **kwargs):
        pytest.fail("Public downloads must not read credentials or discover metadata/peer routes")

    monkeypatch.setattr(sdk.HubConfig, "load_token", forbidden)
    monkeypatch.setattr(sdk.HubConfig, "load_cookies", forbidden)
    monkeypatch.setattr("modelscope_hub.api.get_default_config", forbidden)
    monkeypatch.setattr("modelscope_hub._legacy_api.get_default_config", forbidden)
    monkeypatch.setattr(DownloadManager, "_detect_region", forbidden)
    monkeypatch.setattr(DownloadManager, "_probe_redirect_url", forbidden)

    payloads = {"config.json": b'{"fixture":true}\n',
                "model.safetensors": b"offline-download-fixture-only"}
    listing = [{"Path": name, "Type": "blob", "Size": len(payload),
                "Sha256": hashlib.sha256(payload).hexdigest()}
               for name, payload in payloads.items()]
    listing += [{"Path": name, "Type": "blob", "Size": 12}
                for name in ("README.md", "remote.py", "model.pt")]
    requested_files, listing_requests = [], []

    def transport(adapter, prepared, **kwargs):
        # Leave HubApi, listing, filtering, request preparation and the actual
        # downloader intact; replace only the final HTTP transport boundary.
        url = urlparse(prepared.url)
        assert prepared.method == "GET"
        assert url.scheme == "https" and url.hostname == "modelscope.cn"
        assert not {"authorization", "cookie", "x-aliyun-region-id"}.intersection(
            key.lower() for key in prepared.headers)
        query = parse_qs(url.query)
        assert query["Revision"] == ["release/v1.0"]
        if url.path == "/api/v1/models/AI-ModelScope/Kronos-small/repo/files":
            listing_requests.append(prepared.url)
            payload = json.dumps({"Code": 200, "Data": {"Files": listing}}).encode()
        elif url.path == "/api/v1/models/AI-ModelScope/Kronos-small/repo":
            filename = query["FilePath"][0]
            assert filename in payloads
            requested_files.append(filename)
            payload = payloads[filename]
        else:
            pytest.fail(f"Unexpected SDK request path: {url.path}")
        response = requests.Response()
        response.status_code = 200
        response.url, response.request = prepared.url, prepared
        response.headers["Content-Length"] = str(len(payload))
        response.raw = HTTPResponse(body=io.BytesIO(payload), preload_content=False,
                                    headers=response.headers, status=200)
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", transport)
    real_run = subprocess.run

    def run(command, **kwargs):
        if command[:2] != [sys.executable, "-I"]:
            return real_run(command, **kwargs)
        with monkeypatch.context() as child:
            for key, value in kwargs["env"].items():
                child.setenv(key, value)
            worker.download(json.loads(command[3]))

    monkeypatch.setattr(loader.subprocess, "run", run)
    snapshot = Path(loader._download_snapshot("AI-ModelScope/Kronos-small",
                    revision="release/v1.0", cache_dir=str(tmp_path / "cache")))
    assert len(listing_requests) == 1
    assert sorted(requested_files) == sorted(payloads)
    assert all((snapshot / name).read_bytes() == payload for name, payload in payloads.items())
    assert all(not (snapshot / name).exists() for name in ("README.md", "remote.py", "model.pt"))
    assert os.environ == original_environment


def test_embedded_runtime_hashes_equal_committed_evidence_manifests():
    root = Path(__file__).resolve().parents[1]
    seen = set()
    for name in ("checkpoint-manifest.json", "checkpoint-manifest-mini.json", "checkpoint-manifest-base.json"):
        for artifact in json.loads((root / "evidence" / name).read_text())["artifacts"]:
            model_name = artifact["repo_id"].split("/")[-1]
            expected = {"revision": artifact["revision"], "files": {
                f["path"]: {"sha256": f["sha256"], "size_bytes": f["size_bytes"]}
                for f in artifact["files"] if f["path"] in ("config.json", "model.safetensors")}}
            assert loader._ARTIFACTS[model_name] == expected
            seen.add(model_name)
    assert set(loader._ARTIFACTS) == seen


def test_verified_pair_loads_real_native_modules_and_explicit_revisions(tmp_path, monkeypatch):
    model, tokenizer, _, calls = snapshots(tmp_path, monkeypatch)
    loaded, encoded = loader.load_modelscope_pair(cache_dir=tmp_path / "cache",
                                                  model_revision="model-commit", tokenizer_revision="tok-commit")
    for expected, actual in ((model, loaded), (tokenizer, encoded)):
        assert not actual.training
        for key, value in expected.state_dict().items():
            assert torch.equal(value, actual.state_dict()[key])
    assert [item[1]["revision"] for item in calls] == ["model-commit", "tok-commit"]


@pytest.mark.parametrize("role", ["Kronos-small", "Kronos-Tokenizer-base"])
@pytest.mark.parametrize("filename", ["config.json", "model.safetensors"])
def test_a_modified_mirror_file_is_refused_before_any_model_load(tmp_path, monkeypatch, role, filename):
    from model import Kronos
    _, _, files, _ = snapshots(tmp_path, monkeypatch)
    path = files[role] / filename
    payload = bytearray(path.read_bytes())
    payload[-1] ^= 1
    path.write_bytes(payload)
    def unexpected(*args, **kwargs):
        pytest.fail("A model must not load until both snapshots have matched")
    monkeypatch.setattr(Kronos, "from_pretrained", unexpected)
    with pytest.raises(ValueError, match="does not match"):
        loader.load_modelscope_pair()


def test_verified_private_copy_is_independent_of_later_cache_changes(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    model, _ = tiny_pair()
    model.save_pretrained(source)
    expected = record(source)
    loader._copy_verified(source, target, expected)
    (source / "config.json").write_text("{}")
    assert hashlib.sha256((target / "config.json").read_bytes()).hexdigest() == expected["files"]["config.json"]["sha256"]


@pytest.mark.parametrize("name", [None, [], "unknown", "../Kronos-small"])
def test_unknown_pair_is_rejected_without_provider_import(name):
    with pytest.raises(ValueError, match="model_name"):
        loader.load_modelscope_pair(name)


@pytest.mark.parametrize("revision", [None, "", " ", 3, "/tmp/outside", "../outside",
                                     "branch/../../outside", "a//b", "./main", "a/./b",
                                     "a/", "C:/outside", "a\\..\\outside", "a\x00b"])
def test_invalid_revision_is_rejected(revision):
    with pytest.raises(ValueError, match="revisions"):
        loader.load_modelscope_pair(model_revision=revision)


def test_slash_separated_branch_name_is_supported(tmp_path, monkeypatch):
    _, _, _, calls = snapshots(tmp_path, monkeypatch)
    loader.load_modelscope_pair(model_revision="release/v1.0", tokenizer_revision="tok/branch")
    assert [item[1]["revision"] for item in calls] == ["release/v1.0", "tok/branch"]
