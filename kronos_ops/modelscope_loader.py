"""Optional ModelScope downloads checked against the released Hugging Face bytes.

Only config.json and safetensors are used. Mirror model cards or Python code
are never loaded. Importing this module does not import ModelScope or PyTorch.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

# Runtime subset of the evidence manifests, checked for drift by a unit test.
_ARTIFACTS = {'Kronos-Tokenizer-2k': {'files': {'config.json': {'sha256': '0b30a443affb03e05a876a083857de9164f899feb7b4d261da02c485c9a3e3b6',
                                                   'size_bytes': 301},
                                   'model.safetensors': {'sha256': 'b97ec46b3b72160509e289183eaf7bdf5f0dac5bb9b49522f6d46638a99a8717',
                                                         'size_bytes': 15842376}},
                         'revision': '26966d0035065a0cae0ebad7af8ece35bc1fb51c'},
 'Kronos-Tokenizer-base': {'files': {'config.json': {'sha256': '2366e7ccfec76cbc19cf3c4c1b9c5d901be336ca1e83f2d2292c9bff381b77a2',
                                                     'size_bytes': 301},
                                     'model.safetensors': {'sha256': '59d85f6af76a2c3b8240ea06cb21db4213b4eeca053f246b23e29cf832fc6bee',
                                                           'size_bytes': 15842368}},
                           'revision': '0e0117387f39004a9016484a186a908917e22426'},
 'Kronos-base': {'files': {'config.json': {'sha256': '77ebc3038b647709b92be002f801d72e1a385f4c8c2c5aa1cc6cf21fcfe44eb2',
                                           'size_bytes': 228},
                           'model.safetensors': {'sha256': 'abff193acab6db1a0368e9773e75799d11403b6d054ee6d5f0a11aeabc5f4b83',
                                                 'size_bytes': 409264008}},
                 'revision': '2b554741eca47781b64468546e77fef3e85130e6'},
 'Kronos-mini': {'files': {'config.json': {'sha256': '70daca2cb11e3a979dd6b8ac12ee08e2aace877acf28f5b8dfb4fe5609736201',
                                           'size_bytes': 225},
                           'model.safetensors': {'sha256': 'a7d5f37e2e9fbd9891f7d7d4f72574512dd1f704fee14223e0a8cd0fbf54197c',
                                                 'size_bytes': 16440776}},
                 'revision': 'f4e68697d9d5aed55cef5c96aabc3376bcad9f81'},
 'Kronos-small': {'files': {'config.json': {'sha256': '5e0f6a605d5f81b5c9b559fe5cf716a1acb041c744e6f41bd05b097b7a685396',
                                            'size_bytes': 228},
                            'model.safetensors': {'sha256': 'b082dfcbd8e8c142a725c8bbb99781802f38fec81210e13479effb32b3c3e020',
                                                  'size_bytes': 98980656}},
                  'revision': '901c26c1332695a2a8f243eb2f37243a37bea320'}}
_PAIRS = {'Kronos-base': 'Kronos-Tokenizer-base',
 'Kronos-mini': 'Kronos-Tokenizer-2k',
 'Kronos-small': 'Kronos-Tokenizer-base'}


def _download_snapshot(repo_id, *, revision, cache_dir):
    # The SDK enables cloud-region discovery by default. Its server-provided
    # discovery URL may be an instance metadata service. Disable discovery in
    # a child environment so concurrent callers' process settings never change.
    with tempfile.TemporaryDirectory(prefix="kronos-modelscope-provider-") as temporary:
        result_file = Path(temporary) / "snapshot.json"
        environment = os.environ.copy()
        environment.update({
            "MODELSCOPE_DOWNLOAD_INTRA_CLOUD": "false",
            "INTRA_CLOUD_ACCELERATION": "false",
            "MODELSCOPE_DOWNLOAD_INTER_CLOUD_REGIONS": "",
            "INTER_CLOUD_ACCELERATION_REGIONS": "",
            "MODELSCOPE_API_TOKEN": "",
            "MODELSCOPE_CLOUD_USERNAME": "unknown",
            "MODELSCOPE_CLOUD_ENVIRONMENT": "custom",
            "NETRC": str(Path(temporary) / "unused-netrc"),
        })
        arguments = {"repo_id": repo_id, "revision": revision, "cache_dir": cache_dir,
                     "result_file": str(result_file), "config_dir": temporary}
        subprocess.run([
            sys.executable, "-I", str(Path(__file__).with_name("_modelscope_download.py")),
            json.dumps(arguments),
        ], check=True, env=environment, stdout=sys.stderr)
        result = json.loads(result_file.read_text(encoding="utf-8"))
        if result == {"missing_dependency": True}:
            raise ImportError("ModelScope loading requires pip install 'kronos-next[modelscope]'")
        if not isinstance(result, str):
            raise RuntimeError("ModelScope worker returned an invalid snapshot path")
        return result


def _copy_verified(source, destination, expected):
    """Copy and hash the exact bytes that will be loaded, not a mutable cache path."""
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True)
    for filename, record in expected["files"].items():
        digest, size = hashlib.sha256(), 0
        try:
            with (source / filename).open("rb") as incoming, (destination / filename).open("wb") as outgoing:
                while chunk := incoming.read(1024 * 1024):
                    size += len(chunk)
                    if size > record["size_bytes"]:
                        raise ValueError(f"ModelScope {filename} size differs from the pinned artifact")
                    digest.update(chunk)
                    outgoing.write(chunk)
        except OSError as exc:
            raise ValueError(f"ModelScope snapshot requires readable {filename}") from exc
        if size != record["size_bytes"] or digest.hexdigest() != record["sha256"]:
            raise ValueError(f"ModelScope {filename} does not match the pinned Hugging Face artifact")


def load_modelscope_pair(model_name="Kronos-small", *, cache_dir=None,
                         model_revision="master", tokenizer_revision="master"):
    """Return a native ``(model, tokenizer)`` loaded in eval mode on the CPU.

    ``model_name`` selects a released mini, small or base pair. ModelScope's
    revision names select downloads; exact hashes from the pinned Hugging Face
    manifests decide whether those downloads are accepted. A mismatch fails
    before either model is constructed. No pickle weights or remote code run.

    A temporary private copy avoids loading a cache file that changes after its
    hash was checked. It is removed after loading. Keep sufficient temporary
    disk space for the selected pair. Loading is not a publisher authentication
    or model-quality claim; it verifies only config and weight identity.
    """
    if not isinstance(model_name, str) or model_name not in _PAIRS:
        raise ValueError("model_name must be Kronos-mini, Kronos-small or Kronos-base")
    for revision in (model_revision, tokenizer_revision):
        if (not isinstance(revision, str) or not revision.strip()
                or any(character in revision for character in ("\\", ":", "\x00"))
                or any(part in ("", ".", "..") for part in revision.split("/"))):
            raise ValueError("ModelScope revisions must be nonempty relative names without path traversal")
    tokenizer_name = _PAIRS[model_name]
    with tempfile.TemporaryDirectory(prefix="kronos-modelscope-") as temporary:
        local = Path(temporary)
        for name, revision, role in [(model_name, model_revision, "model"),
                                     (tokenizer_name, tokenizer_revision, "tokenizer")]:
            snapshot = _download_snapshot("AI-ModelScope/" + name, revision=revision,
                                          cache_dir=None if cache_dir is None else str(cache_dir))
            _copy_verified(snapshot, local / role, _ARTIFACTS[name])
        from model import Kronos, KronosTokenizer
        model = Kronos.from_pretrained(local / "model", strict=True).eval()
        tokenizer = KronosTokenizer.from_pretrained(local / "tokenizer", strict=True).eval()
    return model, tokenizer
