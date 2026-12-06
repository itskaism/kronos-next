"""Shared helpers of the Rust parity harness and the Python benchmark.

Checkpoints are the pinned revisions of ``evidence/checkpoint-manifest.json``, read from the local
Hugging Face cache only (no network); their ``config.json`` and ``model.safetensors`` hashes are
checked against the manifest before use.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODEL_REPO = "NeoQuasar/Kronos-small"
TOKENIZER_REPO = "NeoQuasar/Kronos-Tokenizer-base"
CHECKED_FILES = ("config.json", "model.safetensors")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_entry(repo_id: str) -> dict:
    manifest = json.loads((REPO_ROOT / "evidence" / "checkpoint-manifest.json").read_text())
    for artifact in manifest["artifacts"]:
        if artifact["repo_id"] == repo_id:
            return artifact
    raise SystemExit(f"{repo_id} is not in evidence/checkpoint-manifest.json")


def resolve_checkpoint(repo_id: str, override: str | None) -> dict:
    """Return the folder, revision and checked hashes of one pinned checkpoint."""
    entry = _manifest_entry(repo_id)
    if override:
        folder = Path(override)
    else:
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(repo_id, revision=entry["revision"], local_files_only=True))
    expected = {item["path"]: item["sha256"] for item in entry["files"]}
    hashes = {}
    for name in CHECKED_FILES:
        actual = _sha256(folder / name)
        if actual != expected[name]:
            raise SystemExit(f"{repo_id} {name}: sha256 {actual} does not match the manifest")
        hashes[name] = actual
    return {"repo_id": repo_id, "revision": entry["revision"], "dir": str(folder), "sha256": hashes}


def load_models(model_dir: str, tokenizer_dir: str):
    from model import Kronos, KronosTokenizer

    model = Kronos.from_pretrained(model_dir).eval()
    tokenizer = KronosTokenizer.from_pretrained(tokenizer_dir).eval()
    return model, tokenizer


def synthetic_bars(length: int):
    from tests.data.synthetic_financial import synthetic_bars as bars

    return bars(length)
