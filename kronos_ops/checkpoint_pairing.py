"""Refuse a predictor and a tokenizer that do not belong together.

A Kronos predictor reads the tokens of the tokenizer it was trained with.  The released pairs are
Kronos-mini with Kronos-Tokenizer-2k, and Kronos-small and Kronos-base with Kronos-Tokenizer-base.
The predictor checks token widths at construction. The project artificial-hedge/dipcatcher reports Kronos-small
loaded with Tokenizer-2k as 2.5 to 6 times worse on its distribution score, with no error and no
warning (their figure, not reproduced here).

Compatibility checks, with an optional content declaration for local exports:

* structure: the tokenizer's ``s1_bits`` and ``s2_bits`` must equal the predictor's.  It cannot tell
  two tokenizers with equal bit widths apart.
* released names: when both sources name released NeoQuasar repositories (a hub id or a hub cache
  path), they must be a released pair.  A fine-tuned or renamed checkpoint is not judged.
* declared state/config: a trained model may bind its encoding tokenizer's
  named tensors and constructor configuration. Older schema 1 declarations bind
  state only. Neither declaration authenticates the author or forecast quality.
"""
from __future__ import annotations

import re
import os
from pathlib import Path

from kronos_ops.checkpoint_manifest import parse_json_strict
from kronos_ops.local_io import read_regular_bytes_nofollow

PUBLISHED_PAIRS = {
    "Kronos-mini": "Kronos-Tokenizer-2k",
    "Kronos-small": "Kronos-Tokenizer-base",
    "Kronos-base": "Kronos-Tokenizer-base",
}
_PUBLISHED = re.compile(r"(?:^|[/\\])(?:models--)?NeoQuasar(?:/|--)(Kronos-[A-Za-z0-9-]+?)(?=$|[/\\])")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_PAIRING_FIELDS = {"schema_version", "digest_algorithm", "model_state_sha256", "tokenizer_state_sha256"}
_CONFIG_FIELDS = {"config_digest_algorithm", "model_config_sha256", "tokenizer_config_sha256"}


def _validate_declaration(record):
    if not isinstance(record, dict) or type(record.get("schema_version")) is not int or record["schema_version"] not in (1, 2):
        raise ValueError("Invalid checkpoint_pairing declaration in training_options.json")
    version = record["schema_version"]
    fields = _PAIRING_FIELDS | (_CONFIG_FIELDS if version == 2 else set())
    hashes = ["model_state_sha256", "tokenizer_state_sha256"]
    if version == 2:
        hashes += ["model_config_sha256", "tokenizer_config_sha256"]
    if (set(record) != fields
            or record["digest_algorithm"] != "named_tensors_sha256_v1"
            or (version == 2 and record["config_digest_algorithm"] != "constructor_config_sha256_v1")
            or any(not isinstance(record[name], str) or _SHA256.fullmatch(record[name]) is None
                   for name in hashes)):
        raise ValueError("Invalid checkpoint_pairing declaration in training_options.json")
    return dict(record)


def load_pairing_declaration(directory):
    """Read an optional local training sidecar; absence keeps the legacy contract."""
    path = Path(directory) / "training_options.json"
    if not os.path.lexists(path):
        return None
    try:
        payload = read_regular_bytes_nofollow(path, max_bytes=1024 * 1024)
    except OSError as exc:
        raise ValueError("training_options.json must be a stable regular file.") from exc
    if payload is None:
        raise ValueError("training_options.json must be a stable regular file.")
    try:
        options = parse_json_strict(payload.decode("utf-8"), label="training_options.json")
    except UnicodeDecodeError as exc:
        raise ValueError("training_options.json must be UTF-8 JSON") from exc
    if not isinstance(options, dict):
        raise ValueError("training_options.json must contain an object")
    return None if "checkpoint_pairing" not in options else _validate_declaration(options["checkpoint_pairing"])


def bind_local_checkpoint_pairing(module, directory, *, kind):
    """Verify declared local artifact bytes and retain the model's tokenizer binding.

This checks the loaded state, not a path label. It does not authenticate the
sidecar's author. A later fine-tune may change model weights while retaining the
same encoding tokenizer; forecasts record the current model identity separately.
"""
    if kind not in ("model", "tokenizer"):
        raise ValueError("kind must be model or tokenizer")
    record = load_pairing_declaration(directory)
    if record is None:
        return None
    from kronos_ops.state_identity import state_digest, constructor_config_digest

    if state_digest(module) != record[kind + "_state_sha256"]:
        raise ValueError(f"Declared {kind} state does not match the loaded checkpoint")
    if record["schema_version"] == 2 and constructor_config_digest(module) != record[kind + "_config_sha256"]:
        raise ValueError(f"Declared {kind} constructor config does not match the loaded checkpoint")
    if kind == "model":
        module._checkpoint_pairing = record
    return record


def published_name(source) -> str | None:
    """The released NeoQuasar repository that ``source`` names (hub id or hub cache path), else None."""
    if source is None:
        return None
    match = _PUBLISHED.search(str(source))
    return match.group(1) if match else None


def published_pair_problem(model_source, tokenizer_source) -> str | None:
    """Why the two sources are not a released pair; None when they are, or when either is not a released name."""
    model_name, tokenizer_name = published_name(model_source), published_name(tokenizer_source)
    expected = PUBLISHED_PAIRS.get(model_name)
    if expected is None or tokenizer_name not in set(PUBLISHED_PAIRS.values()) or tokenizer_name == expected:
        return None
    return (f"{model_name} was released with {expected}, not with {tokenizer_name}: "
            "a predictor reads only the tokens of its own tokenizer")


def require_pair(model, tokenizer, *, model_source=None, tokenizer_source=None):
    """Raise ``ValueError`` when the predictor and the tokenizer cannot or should not be used together."""
    model_bits = (int(model.s1_bits), int(model.s2_bits))
    tokenizer_bits = (int(tokenizer.s1_bits), int(tokenizer.s2_bits))
    if model_bits != tokenizer_bits:
        raise ValueError(
            "The predictor and the tokenizer use different token widths "
            f"(s1_bits {model_bits[0]} against {tokenizer_bits[0]}, "
            f"s2_bits {model_bits[1]} against {tokenizer_bits[1]}): they were not trained together")
    problem = published_pair_problem(model_source, tokenizer_source)
    if problem:
        raise ValueError(problem)
    record = getattr(model, "_checkpoint_pairing", None)
    if record is None and model_source is not None and Path(model_source).is_dir():
        record = bind_local_checkpoint_pairing(model, model_source, kind="model")
    if record is not None:
        from kronos_ops.state_identity import state_digest, constructor_config_digest

        record = _validate_declaration(record)
        if state_digest(tokenizer) != record["tokenizer_state_sha256"]:
            raise ValueError("The tokenizer state does not match the model's declared training tokenizer")
        if record["schema_version"] == 2 and constructor_config_digest(tokenizer) != record["tokenizer_config_sha256"]:
            raise ValueError("The tokenizer constructor config does not match the model's declared training tokenizer")
    return record
