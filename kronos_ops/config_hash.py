from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .local_io import parse_json_strict


def canonical_json_dumps(value: Any) -> str:
    """Serialize JSON-compatible data deterministically for hashing."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def hash_mapping(value: dict[str, Any]) -> str:
    """Hash a JSON-compatible mapping after canonical serialization."""
    return hashlib.sha256(canonical_json_dumps(value).encode("utf-8")).hexdigest()


def load_config_document(path: str | Path) -> Any:
    """Load a YAML or JSON config document into plain Python data."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    text = config_path.read_text(encoding="utf-8")
    suffix = config_path.suffix.lower()
    if suffix == ".json":
        return parse_json_strict(text, label=f"config document at {config_path}")
    if suffix in {".yaml", ".yml"}:
        import yaml

        loaded = yaml.safe_load(text)
        return loaded if loaded is not None else {}
    raise ValueError(f"Unsupported config file type: {config_path.suffix!r}")


def hash_config_file(path: str | Path) -> str:
    """Hash a YAML/JSON config by parsed content, not whitespace or key order."""
    loaded = load_config_document(path)
    if not isinstance(loaded, dict):
        raise ValueError("Config document must be a mapping")
    return hash_mapping(loaded)
