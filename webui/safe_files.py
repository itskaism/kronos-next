"""Safe file selection helpers for the local Kronos Web UI.

The browser should exchange opaque file IDs, not arbitrary server paths. These
helpers keep all selectable data files inside the configured data directory and
support legacy absolute paths only when they resolve inside that same directory.
"""

from __future__ import annotations

import os
import bisect
import math
import re
from pathlib import Path
from typing import Iterable

from kronos_ops.qdm_dataset import get_qdm_dataset, is_qdm_file_id, resolve_qdm_file
from finetune.utils.exact_resume import json_digest
from kronos_ops.local_io import parse_json_strict, read_regular_text_nofollow, scan_regular_file_nofollow
from model.timeframes import TIMEFRAME_NAMES, TIMEFRAME_IDS

SUPPORTED_DATA_EXTENSIONS = {".csv", ".feather"}
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
        return True
    except ValueError:
        return False


def format_file_size(size_bytes: int) -> str:
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def _training_manifest(path: Path, data_dir: str | Path) -> dict | None:
    base = Path(data_dir).expanduser().resolve()
    relative = path.relative_to(base).as_posix()
    if not relative.startswith("training/"):
        return None
    try:
        parts = relative.split("/")
        historical = re.fullmatch(r"training/[0-9a-f]{32}/bars\.csv", relative) is not None
        unified = (len(parts) == 4 and parts[0] == "training"
                   and re.fullmatch(r"[0-9a-f]{32}", parts[1]) is not None
                   and parts[2] in TIMEFRAME_NAMES and parts[3] == "bars.csv")
        if not historical and not unified:
            raise ValueError
        # These helpers pin every ancestor and the regular file with O_NOFOLLOW;
        # a symlink replacement must never become a generic CSV fallback.
        manifest = parse_json_strict(read_regular_text_nofollow(path.with_name("provenance.json")))
        identity = manifest.pop("identity")
        if (manifest.get("schema_version") not in ((2, 3) if unified else (1,))
                or manifest.get("file_id") != relative or json_digest(manifest) != identity
                or not isinstance(manifest.get("contract"), dict)):
            raise ValueError
        if unified:
            name = parts[2]
            parent = parse_json_strict(read_regular_text_nofollow(path.parent.parent / "provenance.json"))
            parent_identity = parent.pop("identity")
            if (parent.get("schema_version") != manifest["schema_version"] or json_digest(parent) != parent_identity
                    or manifest.get("parent_identity") != parent_identity
                    or name not in parent.get("timeframes", [])
                    or manifest.get("timeframe") != name or manifest.get("timeframe_id") != TIMEFRAME_IDS[name]):
                raise ValueError
            frame = parent["frames"][name]
            expected = {**frame, "schema_version": parent["schema_version"], "source_sha256": parent["source_sha256"],
                        "quote_basis": parent["quote_basis"], "parent_identity": parent_identity,
                        "test_labels_used_for_training": False, "automatic_promotion": False}
            if manifest != expected:
                raise ValueError
        return {**manifest, "identity": identity}
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError("Curated dataset is unpublished or changed") from exc


def training_provenance(path: Path, data_dir: str | Path) -> dict | None:
    manifest = _training_manifest(path, data_dir)
    if manifest is not None:
        try:
            scan_regular_file_nofollow(path, expected_sha256=manifest["sha256"])
            if _training_manifest(path, data_dir) != manifest:
                raise ValueError("Curated provenance changed while reading")
        except (OSError, ValueError) as exc:
            raise ValueError("Curated dataset is unpublished or changed") from exc
    return manifest


def _indexed_layout(manifest):
    """Validate committed sparse metadata before allocating any row buffers."""
    import pandas as pd

    columns = ["timestamps", "open", "high", "low", "close"]
    summary, index = manifest["summary"], manifest["byte_index"]
    rows, size, header = manifest["rows"], index["file_bytes"], index["header_bytes"]
    if (type(rows) is not int or rows < 1 or summary["rows"] != rows
            or summary["columns"] != columns or summary["prediction_columns"] != columns[1:]
            or type(size) is not int or type(header) is not int or not 0 < header <= 4096
            or size <= header or index["stride"] != 4096):
        raise ValueError("Invalid curated byte index")
    records = index["records"]
    if not isinstance(records, list) or len(records) != (rows + 4095) // 4096:
        raise ValueError("Invalid curated byte index coverage")
    times, offsets = [], []
    for block, record in enumerate(records):
        offset = record["offset"]
        stamp = pd.Timestamp(record["timestamp"])
        if (type(record["row"]) is not int or record["row"] != block * 4096
                or type(offset) is not int or not header <= offset < size
                or (offsets and offset <= offsets[-1]) or pd.isna(stamp)
                or stamp.tzinfo is None or stamp.utcoffset().total_seconds() != 0
                or (times and stamp <= times[-1])):
            raise ValueError("Invalid curated byte index record")
        offsets.append(offset)
        times.append(stamp)
    start, end = pd.Timestamp(summary["start_date"]), pd.Timestamp(summary["end_date"])
    if (offsets[0] != header or start != times[0] or pd.isna(end) or end < times[-1]
            or end.tzinfo is None or end.utcoffset().total_seconds() != 0):
        raise ValueError("Invalid curated summary")
    prices = summary["price_range"]
    if (any(type(prices[key]) not in (float, int) or not math.isfinite(prices[key]) for key in ("min", "max"))
            or prices["min"] > prices["max"]):
        raise ValueError("Invalid curated price range")
    return summary, index, times, offsets


def read_training_frame(file_id, data_dir, *, window=None):
    """Verify v2 once; retain only a bounded indexed region of the hashed stream.

    Returns (manifest, CSV bytes or None, global row offset, effective sizes).
    Non-v2 selections return None for the existing historical/ordinary path.
    """
    import pandas as pd
    try:
        from .windowing import validate_prediction_size
    except ImportError:
        from windowing import validate_prediction_size

    base = Path(data_dir).expanduser().resolve()
    candidate = Path(str(file_id)).expanduser()
    path = candidate if candidate.is_absolute() else base / candidate
    relative = path.relative_to(base) if _is_relative_to(path, base) else None
    if relative is None or not relative.parts or relative.parts[0] != "training":
        resolved = path.resolve()
        if _is_relative_to(resolved, base):
            parts = resolved.relative_to(base).parts
            if len(parts) == 4 and parts[0] == "training":
                raise ValueError("Select the canonical curated dataset identifier")
        return None
    manifest = _training_manifest(path, base)
    if manifest["schema_version"] not in (2, 3):
        return None
    try:
        summary, index, times, offsets = _indexed_layout(manifest)
        effective = None
        first_row = 0
        retained = bytearray()
        header_bytes = bytearray()
        start = stop = 0
        if window is not None:
            lookback = window.get("lookback")
            horizon = window.get("pred_len")
            lookback = manifest["lookback"] if lookback is None else lookback
            horizon = manifest["horizon"] if horizon is None else horizon
            validate_prediction_size(lookback, horizon, window.get("sample_count", 1))
            effective = (lookback, horizon)
            if window.get("start_date"):
                target = pd.Timestamp(window["start_date"])
                if pd.isna(target):
                    raise ValueError("Invalid prediction start date")
                target = target.tz_localize("UTC") if target.tzinfo is None else target.tz_convert("UTC")
                first_block = max(0, bisect.bisect_right(times, target) - 1)
                # The target can be anywhere in this block. Retain enough whole
                # following blocks for context+targets without parsing the rest.
                end_row = min(manifest["rows"], (first_block + 1) * 4096 + lookback + horizon)
                end_block = (end_row + 4095) // 4096
                stop = offsets[end_block] if end_block < len(offsets) else index["file_bytes"]
            else:
                first_block = max(0, manifest["rows"] - max(lookback, 2)) // 4096
                stop = index["file_bytes"]
            first_row = first_block * 4096
            start = offsets[first_block]
            retained_rows = min(manifest["rows"], first_row + 8192 + lookback + horizon) - first_row
            if stop - start > retained_rows * 1024:
                raise ValueError("Curated indexed window exceeds canonical row byte bound")

        def collect(offset, chunk):
            if window is None:
                return
            end = offset + len(chunk)
            if offset < index["header_bytes"]:
                header_bytes.extend(chunk[:min(len(chunk), index["header_bytes"] - offset)])
            if offset < stop and end > start:
                retained.extend(chunk[max(0, start - offset):min(len(chunk), stop - offset)])

        scan_regular_file_nofollow(path, collect if window is not None else None,
                                  expected_sha256=manifest["sha256"], expected_size=index["file_bytes"])
        if _training_manifest(path, base) != manifest:
            raise ValueError("Curated provenance changed while reading")
        payload = None
        if window is not None:
            if len(header_bytes) != index["header_bytes"] or len(retained) != stop - start:
                raise ValueError("Curated window bytes do not match its index")
            lines = retained.splitlines(keepends=True)
            expected_rows = (index["records"][end_block]["row"] - first_row
                             if window.get("start_date") and end_block < len(offsets)
                             else manifest["rows"] - first_row)
            if len(lines) != expected_rows or any(len(line) > 1024 for line in lines):
                raise ValueError("Curated row boundaries do not match its index")
            position = start
            for relative_row, line in enumerate(lines):
                global_row = first_row + relative_row
                if not line.endswith(b"\n") and global_row != manifest["rows"] - 1:
                    raise ValueError("Curated row is truncated before the end of the file")
                if global_row % 4096 == 0:
                    record = index["records"][global_row // 4096]
                    if position != record["offset"] or line.split(b",", 1)[0].decode("ascii") != record["timestamp"]:
                        raise ValueError("Curated timestamps do not match its index")
                position += len(line)
            payload = bytes(header_bytes + retained)
        return manifest, payload, first_row, effective
    except (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise ValueError("Curated dataset is unpublished or changed, or prediction window is invalid") from exc


def resolve_data_file_id(file_id: str | Path, data_dir: str | Path = DEFAULT_DATA_DIR,
                         *, verify_curated_bytes: bool = True) -> Path:
    """Resolve a browser-provided file ID to a real file inside data_dir.

    Raises ValueError for traversal attempts, unsupported extensions, missing
    files, or absolute paths outside the allowed data directory.

    Listings may inspect declared curated provenance without hashing CSV bytes.
    Load/predict callers keep full verification enabled.
    """
    if file_id is None or str(file_id).strip() == "":
        raise ValueError("File id cannot be empty")

    base = Path(data_dir).expanduser().resolve()
    candidate = Path(str(file_id)).expanduser()
    lexical = candidate if candidate.is_absolute() else base / candidate
    provenance = training_provenance if verify_curated_bytes else _training_manifest
    verified_training = None
    if _is_relative_to(lexical, base):
        requested = lexical.relative_to(base)
        if requested.parts and requested.parts[0] == "qdm-ticks":
            raise ValueError("Raw ticks must be aggregated before forecasting")
        if requested.parts and requested.parts[0] == "training":
            provenance(lexical, base)
            verified_training = lexical
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (base / candidate).resolve()

    relative = resolved.relative_to(base) if _is_relative_to(resolved, base) else None
    if relative is not None and any(part.startswith(".qdm-") for part in relative.parts):
        raise ValueError("Unpublished managed artifacts are not selectable")
    if relative is not None and is_qdm_file_id(relative.as_posix()):
        return resolve_qdm_file(relative.as_posix(), base)
    if relative is not None and relative.parts and relative.parts[0] == "qdm-ticks":
        raise ValueError("Raw ticks must be aggregated before forecasting")
    if (relative is not None and relative.parts and relative.parts[0] == "training"
            and resolved != verified_training):
        provenance(resolved, base)
    if not _is_relative_to(resolved, base):
        raise ValueError("Data file must be inside the configured data directory")
    if resolved.suffix.lower() not in SUPPORTED_DATA_EXTENSIONS:
        raise ValueError(f"Unsupported file format: {resolved.suffix or '(none)'}")
    if not resolved.is_file():
        raise ValueError("Data file not found")
    return resolved


def data_file_id(path: str | Path, data_dir: str | Path = DEFAULT_DATA_DIR) -> str:
    """Return the stable browser-facing ID for a file inside data_dir."""
    base = Path(data_dir).expanduser().resolve()
    resolved = Path(path).expanduser().resolve()
    if not _is_relative_to(resolved, base):
        raise ValueError("Data file must be inside the configured data directory")
    return resolved.relative_to(base).as_posix()


def iter_data_files(data_dir: str | Path = DEFAULT_DATA_DIR) -> Iterable[Path]:
    base = Path(data_dir).expanduser().resolve()
    if not base.exists():
        return []
    files = []
    for root, directories, names in os.walk(base, followlinks=False):
        directories[:] = [
            name for name in directories
            if not name.startswith(".qdm-")
            and not is_qdm_file_id((Path(root) / name).relative_to(base).as_posix())
            and name != "qdm-ticks"
        ]
        for name in names:
            path = Path(root) / name
            try:
                if path.suffix.lower() in SUPPORTED_DATA_EXTENSIONS and path.is_file():
                    resolve_data_file_id(path, base, verify_curated_bytes=False)
                    files.append(path)
            except (OSError, RuntimeError, ValueError):
                continue
    try:
        managed = get_qdm_dataset(base)
        if managed:
            files.append(base / managed["file_id"])
    except ValueError:
        # A changed generation must never fall back to generic CSV loading.
        pass
    return sorted(set(files))


def list_data_files(data_dir: str | Path = DEFAULT_DATA_DIR) -> list[dict[str, str]]:
    """List names/sizes and check declared provenance, not curated CSV contents."""
    files = []
    for path in iter_data_files(data_dir):
        try:
            file_id = data_file_id(path, data_dir)
            size = format_file_size(path.stat().st_size)
        except (OSError, RuntimeError, ValueError):
            continue
        files.append(
            {
                "id": file_id,
                # Keep path as the opaque id for older frontend code while no
                # longer exposing absolute filesystem paths.
                "path": file_id,
                "name": (f"XAUUSD curated bars · {' · '.join(file_id.split('/')[1:-1])}"
                         if file_id.startswith("training/") else path.name),
                "size": size,
            }
        )
    return files
