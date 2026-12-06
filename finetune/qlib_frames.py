"""Data-only storage for the Qlib pipeline's ``{name: DataFrame}`` mappings.

One NumPy ``.npz`` archive holds the numeric arrays and a JSON metadata entry
(names, column labels, dtypes, index). Loading keeps NumPy's default of
refusing object arrays, so reading a file never runs code from it. Frames that
share a schema are stored concatenated, one 2-D array per column dtype, so
large symbol universes stay a handful of archive entries.

Supported frames: unique string column labels with NumPy bool, integer, float,
complex, datetime64 or timedelta64 dtypes, indexed by a timezone-naive
``DatetimeIndex`` or another one-level numeric index.
"""
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FORMAT = "kronos-next-frames"
VERSION = 1
SUFFIX = ".npz"
LEGACY_SUFFIX = ".pkl"
_META_KEY = "meta"
_VALUE_KINDS = frozenset("biufcmM")
_INDEX_KINDS = frozenset("biufmM")


class LegacyFormatError(ValueError):
    """Raised for a dataset file in the old format, which is never loaded."""


def legacy_message(path) -> str:
    return (
        f"{path} is in the old Qlib dataset format, which runs code from the file when it is loaded, "
        "so it is no longer read. Regenerate it with finetune/qlib_data_preprocess.py, or, only if you "
        "created this file yourself, convert it once with:\n"
        f"    python -m finetune.convert_legacy_dataset --i-created-this-file {path}"
    )


def frames_path(directory, stem: str) -> Path:
    """Path of ``<directory>/<stem>.npz``; refuses when only the old ``<stem>.pkl`` exists."""
    path = Path(directory) / f"{stem}{SUFFIX}"
    legacy = path.with_suffix(LEGACY_SUFFIX)
    if not path.exists() and legacy.exists():
        raise LegacyFormatError(legacy_message(legacy))
    return path


def _schema(name, frame):
    if not isinstance(name, str):
        raise ValueError(f"Frame names must be strings, got {name!r}")
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{name!r} is a {type(frame).__name__}, not a DataFrame")
    columns = list(frame.columns)
    if isinstance(frame.columns, pd.MultiIndex) or not all(isinstance(column, str) for column in columns):
        raise ValueError(f"{name!r}: column labels must be strings")
    if len(set(columns)) != len(columns):
        raise ValueError(f"{name!r}: column labels must be unique")
    if frame.columns.name is not None and not isinstance(frame.columns.name, str):
        raise ValueError(f"{name!r}: the column axis name must be a string or None")
    dtypes = []
    for column, dtype in zip(columns, frame.dtypes):
        if not isinstance(dtype, np.dtype) or dtype.kind not in _VALUE_KINDS:
            raise ValueError(f"{name!r}: column {column!r} has unsupported dtype {dtype}")
        dtypes.append(dtype.str)
    index = frame.index
    if isinstance(index, pd.MultiIndex):
        raise ValueError(f"{name!r}: a MultiIndex is not supported")
    if index.name is not None and not isinstance(index.name, str):
        raise ValueError(f"{name!r}: the index name must be a string or None")
    if isinstance(index, pd.DatetimeIndex):
        if index.tz is not None:
            raise ValueError(f"{name!r}: a timezone-aware index is not supported")
        kind = "datetime"
    elif isinstance(index.dtype, np.dtype) and index.dtype.kind in _INDEX_KINDS:
        kind = "array"
    else:
        raise ValueError(f"{name!r}: index dtype {index.dtype} is not supported")
    return {
        "columns": columns,
        "columns_name": frame.columns.name,
        "dtypes": dtypes,
        "index_kind": kind,
        "index_dtype": index.dtype.str,
        "index_name": index.name,
    }


def save_frames(path, frames) -> None:
    """Write a ``{name: DataFrame}`` mapping to ``path`` atomically, keeping its order."""
    path = Path(path)
    schemas, members, entries = [], [], []
    for name, frame in frames.items():
        schema = _schema(name, frame)
        if schema in schemas:
            position = schemas.index(schema)
        else:
            position = len(schemas)
            schemas.append(schema)
            members.append([])
        members[position].append(frame)
        freq = frame.index.freqstr if schema["index_kind"] == "datetime" else None
        entries.append({"name": name, "schema": position, "rows": len(frame), "freq": freq})

    arrays = {}
    for position, (schema, group) in enumerate(zip(schemas, members)):
        arrays[f"s{position}_index"] = np.concatenate([np.asarray(frame.index.values) for frame in group])
        blocks = []
        for dtype in dict.fromkeys(schema["dtypes"]):
            columns = [j for j, column_dtype in enumerate(schema["dtypes"]) if column_dtype == dtype]
            key = f"s{position}_b{len(blocks)}"
            arrays[key] = np.concatenate([frame.iloc[:, columns].to_numpy(dtype=dtype) for frame in group])
            blocks.append({"key": key, "columns": columns})
        schema["blocks"] = blocks

    meta = {"format": FORMAT, "version": VERSION, "schemas": schemas, "frames": entries}
    arrays[_META_KEY] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with open(temporary, "wb") as stream:
            np.savez(stream, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _array(archive, key, dtype, rows, columns=None):
    if key not in archive.files:
        raise ValueError(f"Frames archive is missing {key!r}")
    array = archive[key]
    shape = (rows,) if columns is None else (rows, columns)
    if array.dtype.str != dtype or array.shape != shape:
        raise ValueError(f"Frames archive entry {key!r} does not match its metadata")
    return array


def load_frames(path) -> dict:
    """Read a mapping written by :func:`save_frames`; never runs code from the file."""
    path = Path(path)
    if path.suffix == LEGACY_SUFFIX:
        raise LegacyFormatError(legacy_message(path))
    with open(path, "rb") as stream:
        if stream.read(1) == b"\x80":  # the old format's protocol marker
            raise LegacyFormatError(legacy_message(path))
        if not zipfile.is_zipfile(stream):
            raise ValueError(f"{path} is not a {FORMAT} archive")
        stream.seek(0)
        # NumPy's default refuses object arrays: only plain numeric data is read.
        with np.load(stream) as archive:
            if _META_KEY not in archive.files:
                raise ValueError(f"{path} is not a {FORMAT} archive")
            meta = json.loads(archive[_META_KEY].tobytes().decode("utf-8"))
            if meta.get("format") != FORMAT or meta.get("version") != VERSION:
                raise ValueError(f"{path} is not a {FORMAT} version {VERSION} archive")
            schemas = meta["schemas"]
            totals = [0] * len(schemas)
            for entry in meta["frames"]:
                totals[entry["schema"]] += entry["rows"]
            indexes, blocks = [], []
            for position, schema in enumerate(schemas):
                rows = totals[position]
                indexes.append(_array(archive, f"s{position}_index", schema["index_dtype"], rows))
                blocks.append([
                    _array(archive, block["key"], schema["dtypes"][block["columns"][0]], rows, len(block["columns"]))
                    for block in schema["blocks"]
                ])

    frames = {}
    offsets = [0] * len(schemas)
    for position, schema in enumerate(schemas):
        # One Index per schema; each frame takes a slice of it.
        if schema["index_kind"] == "datetime":
            indexes[position] = pd.DatetimeIndex(indexes[position], name=schema["index_name"])
        else:
            indexes[position] = pd.Index(indexes[position], name=schema["index_name"])
    for entry in meta["frames"]:
        position = entry["schema"]
        schema = schemas[position]
        start = offsets[position]
        stop = offsets[position] = start + entry["rows"]
        index = indexes[position][start:stop]
        if entry["freq"] is not None:
            index = pd.DatetimeIndex(index, freq=entry["freq"])
        columns = pd.Index(schema["columns"], dtype=object, name=schema["columns_name"])
        if len(schema["blocks"]) == 1:
            frame = pd.DataFrame(blocks[position][0][start:stop], index=index, columns=columns)
        else:
            data = {}
            for block, array in zip(schema["blocks"], blocks[position]):
                for offset, column in enumerate(block["columns"]):
                    data[schema["columns"][column]] = array[start:stop, offset]
            frame = pd.DataFrame(data, index=index, columns=columns)
        frames[entry["name"]] = frame
    return frames
