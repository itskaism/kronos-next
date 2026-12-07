#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import stat
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml


_SCHEMA_VERSION = 2
_MANIFEST_KEYS = frozenset(
    {"schema_version", "exceptions", "source_containment", "manifest_hash"}
)
_EXCEPTION_KEYS = frozenset(
    {
        "advisory_id",
        "package",
        "locked_version",
        "fixed_version",
        "review_deadline",
    }
)
_CONTAINMENT_KEYS = frozenset(
    {"advisory_id", "forbidden_api_prefixes", "roots"}
)
_REVIEWED_REFLECTION_FILES = {
    "kronos_ops/checkpoint_pairing.py": "82ebe5601c5ffc0f5c1bc3b5487ce5a64d884a0c4db0063d0ff5e4259ff5740e",
    "kronos_ops/__init__.py": "86ecc9e6239a6d4e33a8b4ec07fe87ba137946742822f91a9b4fd7178352429f",
    "kronos_ops/dukascopy_node/process_owner.py": "bb793478b67a78f7f7034264dc04ba3f88a33918804efa330eead45aebc91852",
    "kronos_ops/experiment_matrix.py": "7f9b8d1c8fbacd5c59c433e305c41ac07c5dd7d1b242f818084628c57ba179f2",
    "kronos_ops/forecast_receipt.py": "3e859828183f305b8b033baa8ab4929a3986db545838ff17438e576eeb813aa3",
    "kronos_ops/local_io.py": "648414df72b6bb2ea9da78a96e5f6ab0994d61776ba4390343b3caf3087d051f",
    "kronos_ops/research_training.py": "14e2727d12358387c19781f0554cc31a6725c99e9c0bbe9be4ded830ce90cab7",
    "model/kronos.py": "7d90e3c03d0ae1de1b901136d2fc1389cbe3a02d41f51317052e33d73a364c24",
    "model/onnx_backend.py": "4dda91f92d66f1a3f969e203ecfa2ef2c7156d7e17950f2874a803a4d5487310",
}
_RESTRICTED_REFLECTION_NAMES = frozenset(
    {
        "__builtins__",
        "__dict__",
        "__getattr__",
        "__getattribute__",
        "__import__",
        "compile",
        "eval",
        "exec",
        "getattr",
        "globals",
        "locals",
        "vars",
    }
)


def _parse_json_strict(text: str, *, label: str) -> Any:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        parsed: dict[str, Any] = {}
        for key, value in pairs:
            if key in parsed:
                raise ValueError(f"{label} contains duplicate key {key!r}")
            parsed[key] = value
        return parsed

    def reject_constant(value: str) -> Any:
        raise ValueError(f"{label} contains non-finite number {value}")

    def parse_finite_float(value: str) -> float:
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError(f"{label} contains non-finite number {value}")
        return parsed

    try:
        return json.loads(
            text,
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
            parse_float=parse_finite_float,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {exc.msg}") from exc


def _is_unicode_scalar_string(value: Any) -> bool:
    if type(value) is not str:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _matches_json_data_model(original: Any, parsed: Any) -> bool:
    if original is None:
        return parsed is None
    if type(original) in {bool, int, float}:
        return type(parsed) is type(original) and parsed == original
    if type(original) is str:
        return _is_unicode_scalar_string(original) and parsed == original
    if type(original) is list:
        return type(parsed) is list and len(parsed) == len(original) and all(
            _matches_json_data_model(source, decoded)
            for source, decoded in zip(original, parsed)
        )
    if type(original) is dict:
        return (
            type(parsed) is dict
            and all(_is_unicode_scalar_string(key) for key in original)
            and set(parsed) == set(original)
            and all(
                _matches_json_data_model(original[key], parsed[key])
                for key in original
            )
        )
    return False


def _serialize_json_strict(
    value: Any, *, label: str, sort_keys: bool = False
) -> str:
    try:
        text = json.dumps(value, sort_keys=sort_keys, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{label} must contain only standards-compliant JSON values"
        ) from exc
    parsed = _parse_json_strict(text, label=label)
    if not _matches_json_data_model(value, parsed):
        raise ValueError(
            f"{label} must round-trip without JSON type or key coercion"
        )
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} must contain only Unicode scalar strings") from exc
    return text


_RESTRICTED_REFLECTION_SUFFIXES = (
    ".__dict__",
    ".__getattr__",
    ".__getattribute__",
    ".__import__",
    ".attrgetter",
    ".getattr",
    ".import_module",
)
_RESTRICTED_REFLECTION_MODULES = frozenset(
    {
        "builtins",
        "cffi",
        "ctypes",
        "imp",
        "importlib",
        "inspect",
        "operator",
        "pkgutil",
        "pydoc",
        "runpy",
    }
)
_EXPECTED_SOURCE_CONTAINMENT = {
    "GHSA-rrmf-rvhw-rf47": {
        "forbidden_api_prefixes": ["torch.jit"],
        "roots": ["kronos_ops", "model"],
    }
}
_EXPECTED_EXCEPTIONS: list[dict[str, str]] = []
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_ADVISORY_RE = re.compile(r"^[A-Z][A-Z0-9]*(?:-[A-Za-z0-9]+)+$")
_PACKAGE_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_VERSION_RE = re.compile(r"^[0-9A-Za-z][0-9A-Za-z.!+_-]*$")
_REQUIREMENT_RE = re.compile(
    r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;]+)(?:\s*;.*)?$"
)
_IGNORE_RE = re.compile(r"(?:^|\s)--ignore-vuln\s+([^\s]+)")
_DOC_HEADING_RE = re.compile(r"^##\s+([A-Z][A-Z0-9]*(?:-[A-Za-z0-9]+)+)\b", re.MULTILINE)


def _exact_keys(label: str, value: Mapping[str, Any], expected: frozenset[str]) -> None:
    missing = sorted(expected - set(value))
    unknown = sorted(set(value) - expected)
    if missing:
        raise ValueError(f"{label} missing required keys: {missing}")
    if unknown:
        raise ValueError(f"{label} has unknown keys: {unknown}")


def _mapping(label: str, value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _ascii_token(label: str, value: Any, pattern: re.Pattern[str]) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f"{label} has an invalid format")
    try:
        value.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} must be ASCII-only") from exc
    return value


def _canonical_package(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


def recompute_security_exceptions_hash(payload: Mapping[str, Any]) -> str:
    if not isinstance(payload, Mapping):
        raise ValueError("security exceptions manifest must be a mapping")
    body = {key: value for key, value in payload.items() if key != "manifest_hash"}
    canonical = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_security_exceptions_manifest(
    payload: Mapping[str, Any], *, as_of: date | None = None
) -> dict[str, Any]:
    manifest = _mapping("security exceptions manifest", payload)
    _exact_keys("security exceptions manifest", manifest, _MANIFEST_KEYS)
    stored_hash = manifest["manifest_hash"]
    if not isinstance(stored_hash, str) or not _HEX64_RE.fullmatch(stored_hash):
        raise ValueError("manifest_hash must be 64-char lowercase hex")
    if stored_hash != recompute_security_exceptions_hash(manifest):
        raise ValueError("manifest_hash mismatch with recomputed security exceptions hash")

    schema_version = manifest["schema_version"]
    if isinstance(schema_version, bool) or schema_version != _SCHEMA_VERSION:
        raise ValueError("schema_version is not supported")
    raw_exceptions = manifest["exceptions"]
    # An empty list is the correct steady state once every advisory is patched,
    # and it is only reachable when _EXPECTED_EXCEPTIONS is empty too -- the
    # exact-match check below still rejects any drift in either direction.
    if not isinstance(raw_exceptions, list):
        raise ValueError("exceptions must be a list")
    if not raw_exceptions and _EXPECTED_EXCEPTIONS:
        raise ValueError("exceptions must be a non-empty list")

    today = as_of or datetime.now(timezone.utc).date()
    normalized: list[dict[str, str]] = []
    seen_advisories: set[str] = set()
    for index, raw in enumerate(raw_exceptions):
        label = f"exceptions[{index}]"
        exception = _mapping(label, raw)
        _exact_keys(label, exception, _EXCEPTION_KEYS)
        advisory_id = _ascii_token(
            f"{label}.advisory_id", exception["advisory_id"], _ADVISORY_RE
        )
        if advisory_id in seen_advisories:
            raise ValueError(f"duplicate advisory_id: {advisory_id}")
        seen_advisories.add(advisory_id)
        package = _ascii_token(f"{label}.package", exception["package"], _PACKAGE_RE)
        if _canonical_package(package) != package:
            raise ValueError(f"{label}.package must be canonical")
        locked_version = _ascii_token(
            f"{label}.locked_version", exception["locked_version"], _VERSION_RE
        )
        fixed_version = _ascii_token(
            f"{label}.fixed_version", exception["fixed_version"], _VERSION_RE
        )
        raw_deadline = exception["review_deadline"]
        if not isinstance(raw_deadline, str):
            raise ValueError(f"{label}.review_deadline must be an ISO date")
        try:
            review_deadline = date.fromisoformat(raw_deadline)
        except ValueError as exc:
            raise ValueError(f"{label}.review_deadline must be an ISO date") from exc
        if today >= review_deadline:
            raise ValueError(
                f"security exception {advisory_id} expired on {review_deadline.isoformat()}"
            )
        normalized.append(
            {
                "advisory_id": advisory_id,
                "package": package,
                "locked_version": locked_version,
                "fixed_version": fixed_version,
                "review_deadline": review_deadline.isoformat(),
            }
        )

    advisory_order = [item["advisory_id"] for item in normalized]
    if advisory_order != sorted(advisory_order):
        raise ValueError("exceptions must be sorted by advisory_id")

    if normalized != _EXPECTED_EXCEPTIONS:
        raise ValueError(
            "exception policy mismatch: "
            f"expected={_EXPECTED_EXCEPTIONS!r} observed={normalized!r}"
        )

    raw_containment = manifest["source_containment"]
    if not isinstance(raw_containment, list) or not raw_containment:
        raise ValueError("source_containment must be a non-empty list")
    normalized_containment: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_containment):
        label = f"source_containment[{index}]"
        containment = _mapping(label, raw)
        _exact_keys(label, containment, _CONTAINMENT_KEYS)
        advisory_id = _ascii_token(
            f"{label}.advisory_id", containment["advisory_id"], _ADVISORY_RE
        )
        # Containment rules normally trace back to an open advisory. The
        # torch.jit ban outlived its advisory: the CVE made it urgent, but
        # forbidding that API under kronos_ops and model is a standing design
        # rule. Allowing an id that appears in the hash-pinned
        # _EXPECTED_SOURCE_CONTAINMENT keeps the rule enforceable after the
        # advisory is retired, while the exact-match check below still rejects
        # any containment entry that is not in that pinned expectation.
        if (
            advisory_id not in seen_advisories
            and advisory_id not in _EXPECTED_SOURCE_CONTAINMENT
        ):
            raise ValueError(
                f"{label}.advisory_id is not present in exceptions: {advisory_id}"
            )
        prefixes = containment["forbidden_api_prefixes"]
        roots = containment["roots"]
        if not isinstance(prefixes, list) or not all(
            isinstance(item, str) and item.isascii() for item in prefixes
        ):
            raise ValueError(f"{label}.forbidden_api_prefixes must be an ASCII list")
        if not isinstance(roots, list) or not all(
            isinstance(item, str) and item.isascii() for item in roots
        ):
            raise ValueError(f"{label}.roots must be an ASCII list")
        normalized_containment.append(
            {
                "advisory_id": advisory_id,
                "forbidden_api_prefixes": list(prefixes),
                "roots": list(roots),
            }
        )

    expected_containment = [
        {"advisory_id": advisory_id, **policy}
        for advisory_id, policy in sorted(_EXPECTED_SOURCE_CONTAINMENT.items())
    ]
    if normalized_containment != expected_containment:
        raise ValueError(
            "source_containment policy mismatch: "
            f"expected={expected_containment!r} observed={normalized_containment!r}"
        )
    return {
        "schema_version": _SCHEMA_VERSION,
        "exceptions": normalized,
        "source_containment": normalized_containment,
        "manifest_hash": stored_hash,
    }




def _constant_string(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _constant_string(node.left)
        right = _constant_string(node.right)
        return left + right if left is not None and right is not None else None
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value in node.values:
            if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
                return None
            parts.append(value.value)
        return "".join(parts)
    return None


def _qualified_name(node: ast.AST, aliases: Mapping[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        parent = _qualified_name(node.value, aliases)
        return f"{parent}.{node.attr}" if parent else None
    if isinstance(node, ast.Subscript):
        parent = _qualified_name(node.value, aliases)
        key = _constant_string(node.slice)
        if parent is None or key is None:
            return None
        if parent.endswith(".__dict__"):
            return f"{parent.removesuffix('.__dict__')}.{key}"
        if parent == "sys.modules":
            return key
        return None
    if isinstance(node, ast.Call):
        function = _qualified_name(node.func, aliases)
        if (
            function in {"__import__", "importlib.import_module"}
            or (function is not None and function.endswith(".__import__"))
        ) and node.args:
            return _constant_string(node.args[0])
        if function == "getattr" and len(node.args) == 2 and not node.keywords:
            parent = _qualified_name(node.args[0], aliases)
            attribute = _constant_string(node.args[1])
            return f"{parent}.{attribute}" if parent and attribute is not None else None
        if function == "vars" and len(node.args) == 1 and not node.keywords:
            parent = _qualified_name(node.args[0], aliases)
            return f"{parent}.__dict__" if parent else None
        if function and function.endswith(".__getattribute__") and node.args:
            parent = function.removesuffix(".__getattribute__")
            attribute = _constant_string(node.args[0])
            return f"{parent}.{attribute}" if attribute is not None else None
    return None


def _import_aliases(tree: ast.AST) -> dict[str, str]:
    aliases: dict[str, str] = {}
    nodes = sorted(
        ast.walk(tree),
        key=lambda node: (getattr(node, "lineno", -1), getattr(node, "col_offset", -1)),
    )
    for node in nodes:
        if isinstance(node, ast.Import):
            for item in node.names:
                local = item.asname or item.name.split(".", 1)[0]
                aliases[local] = item.name if item.asname else local
        elif isinstance(node, ast.ImportFrom) and node.module:
            for item in node.names:
                if item.name == "*":
                    continue
                local = item.asname or item.name
                aliases[local] = f"{node.module}.{item.name}"
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            value = node.value
            qualified = _qualified_name(value, aliases)
            if isinstance(node, ast.Assign):
                targets = node.targets
            else:
                targets = [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and qualified is not None:
                    # Preserve every observed alias conservatively; a later
                    # reassignment must not hide an earlier forbidden access.
                    aliases[target.id] = qualified
    return aliases


def _node_references(node: ast.AST, aliases: Mapping[str, str]) -> set[str]:
    references: set[str] = set()
    qualified = _qualified_name(node, aliases)
    if qualified:
        references.add(qualified)
    if isinstance(node, ast.Attribute) and node.attr in {
        "__dict__",
        "__getattr__",
        "__getattribute__",
    }:
        references.add(node.attr)

    if isinstance(node, ast.Import):
        references.update(item.name for item in node.names)
    elif isinstance(node, ast.ImportFrom) and node.module:
        references.add(node.module)
        references.update(
            f"{node.module}.{item.name}" if item.name != "*" else f"{node.module}.*"
            for item in node.names
        )
    elif isinstance(node, ast.Call) and node.args:
        function = _qualified_name(node.func, aliases)
        first = node.args[0]
        if (
            function in {"__import__", "importlib.import_module"}
            and isinstance(first, ast.Constant)
            and isinstance(first.value, str)
        ):
            references.add(first.value)
    return references


def _references_prefix(reference: str, prefix: str) -> bool:
    if reference == prefix or reference.startswith(prefix + "."):
        return True
    return reference.endswith(".*") and prefix.startswith(reference[:-1])


def _is_restricted_reflection(reference: str) -> bool:
    if reference in _RESTRICTED_REFLECTION_NAMES:
        return True
    if reference == "sys.modules" or reference.startswith("sys.modules."):
        return True
    if reference in _RESTRICTED_REFLECTION_MODULES:
        return True
    if any(reference.startswith(module + ".") for module in _RESTRICTED_REFLECTION_MODULES):
        return True
    return reference.endswith(_RESTRICTED_REFLECTION_SUFFIXES)


def _absolute_lexical_path(path: Path) -> Path:
    return Path(os.path.abspath(os.fspath(path.expanduser())))


def _directory_open_flags() -> int:
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise ValueError("O_NOFOLLOW is required for source containment")
    return (
        os.O_RDONLY
        | os.O_DIRECTORY
        | nofollow
        | getattr(os, "O_CLOEXEC", 0)
    )


def _regular_open_flags() -> int:
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise ValueError("O_NOFOLLOW is required for source containment")
    return os.O_RDONLY | nofollow | getattr(os, "O_CLOEXEC", 0)


def _directory_state(metadata: os.stat_result) -> tuple[int, ...]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_nlink,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _file_state(metadata: os.stat_result) -> tuple[int, ...]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_nlink,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _open_directory_chain_nofollow(
    directory: Path,
) -> tuple[Path, int, tuple[tuple[int, int], ...]]:
    absolute = _absolute_lexical_path(directory)
    components = absolute.parts
    if not components or components[0] != os.path.sep:
        raise ValueError(f"directory path must be absolute: {directory}")

    flags = _directory_open_flags()
    descriptor = os.open(os.path.sep, flags)
    identities = [(os.fstat(descriptor).st_dev, os.fstat(descriptor).st_ino)]
    try:
        for component in components[1:]:
            next_descriptor = os.open(component, flags, dir_fd=descriptor)
            try:
                metadata = os.fstat(next_descriptor)
                if not stat.S_ISDIR(metadata.st_mode):
                    raise ValueError(
                        f"path ancestor is not a directory without symlinks: {absolute}"
                    )
            except BaseException:
                os.close(next_descriptor)
                raise
            os.close(descriptor)
            descriptor = next_descriptor
            identities.append((metadata.st_dev, metadata.st_ino))
        return absolute, descriptor, tuple(identities)
    except BaseException:
        os.close(descriptor)
        raise


def _read_regular_bytes_at(
    parent_fd: int,
    name: str,
    *,
    display_path: Path,
    expected_state: tuple[int, ...] | None = None,
) -> bytes:
    descriptor = os.open(name, _regular_open_flags(), dir_fd=parent_fd)
    try:
        opened = os.fstat(descriptor)
        opened_state = _file_state(opened)
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
            raise ValueError(
                "source containment only accepts singly linked regular files: "
                f"{display_path}"
            )
        if expected_state is not None and opened_state != expected_state:
            raise ValueError(f"source file changed before reading: {display_path}")

        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)

        finished_state = _file_state(os.fstat(descriptor))
        try:
            current_state = _file_state(
                os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            )
        except FileNotFoundError as exc:
            raise ValueError(f"source file changed while reading: {display_path}") from exc
        if finished_state != opened_state or current_state != opened_state:
            raise ValueError(f"source file changed while reading: {display_path}")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _read_stable_regular_text(path: Path, *, label: str) -> str:
    absolute = _absolute_lexical_path(path)
    if absolute == Path(os.path.sep):
        raise ValueError(f"{label} must be a regular file below the filesystem root")
    try:
        _, parent_fd, parent_identities = _open_directory_chain_nofollow(
            absolute.parent
        )
        try:
            payload = _read_regular_bytes_at(
                parent_fd,
                absolute.name,
                display_path=absolute,
            )
        finally:
            os.close(parent_fd)
        _, reopened_fd, reopened_identities = _open_directory_chain_nofollow(
            absolute.parent
        )
        os.close(reopened_fd)
        if reopened_identities != parent_identities:
            raise ValueError(f"{label} ancestor chain changed while reading: {absolute}")
        return payload.decode("utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(
            f"{label} must be a stable regular file without symlinks: {absolute}: {exc}"
        ) from exc


def _snapshot_python_directory(
    descriptor: int,
    *,
    relative_directory: Path,
    source_files: dict[str, bytes],
) -> None:
    opened_state = _directory_state(os.fstat(descriptor))
    names_before = tuple(sorted(os.listdir(descriptor)))
    for name in names_before:
        relative_path = relative_directory / name
        display = relative_path.as_posix()
        try:
            metadata = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
        except FileNotFoundError as exc:
            raise ValueError(
                f"source containment namespace changed while scanning: {display}"
            ) from exc

        if stat.S_ISLNK(metadata.st_mode):
            raise ValueError(
                f"source containment rejects symlinked entries: {display}"
            )
        if stat.S_ISDIR(metadata.st_mode):
            child_descriptor = os.open(
                name,
                _directory_open_flags(),
                dir_fd=descriptor,
            )
            try:
                child_state = _directory_state(os.fstat(child_descriptor))
                if child_state != _directory_state(metadata):
                    raise ValueError(
                        f"source directory changed before scanning: {display}"
                    )
                _snapshot_python_directory(
                    child_descriptor,
                    relative_directory=relative_path,
                    source_files=source_files,
                )
                current_state = _directory_state(
                    os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                )
                if current_state != child_state:
                    raise ValueError(
                        f"source directory changed while scanning: {display}"
                    )
            finally:
                os.close(child_descriptor)
            continue

        if relative_path.suffix != ".py":
            continue
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError(
                f"source containment only accepts regular Python files: {display}"
            )
        if display in source_files:
            raise ValueError(f"duplicate source containment path: {display}")
        source_files[display] = _read_regular_bytes_at(
            descriptor,
            name,
            display_path=relative_path,
            expected_state=_file_state(metadata),
        )

    names_after = tuple(sorted(os.listdir(descriptor)))
    finished_state = _directory_state(os.fstat(descriptor))
    if names_after != names_before or finished_state != opened_state:
        raise ValueError(
            "source containment directory changed while scanning: "
            f"{relative_directory.as_posix()}"
        )


def _snapshot_python_sources(
    source_tree_root: Path, roots: list[str]
) -> dict[str, bytes]:
    try:
        absolute, root_fd, root_identities = _open_directory_chain_nofollow(
            source_tree_root
        )
    except (OSError, ValueError) as exc:
        raise ValueError(
            "source_tree_root must be a regular directory without symlinks: "
            f"{_absolute_lexical_path(source_tree_root)}"
        ) from exc

    source_files: dict[str, bytes] = {}
    try:
        for source_root in sorted(set(roots)):
            root_path = Path(source_root)
            if (
                root_path.is_absolute()
                or len(root_path.parts) != 1
                or root_path.parts[0] in {"", ".", ".."}
            ):
                raise ValueError(
                    f"source containment root must be one path component: {source_root}"
                )
            try:
                entry_metadata = os.stat(
                    source_root,
                    dir_fd=root_fd,
                    follow_symlinks=False,
                )
                if not stat.S_ISDIR(entry_metadata.st_mode):
                    raise ValueError(
                        "source containment root must be a regular directory without "
                        f"symlinks: {source_root}"
                    )
                scan_fd = os.open(
                    source_root,
                    _directory_open_flags(),
                    dir_fd=root_fd,
                )
            except (OSError, ValueError) as exc:
                raise ValueError(
                    "source containment root must be a regular directory without "
                    f"symlinks: {source_root}"
                ) from exc
            try:
                opened_state = _directory_state(os.fstat(scan_fd))
                if opened_state != _directory_state(entry_metadata):
                    raise ValueError(
                        f"source containment root changed before scanning: {source_root}"
                    )
                _snapshot_python_directory(
                    scan_fd,
                    relative_directory=root_path,
                    source_files=source_files,
                )
                current_state = _directory_state(
                    os.stat(source_root, dir_fd=root_fd, follow_symlinks=False)
                )
                if current_state != opened_state:
                    raise ValueError(
                        f"source containment root changed while scanning: {source_root}"
                    )
            finally:
                os.close(scan_fd)
    finally:
        os.close(root_fd)

    try:
        _, reopened_fd, reopened_identities = _open_directory_chain_nofollow(absolute)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"source_tree_root changed while scanning: {absolute}"
        ) from exc
    else:
        os.close(reopened_fd)
    if reopened_identities != root_identities:
        raise ValueError(f"source_tree_root changed while scanning: {absolute}")
    return source_files


def _verify_source_containment(
    policies: list[dict[str, Any]], *, source_tree_root: Path
) -> list[dict[str, Any]]:
    roots = [source_root for policy in policies for source_root in policy["roots"]]
    source_files = _snapshot_python_sources(source_tree_root, roots)

    source_hashes = {
        relative: hashlib.sha256(source_bytes).hexdigest()
        for relative, source_bytes in source_files.items()
    }
    for relative, expected_hash in sorted(_REVIEWED_REFLECTION_FILES.items()):
        observed_hash = source_hashes.get(relative)
        if observed_hash is None:
            raise ValueError(
                f"reviewed reflection file must be a regular file: {relative}"
            )
        if observed_hash != expected_hash:
            raise ValueError(
                "reviewed reflection file hash mismatch for "
                f"{relative}: expected={expected_hash} observed={observed_hash}"
            )

    results: list[dict[str, Any]] = []
    for policy in policies:
        checked = 0
        policy_roots = tuple(f"{source_root}/" for source_root in policy["roots"])
        for relative, source_bytes in sorted(source_files.items()):
            if not relative.startswith(policy_roots):
                continue
            try:
                source_text = source_bytes.decode("utf-8")
                tree = ast.parse(source_text, filename=relative)
            except (UnicodeError, SyntaxError) as exc:
                raise ValueError(
                    f"cannot parse source containment file {relative}: {exc}"
                ) from exc
            source_hash = source_hashes[relative]
            reflection_reviewed = (
                _REVIEWED_REFLECTION_FILES.get(relative) == source_hash
            )
            aliases = _import_aliases(tree)
            for node in ast.walk(tree):
                references = _node_references(node, aliases)
                if isinstance(node, ast.Attribute) and node.attr == "jit":
                    raise ValueError(
                        f"forbidden API torch.jit referenced at "
                        f"{relative}:{getattr(node, 'lineno', 0)}"
                    )
                restricted = sorted(
                    reference
                    for reference in references
                    if _is_restricted_reflection(reference)
                )
                if restricted and not reflection_reviewed:
                    raise ValueError(
                        "unreviewed reflection primitive "
                        f"{restricted[0]} at "
                        f"{relative}:{getattr(node, 'lineno', 0)}"
                    )
                for prefix in policy["forbidden_api_prefixes"]:
                    if any(
                        _references_prefix(reference, prefix)
                        for reference in references
                    ):
                        raise ValueError(
                            f"forbidden API {prefix} referenced at "
                            f"{relative}:{getattr(node, 'lineno', 0)}"
                        )
            checked += 1
        results.append(
            {
                "advisory_id": policy["advisory_id"],
                "forbidden_api_prefixes": list(policy["forbidden_api_prefixes"]),
                "python_files_checked": checked,
                "reviewed_reflection_files": dict(
                    sorted(_REVIEWED_REFLECTION_FILES.items())
                ),
                "roots": list(policy["roots"]),
            }
        )
    return results


def _runtime_versions(runtime_lock_text: str) -> dict[str, set[str]]:
    versions: dict[str, set[str]] = {}
    for raw_line in runtime_lock_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _REQUIREMENT_RE.fullmatch(line)
        if match is None:
            continue
        package = _canonical_package(match.group(1))
        versions.setdefault(package, set()).add(match.group(2))
    return versions


def _dependency_audit_runs(workflow_text: str) -> list[str]:
    workflow = yaml.safe_load(workflow_text)
    if not isinstance(workflow, Mapping):
        raise ValueError("workflow must parse as a mapping")
    jobs = workflow.get("jobs")
    if not isinstance(jobs, Mapping) or "dependency-audit" not in jobs:
        raise ValueError("workflow is missing the dependency-audit job")
    job = _mapping("dependency-audit job", jobs["dependency-audit"])
    steps = job.get("steps")
    if not isinstance(steps, list):
        raise ValueError("dependency-audit steps must be a list")
    runs = [
        step["run"]
        for step in steps
        if isinstance(step, Mapping) and isinstance(step.get("run"), str)
    ]
    validator_indices = [
        index for index, run in enumerate(runs) if "scripts/verify_security_exceptions.py" in run
    ]
    audit_indices = [index for index, run in enumerate(runs) if "pip-audit" in run]
    if len(validator_indices) != 1 or len(audit_indices) != 1:
        raise ValueError("dependency-audit must contain one exception validator and one pip-audit")
    if validator_indices[0] >= audit_indices[0]:
        raise ValueError("security exceptions must be validated before pip-audit")
    return runs


def _documentation_sections(documentation_text: str) -> dict[str, str]:
    matches = list(_DOC_HEADING_RE.finditer(documentation_text))
    return {
        match.group(1): documentation_text[
            match.start() : matches[index + 1].start() if index + 1 < len(matches) else None
        ]
        for index, match in enumerate(matches)
    }


def verify_security_exceptions(
    manifest: Mapping[str, Any],
    *,
    runtime_lock_text: str,
    workflow_text: str,
    documentation_text: str,
    source_tree_root: Path,
    as_of: date | None = None,
) -> dict[str, Any]:
    validated = validate_security_exceptions_manifest(manifest, as_of=as_of)
    expected_ids = {item["advisory_id"] for item in validated["exceptions"]}
    containment = _verify_source_containment(
        validated["source_containment"], source_tree_root=source_tree_root
    )

    runtime_versions = _runtime_versions(runtime_lock_text)
    for exception in validated["exceptions"]:
        observed = runtime_versions.get(exception["package"], set())
        expected = {exception["locked_version"]}
        if observed != expected:
            raise ValueError(
                f"runtime lock mismatch for {exception['package']}: "
                f"expected={sorted(expected)} observed={sorted(observed)}"
            )

    runs = _dependency_audit_runs(workflow_text)
    ignored = Counter(
        match.group(1) for run in runs for match in _IGNORE_RE.finditer(run)
    )
    if set(ignored) != expected_ids or any(count != 1 for count in ignored.values()):
        raise ValueError(
            f"workflow ignore-vuln set mismatch: expected={sorted(expected_ids)} "
            f"observed={sorted(ignored.elements())}"
        )

    sections = _documentation_sections(documentation_text)
    if set(sections) != expected_ids:
        raise ValueError(
            f"documented advisory set mismatch: expected={sorted(expected_ids)} "
            f"observed={sorted(sections)}"
        )
    for exception in validated["exceptions"]:
        section = sections[exception["advisory_id"]]
        required_tokens = (
            f"`{exception['package']}=={exception['locked_version']}`",
            f"`{exception['fixed_version']}`",
            f"Review deadline: {exception['review_deadline']}",
        )
        missing = [token for token in required_tokens if token not in section]
        if missing:
            raise ValueError(
                f"documentation mismatch for {exception['advisory_id']}: missing={missing}"
            )

    return {
        "as_of": (as_of or datetime.now(timezone.utc).date()).isoformat(),
        "exception_ids": sorted(expected_ids),
        "manifest_hash": validated["manifest_hash"],
        "source_containment": containment,
        "status": "pass",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate exact, unexpired dependency security exceptions."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runtime-lock", type=Path, required=True)
    parser.add_argument("--workflow", type=Path, required=True)
    parser.add_argument("--documentation", type=Path, required=True)
    parser.add_argument("--source-tree-root", type=Path, required=True)
    args = parser.parse_args(argv)
    receipt = verify_security_exceptions(
        _parse_json_strict(
            _read_stable_regular_text(
                args.manifest,
                label="security exception manifest",
            ),
            label=f"security exception manifest at {args.manifest}",
        ),
        runtime_lock_text=_read_stable_regular_text(
            args.runtime_lock,
            label="runtime lock",
        ),
        workflow_text=_read_stable_regular_text(
            args.workflow,
            label="workflow",
        ),
        documentation_text=_read_stable_regular_text(
            args.documentation,
            label="security exception documentation",
        ),
        source_tree_root=args.source_tree_root,
    )
    print(
        _serialize_json_strict(
            receipt, label="security exception verification receipt", sort_keys=True
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())