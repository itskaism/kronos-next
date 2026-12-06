"""Strict local I/O primitives for Kronos control-plane artifacts.

The module provides strict JSON parsing/serialization, dependency-light
SHA-256 hashing and Linux descriptor-relative no-clobber creation with
ownership-sensitive compensation. Existing evidence is opened with
``O_NOFOLLOW`` and checked for stable regular-file identity; rollback
removes only the inode and content created by the failed call.

No network, no subprocess, no third-party imports. The helpers do not
import any promotion module to avoid import cycles.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import math
import os
import stat
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator


def parse_json_strict(text: str, *, label: str = "JSON document") -> Any:
    """Parse JSON without duplicate keys or non-finite values."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")

    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        parsed: dict[str, Any] = {}
        for key, value in pairs:
            if key in parsed:
                raise ValueError(f"{label} contains duplicate key: {key!r}")
            parsed[key] = value
        return parsed

    def reject_non_finite(value: str) -> None:
        raise ValueError(f"{label} contains non-finite number: {value}")

    def parse_finite_float(value: str) -> float:
        parsed = float(value)
        if not math.isfinite(parsed):
            reject_non_finite(value)
        return parsed

    try:
        return json.loads(
            text,
            object_pairs_hook=reject_duplicate_keys,
            parse_constant=reject_non_finite,
            parse_float=parse_finite_float,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} must be valid JSON") from exc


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


def serialize_json_strict(
    value: Any,
    *,
    label: str = "JSON document",
    indent: int | None = None,
    sort_keys: bool = False,
    ensure_ascii: bool = True,
    separators: tuple[str, str] | None = None,
) -> str:
    """Serialize exact JSON-model data and verify strict round-trip semantics."""
    try:
        text = json.dumps(
            value,
            indent=indent,
            sort_keys=sort_keys,
            ensure_ascii=ensure_ascii,
            separators=separators,
            allow_nan=False,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{label} must contain only standards-compliant JSON values"
        ) from exc

    parsed = parse_json_strict(text, label=label)
    if not _matches_json_data_model(value, parsed):
        raise ValueError(
            f"{label} must round-trip without JSON type or key coercion"
        )
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} must contain only Unicode scalar strings") from exc
    return text


class CrossResourceRollbackError(RuntimeError):
    """Report a primary cross-resource failure plus failed compensation."""

    def __init__(
        self,
        operation: str,
        primary_error: BaseException,
        rollback_error: BaseException,
    ) -> None:
        self.primary_error = primary_error
        self.rollback_error = rollback_error
        super().__init__(
            f"{operation} failed ({primary_error!r}) and rollback failed "
            f"({rollback_error!r})"
        )


class _DescriptorLease:
    """Close a retained descriptor at most once, even through aliased tokens."""

    def __init__(self, descriptor: int) -> None:
        self._descriptor: int | None = descriptor

    def fileno(self) -> int:
        descriptor = self._descriptor
        if descriptor is None:
            raise OSError(errno.EBADF, "ownership descriptor has been released")
        return descriptor

    def close(self) -> None:
        descriptor = self._descriptor
        if descriptor is None:
            return
        self._descriptor = None
        try:
            os.close(descriptor)
        except OSError:
            pass


def _duplicate_descriptor_leases(
    *descriptors: int,
) -> tuple[_DescriptorLease, ...]:
    """Acquire multiple retained descriptors without leaking a partial set."""
    leases: list[_DescriptorLease] = []
    try:
        for descriptor in descriptors:
            leases.append(_DescriptorLease(os.dup(descriptor)))
    except BaseException:
        for lease in leases:
            lease.close()
        raise
    return tuple(leases)


@dataclass(frozen=True)
class CreatedDirectoryToken:
    """Live ownership of a directory created through a pinned parent chain."""

    path: Path
    device: int
    inode: int
    ownership: _DescriptorLease
    parent_ownership: _DescriptorLease
    parent_identities: tuple[tuple[int, int], ...] = ()

    @property
    def ownership_fd(self) -> int:
        return self.ownership.fileno()

    @property
    def parent_fd(self) -> int:
        return self.parent_ownership.fileno()


@dataclass(frozen=True)
class CreatedFileToken:
    """Live ownership and content fingerprint for a created file."""

    path: Path
    device: int
    inode: int
    size: int
    mtime_ns: int
    sha256: str
    ownership: _DescriptorLease
    parent_ownership: _DescriptorLease
    parent_identities: tuple[tuple[int, int], ...] = ()
    created_directories: tuple[CreatedDirectoryToken, ...] = ()

    @property
    def ownership_fd(self) -> int:
        return self.ownership.fileno()

    @property
    def parent_fd(self) -> int:
        return self.parent_ownership.fileno()


def release_created_files(
    created_files: Iterable[CreatedFileToken],
    *,
    created_directories: Iterable[CreatedDirectoryToken] = (),
) -> None:
    """Release live inode ownership after cross-resource success or refusal."""
    file_tokens = tuple(created_files)
    directory_tokens = list(created_directories)
    for token in file_tokens:
        directory_tokens.extend(token.created_directories)
        token.ownership.close()
        token.parent_ownership.close()
    for token in directory_tokens:
        token.ownership.close()
        token.parent_ownership.close()


def _absolute_path(path: Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _directory_open_flags() -> int:
    nofollow = getattr(os, "O_NOFOLLOW", None)
    path_only = getattr(os, "O_PATH", None)
    if nofollow is None or path_only is None:
        raise OSError(
            errno.ENOTSUP,
            "descriptor-relative no-symlink traversal is unavailable",
        )
    return path_only | os.O_DIRECTORY | nofollow | getattr(os, "O_CLOEXEC", 0)


def _regular_open_flags() -> int:
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise OSError(errno.ENOTSUP, "O_NOFOLLOW is unavailable")
    return os.O_RDONLY | os.O_NONBLOCK | nofollow | getattr(os, "O_CLOEXEC", 0)


def _metadata_identity(metadata: os.stat_result) -> tuple[int, int]:
    return metadata.st_dev, metadata.st_ino


def _open_directory_chain(
    directory: Path,
) -> tuple[Path, int, tuple[tuple[int, int], ...]]:
    """Open an absolute directory chain without following any symlink."""
    absolute = _absolute_path(directory)
    components = absolute.parts
    if not components or components[0] != os.path.sep:
        raise OSError(f"directory path must be absolute after normalization: {directory}")

    flags = _directory_open_flags()
    descriptor = os.open(os.path.sep, flags)
    identities = [_metadata_identity(os.fstat(descriptor))]
    try:
        for component in components[1:]:
            next_descriptor = os.open(component, flags, dir_fd=descriptor)
            try:
                metadata = os.fstat(next_descriptor)
                if not stat.S_ISDIR(metadata.st_mode):
                    raise NotADirectoryError(
                        f"path ancestor is not a directory without symlinks: {absolute}"
                    )
            except BaseException:
                os.close(next_descriptor)
                raise
            os.close(descriptor)
            descriptor = next_descriptor
            identities.append(_metadata_identity(metadata))
        return absolute, descriptor, tuple(identities)
    except BaseException:
        os.close(descriptor)
        raise


def _rename_noreplace_at(
    source_dir_fd: int,
    source_name: str,
    target_dir_fd: int,
    target_name: str,
    *,
    display_target: Path,
) -> None:
    """Atomically rename directory entries without replacement on Linux."""
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise OSError(
            errno.ENOTSUP,
            "safe no-replace rename is unavailable",
            str(display_target),
        )
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    result = renameat2(
        source_dir_fd,
        os.fsencode(source_name),
        target_dir_fd,
        os.fsencode(target_name),
        1,
    )
    if result != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number), str(display_target))


def _directory_entry_matches_at(
    parent_fd: int, name: str, token: CreatedDirectoryToken
) -> bool:
    try:
        metadata = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        owned = os.fstat(token.ownership_fd)
    except (FileNotFoundError, OSError):
        return False
    return (
        stat.S_ISDIR(metadata.st_mode)
        and stat.S_ISDIR(owned.st_mode)
        and metadata.st_dev == owned.st_dev == token.device
        and metadata.st_ino == owned.st_ino == token.inode
    )


def _restore_entry_at(
    parent_fd: int, quarantined_name: str, target_name: str, target: Path
) -> None:
    _rename_noreplace_at(
        parent_fd,
        quarantined_name,
        parent_fd,
        target_name,
        display_target=target,
    )


def _remove_owned_directory_at(
    parent_fd: int, name: str, token: CreatedDirectoryToken
) -> bool:
    try:
        os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        try:
            return os.fstat(token.ownership_fd).st_nlink == 0
        except OSError:
            return False
    if not _directory_entry_matches_at(parent_fd, name, token):
        return False

    quarantined_name = f".{name}.rollback.{uuid.uuid4().hex}"
    try:
        _rename_noreplace_at(
            parent_fd,
            name,
            parent_fd,
            quarantined_name,
            display_target=token.path,
        )
    except FileNotFoundError:
        return True
    if not _directory_entry_matches_at(parent_fd, quarantined_name, token):
        _restore_entry_at(parent_fd, quarantined_name, name, token.path)
        return False
    try:
        os.rmdir(quarantined_name, dir_fd=parent_fd)
    except OSError:
        _restore_entry_at(parent_fd, quarantined_name, name, token.path)
        return False
    return True


def _open_or_create_directory_chain(
    directory: Path,
) -> tuple[
    Path,
    int,
    tuple[tuple[int, int], ...],
    tuple[CreatedDirectoryToken, ...],
]:
    """Open a symlink-free directory chain, atomically creating missing parts."""
    absolute = _absolute_path(directory)
    components = absolute.parts
    if not components or components[0] != os.path.sep:
        raise OSError(f"directory path must be absolute after normalization: {directory}")

    flags = _directory_open_flags()
    descriptor = os.open(os.path.sep, flags)
    identities = [_metadata_identity(os.fstat(descriptor))]
    created: list[CreatedDirectoryToken] = []
    current = Path(os.path.sep)
    try:
        for component in components[1:]:
            child = current / component
            try:
                next_descriptor = os.open(component, flags, dir_fd=descriptor)
            except FileNotFoundError:
                temporary_name = f".{component}.create.{uuid.uuid4().hex}"
                temporary_path = current / temporary_name
                os.mkdir(temporary_name, mode=0o700, dir_fd=descriptor)
                temporary_descriptor: int | None = None
                temporary_token: CreatedDirectoryToken | None = None
                try:
                    temporary_descriptor = os.open(
                        temporary_name, flags, dir_fd=descriptor
                    )
                    metadata = os.fstat(temporary_descriptor)
                    ownership, parent_ownership = _duplicate_descriptor_leases(
                        temporary_descriptor,
                        descriptor,
                    )
                    temporary_token = CreatedDirectoryToken(
                        path=temporary_path,
                        device=metadata.st_dev,
                        inode=metadata.st_ino,
                        ownership=ownership,
                        parent_ownership=parent_ownership,
                        parent_identities=tuple(identities),
                    )
                except BaseException as open_error:
                    if temporary_descriptor is not None:
                        os.close(temporary_descriptor)
                    cleanup_token: CreatedDirectoryToken | None = None
                    try:
                        cleanup_descriptor = os.open(
                            temporary_name, flags, dir_fd=descriptor
                        )
                        try:
                            cleanup_metadata = os.fstat(cleanup_descriptor)
                            ownership, parent_ownership = (
                                _duplicate_descriptor_leases(
                                    cleanup_descriptor,
                                    descriptor,
                                )
                            )
                            cleanup_token = CreatedDirectoryToken(
                                path=temporary_path,
                                device=cleanup_metadata.st_dev,
                                inode=cleanup_metadata.st_ino,
                                ownership=ownership,
                                parent_ownership=parent_ownership,
                                parent_identities=tuple(identities),
                            )
                        finally:
                            os.close(cleanup_descriptor)
                        removed = _remove_owned_directory_at(
                            descriptor, temporary_name, cleanup_token
                        )
                    except OSError as cleanup_error:
                        if cleanup_token is not None:
                            release_created_files(
                                (), created_directories=(cleanup_token,)
                            )
                        raise CrossResourceRollbackError(
                            "temporary directory preparation",
                            open_error,
                            cleanup_error,
                        ) from open_error
                    release_created_files((), created_directories=(cleanup_token,))
                    if not removed:
                        raise CrossResourceRollbackError(
                            "temporary directory preparation",
                            open_error,
                            OSError(
                                f"refused to clean replaced temporary directory: "
                                f"{temporary_path}"
                            ),
                        ) from open_error
                    raise

                assert temporary_descriptor is not None
                assert temporary_token is not None
                published_token = replace(temporary_token, path=child)
                try:
                    _rename_noreplace_at(
                        descriptor,
                        temporary_name,
                        descriptor,
                        component,
                        display_target=child,
                    )
                except FileExistsError:
                    try:
                        removed = _remove_owned_directory_at(
                            descriptor, temporary_name, temporary_token
                        )
                    finally:
                        os.close(temporary_descriptor)
                        release_created_files(
                            (), created_directories=(temporary_token,)
                        )
                    if not removed:
                        raise OSError(
                            f"refused to clean replaced temporary directory: "
                            f"{temporary_path}"
                        )
                    next_descriptor = os.open(component, flags, dir_fd=descriptor)
                except BaseException as publish_error:
                    try:
                        removed = _remove_owned_directory_at(
                            descriptor, temporary_name, temporary_token
                        )
                    finally:
                        os.close(temporary_descriptor)
                        release_created_files(
                            (), created_directories=(temporary_token,)
                        )
                    if not removed:
                        raise CrossResourceRollbackError(
                            "temporary directory publication",
                            publish_error,
                            OSError(
                                f"refused to clean replaced temporary directory: "
                                f"{temporary_path}"
                            ),
                        ) from publish_error
                    raise
                else:
                    next_descriptor = temporary_descriptor
                    created.append(published_token)


            try:
                metadata = os.fstat(next_descriptor)
                if not stat.S_ISDIR(metadata.st_mode):
                    raise NotADirectoryError(
                        f"path ancestor is not a directory without symlinks: {child}"
                    )
            except BaseException:
                os.close(next_descriptor)
                raise
            os.close(descriptor)
            descriptor = next_descriptor
            identities.append(_metadata_identity(metadata))
            current = child

        reopened_descriptor: int | None = None
        try:
            _, reopened_descriptor, reopened_identities = _open_directory_chain(absolute)
            if reopened_identities != tuple(identities):
                raise OSError(f"directory chain changed while opening: {absolute}")
        finally:
            if reopened_descriptor is not None:
                os.close(reopened_descriptor)
        return absolute, descriptor, tuple(identities), tuple(created)
    except BaseException as create_error:
        os.close(descriptor)
        try:
            rollback_created_files((), created_directories=created)
        except OSError as rollback_error:
            raise CrossResourceRollbackError(
                "parent directory creation", create_error, rollback_error
            ) from create_error
        raise


def _open_regular_path_nofollow(
    path: Path,
) -> tuple[
    int,
    tuple[tuple[int, int], ...],
    tuple[int, int, int, int, int, int],
]:
    """Open a regular file through a descriptor-pinned, symlink-free path."""
    absolute = _absolute_path(path)
    if absolute == Path(os.path.sep):
        raise OSError(f"path must name a regular file below the filesystem root: {path}")
    _, parent_fd, parent_identities = _open_directory_chain(absolute.parent)
    try:
        try:
            descriptor = os.open(
                absolute.name,
                _regular_open_flags(),
                dir_fd=parent_fd,
            )
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise OSError(
                    f"path must be a regular file without symlinks: {absolute}"
                ) from exc
            raise
    finally:
        os.close(parent_fd)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise OSError(
                f"path must be a singly linked regular file without symlinks: {path}"
            )
    except BaseException:
        os.close(descriptor)
        raise
    file_state = (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
        metadata.st_nlink,
    )
    return descriptor, parent_identities, file_state


@dataclass(frozen=True)
class StableDirectorySnapshot:
    entries: tuple[str, ...]
    ancestor_identities: tuple[tuple[int, int], ...]
    state: tuple[int, int, int, int, int, int]


def snapshot_directory_nofollow(
    path: Path, *, max_entries: int
) -> StableDirectorySnapshot | None:
    """List one stable directory level through a symlink-free path chain."""
    if not isinstance(path, Path):
        raise TypeError("path must be a pathlib.Path")
    if isinstance(max_entries, bool) or not isinstance(max_entries, int):
        raise TypeError("max_entries must be an integer")
    if max_entries < 0:
        raise ValueError("max_entries must be non-negative")

    absolute = _absolute_path(path)
    try:
        _, descriptor, opened_identities = _open_directory_chain(absolute)
    except FileNotFoundError:
        return None

    def directory_state(fd: int) -> tuple[int, int, int, int, int, int]:
        metadata = os.fstat(fd)
        return (
            metadata.st_dev,
            metadata.st_ino,
            metadata.st_size,
            metadata.st_mtime_ns,
            metadata.st_ctime_ns,
            metadata.st_nlink,
        )

    scan_descriptor: int | None = None
    try:
        opened_state = directory_state(descriptor)
        readable_flags = (
            os.O_RDONLY
            | os.O_DIRECTORY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        scan_descriptor = os.open(".", readable_flags, dir_fd=descriptor)
        if _metadata_identity(os.fstat(scan_descriptor)) != opened_state[:2]:
            raise OSError(f"directory identity changed before listing: {absolute}")
        names: list[str] = []
        with os.scandir(scan_descriptor) as entries:
            for entry in entries:
                if len(names) >= max_entries:
                    raise OSError(
                        f"directory exceeds entry limit: limit={max_entries}: {absolute}"
                    )
                names.append(entry.name)
        finished_state = directory_state(descriptor)
        if finished_state != opened_state:
            raise OSError(f"directory changed while listing: {absolute}")

        try:
            _, current_descriptor, current_identities = _open_directory_chain(absolute)
        except FileNotFoundError as exc:
            raise OSError(f"path changed while listing directory: {absolute}") from exc
        try:
            current_state = directory_state(current_descriptor)
        finally:
            os.close(current_descriptor)
        if (
            current_identities != opened_identities
            or current_state != finished_state
        ):
            raise OSError(f"path changed while listing directory: {absolute}")
        return StableDirectorySnapshot(
            entries=tuple(sorted(names)),
            ancestor_identities=opened_identities,
            state=finished_state,
        )
    finally:
        try:
            if scan_descriptor is not None:
                os.close(scan_descriptor)
        finally:
            os.close(descriptor)


def read_regular_bytes_nofollow(
    path: Path,
    *,
    expected_size: int | None = None,
    max_bytes: int | None = None,
) -> bytes | None:
    """Read size-bounded stable bytes through a symlink-free ancestor chain.

    ``None`` means a path component is genuinely absent. Symlinks in any
    component, hard-linked or non-regular entries, namespace replacement
    during the read, and file metadata drift all fail closed.
    """
    if not isinstance(path, Path):
        raise TypeError("path must be a pathlib.Path")
    for label, value in (("expected_size", expected_size), ("max_bytes", max_bytes)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise TypeError(f"{label} must be an integer or None")
        if value is not None and value < 0:
            raise ValueError(f"{label} must be non-negative")
    if expected_size is not None and max_bytes is not None and expected_size > max_bytes:
        raise ValueError("expected_size cannot exceed max_bytes")

    absolute = _absolute_path(path)
    try:
        descriptor, ancestor_identities, opened_state = _open_regular_path_nofollow(
            absolute
        )
    except FileNotFoundError:
        return None

    try:
        opened_size = opened_state[2]
        if expected_size is not None and opened_size != expected_size:
            raise OSError(
                f"regular file size mismatch: expected={expected_size} "
                f"observed={opened_size}: {absolute}"
            )
        if max_bytes is not None and opened_size > max_bytes:
            raise OSError(
                f"regular file exceeds byte limit: limit={max_bytes} "
                f"observed={opened_size}: {absolute}"
            )

        byte_limit = expected_size if expected_size is not None else max_bytes
        chunks: list[bytes] = []
        size_read = 0
        while True:
            chunk_size = 1024 * 1024
            if byte_limit is not None:
                chunk_size = min(chunk_size, byte_limit - size_read + 1)
            chunk = os.read(descriptor, chunk_size)
            if not chunk:
                break
            size_read += len(chunk)
            if byte_limit is not None and size_read > byte_limit:
                raise OSError(
                    f"regular file exceeded byte limit while reading: "
                    f"limit={byte_limit}: {absolute}"
                )
            chunks.append(chunk)
        if expected_size is not None and size_read != expected_size:
            raise OSError(
                f"regular file size changed while reading: expected={expected_size} "
                f"observed={size_read}: {absolute}"
            )
        payload = b"".join(chunks)
        finished = os.fstat(descriptor)
        finished_state = (
            finished.st_dev,
            finished.st_ino,
            finished.st_size,
            finished.st_mtime_ns,
            finished.st_ctime_ns,
            finished.st_nlink,
        )
        if finished_state != opened_state:
            raise OSError(f"regular file changed while reading: {absolute}")

        try:
            current_descriptor, current_ancestors, current_state = (
                _open_regular_path_nofollow(absolute)
            )
        except FileNotFoundError as exc:
            raise OSError(
                f"path changed while reading regular file: {absolute}"
            ) from exc
        else:
            os.close(current_descriptor)
        if current_ancestors != ancestor_identities or current_state != finished_state:
            raise OSError(f"path changed while reading regular file: {absolute}")
        return payload
    finally:
        os.close(descriptor)


def read_regular_text_nofollow(
    path: Path, *, encoding: str = "utf-8"
) -> str | None:
    """Read stable text through a symlink-free ancestor chain."""
    payload = read_regular_bytes_nofollow(path)
    if payload is None:
        return None
    return payload.decode(encoding)


def _append_descriptor_matches_path(
    *,
    descriptor: int,
    parent_fd: int,
    parent: Path,
    name: str,
    ancestor_identities: tuple[tuple[int, int], ...],
) -> bool:
    try:
        opened = os.fstat(descriptor)
        current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except (FileNotFoundError, OSError):
        return False
    return (
        stat.S_ISREG(opened.st_mode)
        and stat.S_ISREG(current.st_mode)
        and opened.st_nlink == current.st_nlink == 1
        and _metadata_identity(opened) == _metadata_identity(current)
        and _current_parent_matches(parent, ancestor_identities)
    )


@contextmanager
def open_regular_append_nofollow(path: Path) -> Iterator[int]:
    """Open or create one appendable file through a pinned safe path chain.

    The yielded descriptor remains bound to a singly linked regular file.
    Namespace replacement during the caller's operation is detected on exit.
    """
    if not isinstance(path, Path):
        raise TypeError("path must be a pathlib.Path")
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise OSError(errno.ENOTSUP, "O_NOFOLLOW is unavailable")

    absolute = _absolute_path(path)
    parent, parent_fd, parent_identities, created_directories = (
        _open_or_create_directory_chain(absolute.parent)
    )
    descriptor: int | None = None
    created_token: CreatedFileToken | None = None
    ownership_released = False
    flags = (
        os.O_RDWR | os.O_APPEND | os.O_NONBLOCK | nofollow | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        try:
            descriptor = os.open(absolute.name, flags, dir_fd=parent_fd)
        except FileNotFoundError:
            try:
                descriptor = os.open(
                    absolute.name,
                    flags | os.O_CREAT | os.O_EXCL,
                    0o600,
                    dir_fd=parent_fd,
                )
            except FileExistsError:
                descriptor = os.open(absolute.name, flags, dir_fd=parent_fd)
            else:
                created_token = _token_from_descriptor(
                    path=absolute,
                    descriptor=descriptor,
                    parent_fd=parent_fd,
                    sha256=hashlib.sha256(b"").hexdigest(),
                    parent_identities=parent_identities,
                    created_directories=created_directories,
                )

        if not _append_descriptor_matches_path(
            descriptor=descriptor,
            parent_fd=parent_fd,
            parent=parent,
            name=absolute.name,
            ancestor_identities=parent_identities,
        ):
            raise OSError(
                f"path must remain a singly linked regular file without symlinks: "
                f"{absolute}"
            )

        yield descriptor

        if not _append_descriptor_matches_path(
            descriptor=descriptor,
            parent_fd=parent_fd,
            parent=parent,
            name=absolute.name,
            ancestor_identities=parent_identities,
        ):
            raise OSError(f"append target changed during operation: {absolute}")

        if created_token is not None:
            release_created_files((created_token,))
        else:
            release_created_files((), created_directories=created_directories)
        ownership_released = True
    except BaseException as operation_error:
        if not ownership_released:
            try:
                if created_token is not None:
                    rollback_created_files((created_token,))
                else:
                    rollback_created_files((), created_directories=created_directories)
            except OSError as rollback_error:
                raise CrossResourceRollbackError(
                    "append target preparation", operation_error, rollback_error
                ) from operation_error
        raise
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(parent_fd)


def _sha256_descriptor(descriptor: int, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    offset = os.lseek(descriptor, 0, os.SEEK_CUR)
    try:
        os.lseek(descriptor, 0, os.SEEK_SET)
        while True:
            chunk = os.read(descriptor, chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    finally:
        os.lseek(descriptor, offset, os.SEEK_SET)
    return digest.hexdigest()


def _file_entry_matches_at(
    parent_fd: int, name: str, token: CreatedFileToken
) -> bool:
    try:
        descriptor = os.open(name, _regular_open_flags(), dir_fd=parent_fd)
    except FileNotFoundError:
        return False
    try:
        metadata = os.fstat(descriptor)
        owned = os.fstat(token.ownership_fd)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or not stat.S_ISREG(owned.st_mode)
            or metadata.st_nlink != 1
            or owned.st_nlink != 1
        ):
            return False
        identity = (
            metadata.st_dev,
            metadata.st_ino,
            metadata.st_size,
            metadata.st_mtime_ns,
        )
        owned_identity = (
            owned.st_dev,
            owned.st_ino,
            owned.st_size,
            owned.st_mtime_ns,
        )
        expected = (token.device, token.inode, token.size, token.mtime_ns)
        return (
            identity == owned_identity == expected
            and _sha256_descriptor(token.ownership_fd) == token.sha256
        )
    except OSError:
        return False
    finally:
        os.close(descriptor)


def _remove_owned_file_at(parent_fd: int, name: str, token: CreatedFileToken) -> bool:
    try:
        os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        try:
            return os.fstat(token.ownership_fd).st_nlink == 0
        except OSError:
            return False
    if not _file_entry_matches_at(parent_fd, name, token):
        return False

    quarantined_name = f".{name}.rollback.{uuid.uuid4().hex}"
    try:
        _rename_noreplace_at(
            parent_fd,
            name,
            parent_fd,
            quarantined_name,
            display_target=token.path,
        )
    except FileNotFoundError:
        return True
    if not _file_entry_matches_at(parent_fd, quarantined_name, token):
        _restore_entry_at(parent_fd, quarantined_name, name, token.path)
        return False
    os.unlink(quarantined_name, dir_fd=parent_fd)
    return True


def _rollback_created_file(token: CreatedFileToken) -> bool:
    """Remove a file only through the exact parent descriptor that created it."""
    parent_fd = os.dup(token.parent_fd)
    try:
        return _remove_owned_file_at(parent_fd, token.path.name, token)
    finally:
        os.close(parent_fd)


def _rollback_created_directory(token: CreatedDirectoryToken) -> bool:
    """Remove a directory only through the exact parent descriptor that created it."""
    parent_fd = os.dup(token.parent_fd)
    try:
        return _remove_owned_directory_at(parent_fd, token.path.name, token)
    finally:
        os.close(parent_fd)


def rollback_created_files(
    created_files: Iterable[CreatedFileToken],
    *,
    created_directories: Iterable[CreatedDirectoryToken] = (),
) -> None:
    """Remove only still-owned files/directories, then release live ownership."""
    file_tokens = tuple(created_files)
    directory_tokens = list(created_directories)
    for token in file_tokens:
        directory_tokens.extend(token.created_directories)

    failures: list[Path] = []
    try:
        for token in reversed(file_tokens):
            try:
                removed = _rollback_created_file(token)
            except OSError:
                failures.append(token.path)
                continue
            if not removed:
                failures.append(token.path)

        unique_directories = {token.path: token for token in directory_tokens}
        for token in sorted(
            unique_directories.values(),
            key=lambda item: len(item.path.parts),
            reverse=True,
        ):
            try:
                removed = _rollback_created_directory(token)
            except OSError:
                failures.append(token.path)
                continue
            if not removed:
                failures.append(token.path)
    finally:
        release_created_files(
            file_tokens,
            created_directories=directory_tokens,
        )

    if failures:
        failed_paths = ", ".join(str(path) for path in failures)
        raise OSError(f"refused or failed to roll back created paths: {failed_paths}")


def _token_from_descriptor(
    *,
    path: Path,
    descriptor: int,
    parent_fd: int,
    sha256: str,
    parent_identities: tuple[tuple[int, int], ...],
    created_directories: tuple[CreatedDirectoryToken, ...] = (),
) -> CreatedFileToken:
    metadata = os.fstat(descriptor)
    ownership, parent_ownership = _duplicate_descriptor_leases(
        descriptor,
        parent_fd,
    )
    return CreatedFileToken(
        path=path,
        device=metadata.st_dev,
        inode=metadata.st_ino,
        size=metadata.st_size,
        mtime_ns=metadata.st_mtime_ns,
        sha256=sha256,
        ownership=ownership,
        parent_ownership=parent_ownership,
        parent_identities=parent_identities,
        created_directories=created_directories,
    )


def _current_parent_matches(
    parent: Path, expected_identities: tuple[tuple[int, int], ...]
) -> bool:
    try:
        _, descriptor, identities = _open_directory_chain(parent)
    except FileNotFoundError:
        return False
    try:
        return identities == expected_identities
    finally:
        os.close(descriptor)


def atomic_create_text(
    path: Path, text: str, *, encoding: str = "utf-8"
) -> CreatedFileToken:
    """Create a complete file through a pinned, symlink-free parent chain."""
    if not isinstance(path, Path):
        raise TypeError("path must be a pathlib.Path")
    if not isinstance(text, str):
        raise TypeError("text must be a str")

    payload = text.encode(encoding)
    payload_hash = hashlib.sha256(payload).hexdigest()
    absolute = _absolute_path(path)
    parent, parent_fd, parent_identities, created_directories = (
        _open_or_create_directory_chain(absolute.parent)
    )
    temporary_name = f".{absolute.name}.{uuid.uuid4().hex}.tmp"
    temporary_path = parent / temporary_name
    descriptor: int | None = None
    temporary_token: CreatedFileToken | None = None
    published_token: CreatedFileToken | None = None
    published = False
    try:
        create_flags = (
            os.O_RDWR
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        descriptor = os.open(
            temporary_name,
            create_flags,
            0o600,
            dir_fd=parent_fd,
        )
        with os.fdopen(descriptor, "wb", closefd=False) as handle:
            handle.write(payload)
            handle.flush()
            try:
                os.fsync(descriptor)
            except OSError:
                pass
        temporary_token = _token_from_descriptor(
            path=temporary_path,
            descriptor=descriptor,
            parent_fd=parent_fd,
            sha256=payload_hash,
            parent_identities=parent_identities,
        )
        _rename_noreplace_at(
            parent_fd,
            temporary_name,
            parent_fd,
            absolute.name,
            display_target=absolute,
        )
        published = True
        published_token = replace(
            temporary_token,
            path=absolute,
            created_directories=created_directories,
        )
        temporary_token = None

        if not _current_parent_matches(parent, parent_identities):
            raise OSError(f"parent directory chain changed during creation: {parent}")
        if not _file_entry_matches_at(parent_fd, absolute.name, published_token):
            raise OSError(f"created file changed during publication: {absolute}")
        _fsync_descriptor_best_effort(parent_fd)
        return published_token
    except BaseException as create_error:
        if descriptor is not None and temporary_token is None and published_token is None:
            try:
                temporary_token = _token_from_descriptor(
                    path=temporary_path,
                    descriptor=descriptor,
                    parent_fd=parent_fd,
                    sha256=_sha256_descriptor(descriptor),
                    parent_identities=parent_identities,
                )
            except OSError:
                temporary_token = None

        rollback_error: OSError | None = None
        removed = False
        try:
            if published and published_token is not None and _file_entry_matches_at(
                parent_fd, absolute.name, published_token
            ):
                removed = _remove_owned_file_at(
                    parent_fd, absolute.name, published_token
                )
            elif temporary_token is not None and _file_entry_matches_at(
                parent_fd, temporary_name, temporary_token
            ):
                removed = _remove_owned_file_at(
                    parent_fd, temporary_name, temporary_token
                )
            elif descriptor is None:
                removed = True
            else:
                metadata = os.fstat(descriptor)
                removed = metadata.st_nlink == 0
            if not removed:
                rollback_error = OSError(
                    f"refused to clean replaced or relocated temporary file: {temporary_path}"
                )
        except OSError as cleanup_error:
            rollback_error = cleanup_error
        internal_token = published_token if published else temporary_token
        if internal_token is not None:
            internal_token.ownership.close()
            internal_token.parent_ownership.close()

        try:
            rollback_created_files((), created_directories=created_directories)
        except OSError as directory_error:
            if rollback_error is None:
                rollback_error = directory_error
            else:
                rollback_error = OSError(
                    f"{rollback_error}; additional directory rollback failure: "
                    f"{directory_error}"
                )
        if rollback_error is not None:
            raise CrossResourceRollbackError(
                "atomic file creation", create_error, rollback_error
            ) from create_error
        raise
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(parent_fd)


def _fsync_descriptor_best_effort(descriptor: int) -> None:
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0)
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is not None:
        flags |= nofollow
    try:
        sync_descriptor = os.open(".", flags, dir_fd=descriptor)
    except OSError:
        return
    try:
        try:
            os.fsync(sync_descriptor)
        except OSError:
            pass
    finally:
        os.close(sync_descriptor)


def _fsync_directory_best_effort(directory: Path) -> None:
    o_directory = getattr(os, "O_DIRECTORY", None)
    if o_directory is None:
        return
    try:
        dir_fd = os.open(str(directory), o_directory)
    except OSError:
        return
    try:
        try:
            os.fsync(dir_fd)
        except OSError:
            pass
    finally:
        try:
            os.close(dir_fd)
        except OSError:
            pass


def scan_regular_file_nofollow(
    path: str | Path,
    consume: Callable[[int, bytes], None] | None = None,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    chunk_size: int = 1024 * 1024,
) -> str:
    """Hash a complete stable file, optionally passing chunks to trusted code.

    ``consume(offset, bytes)`` receives unverified bytes from the SAME stream
    being hashed. It must only collect bounded private state, never publish or
    act on it before this function returns successfully. No iterator is exposed:
    early consumer termination cannot bypass the final integrity checks.
    """
    if not isinstance(path, (str, Path)):
        raise TypeError("path must be a string or pathlib.Path")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if expected_size is not None and (type(expected_size) is not int or expected_size < 0):
        raise ValueError("expected_size must be a nonnegative integer")
    if expected_sha256 is not None and (
        not isinstance(expected_sha256, str) or len(expected_sha256) != 64
        or any(character not in "0123456789abcdef" for character in expected_sha256)
    ):
        raise ValueError("expected_sha256 must be a lowercase SHA-256 digest")

    absolute = _absolute_path(Path(path))
    descriptor, ancestor_identities, opened_state = _open_regular_path_nofollow(
        absolute
    )
    try:
        if expected_size is not None and opened_state[2] != expected_size:
            raise OSError(f"regular file size mismatch: {absolute}")
        digest = hashlib.sha256()
        offset = 0
        while True:
            chunk = os.read(descriptor, min(chunk_size, opened_state[2] - offset + 1))
            if not chunk:
                break
            if offset + len(chunk) > opened_state[2]:
                raise OSError(f"regular file grew while hashing: {absolute}")
            digest.update(chunk)
            if consume is not None:
                consume(offset, chunk)
            offset += len(chunk)
        if offset != opened_state[2]:
            raise OSError(f"regular file size changed while hashing: {absolute}")
        finished = os.fstat(descriptor)
        finished_state = (
            finished.st_dev,
            finished.st_ino,
            finished.st_size,
            finished.st_mtime_ns,
            finished.st_ctime_ns,
            finished.st_nlink,
        )
        if finished_state != opened_state:
            raise OSError(f"regular file changed while hashing: {absolute}")

        try:
            current_descriptor, current_ancestors, current_state = (
                _open_regular_path_nofollow(absolute)
            )
        except FileNotFoundError as exc:
            raise OSError(f"path changed while hashing regular file: {absolute}") from exc
        else:
            os.close(current_descriptor)
        if current_ancestors != ancestor_identities or current_state != finished_state:
            raise OSError(f"path changed while hashing regular file: {absolute}")
        result = digest.hexdigest()
        if expected_sha256 is not None and result != expected_sha256:
            raise OSError(f"regular file SHA-256 mismatch: {absolute}")
        return result
    finally:
        os.close(descriptor)


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Hash a stable, singly linked regular file through symlink-free ancestors."""
    return scan_regular_file_nofollow(path, chunk_size=chunk_size)


__all__ = [
    "StableDirectorySnapshot",
    "file_sha256",
    "parse_json_strict",
    "read_regular_bytes_nofollow",
    "scan_regular_file_nofollow",
    "serialize_json_strict",
    "snapshot_directory_nofollow",
]
