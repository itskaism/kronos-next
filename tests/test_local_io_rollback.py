"""Ownership-sensitive compensation tests for local evidence files."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


def test_rollback_removes_owned_file_and_created_directories(tmp_path: Path) -> None:
    from kronos_ops.local_io import atomic_create_text, rollback_created_files

    target = tmp_path / "new" / "nested" / "evidence.json"
    token = atomic_create_text(target, '{"ok": true}\n')

    rollback_created_files((token,))

    assert not target.exists()
    assert not (tmp_path / "new").exists()


def test_rollback_refuses_identical_bytes_from_different_inode(tmp_path: Path) -> None:
    from kronos_ops.local_io import atomic_create_text, rollback_created_files

    target = tmp_path / "new" / "evidence.json"
    token = atomic_create_text(target, '{"ok": true}\n')
    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(target.read_bytes())
    replacement_inode = replacement.stat().st_ino
    os.replace(replacement, target)

    with pytest.raises(OSError, match="refused or failed"):
        rollback_created_files((token,))

    assert target.read_text(encoding="utf-8") == '{"ok": true}\n'
    assert target.stat().st_ino == replacement_inode
    assert target.parent.exists()


def test_rollback_restores_replacement_that_lands_after_precheck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kronos_ops import local_io
    from kronos_ops.local_io import atomic_create_text, rollback_created_files

    target = tmp_path / "new" / "evidence.json"
    token = atomic_create_text(target, '{"owned": true}\n')
    replacement = tmp_path / "replacement.json"
    replacement.write_text('{"concurrent": true}\n', encoding="utf-8")
    replacement_inode = replacement.stat().st_ino
    real_rename = local_io._rename_noreplace_at
    injected = False

    def replace_then_rename(
        source_dir_fd: int,
        source_name: str,
        target_dir_fd: int,
        target_name: str,
        *,
        display_target: Path,
    ) -> None:
        nonlocal injected
        if (
            not injected
            and source_name == target.name
            and target_name.startswith(f".{target.name}.rollback.")
        ):
            injected = True
            os.replace(replacement, target)
        real_rename(
            source_dir_fd,
            source_name,
            target_dir_fd,
            target_name,
            display_target=display_target,
        )

    monkeypatch.setattr(local_io, "_rename_noreplace_at", replace_then_rename)

    with pytest.raises(OSError, match="refused or failed"):
        rollback_created_files((token,))

    assert target.read_text(encoding="utf-8") == '{"concurrent": true}\n'
    assert target.stat().st_ino == replacement_inode
    assert not list(target.parent.glob(f".{target.name}.rollback.*"))


def test_atomic_create_refuses_concurrent_target_and_cleans_owned_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kronos_ops import local_io
    from kronos_ops.local_io import CrossResourceRollbackError, atomic_create_text

    target = tmp_path / "new" / "evidence.json"
    real_rename = local_io._rename_noreplace_at
    injected = False

    def create_target_then_rename(
        source_dir_fd: int,
        source_name: str,
        target_dir_fd: int,
        target_name: str,
        *,
        display_target: Path,
    ) -> None:
        nonlocal injected
        if not injected and target_name == target.name:
            injected = True
            target.write_text('{"concurrent": true}\n', encoding="utf-8")
        real_rename(
            source_dir_fd,
            source_name,
            target_dir_fd,
            target_name,
            display_target=display_target,
        )

    monkeypatch.setattr(local_io, "_rename_noreplace_at", create_target_then_rename)

    with pytest.raises(CrossResourceRollbackError) as excinfo:
        atomic_create_text(target, '{"owned": true}\n')

    assert isinstance(excinfo.value.primary_error, FileExistsError)
    assert isinstance(excinfo.value.rollback_error, OSError)
    assert injected is True
    assert target.read_text(encoding="utf-8") == '{"concurrent": true}\n'
    assert target.parent.exists()
    assert not list(target.parent.glob(f".{target.name}.*.tmp"))


def test_atomic_create_publish_failure_cleans_temp_and_owned_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kronos_ops import local_io
    from kronos_ops.local_io import atomic_create_text

    target = tmp_path / "new" / "nested" / "evidence.json"
    real_rename = local_io._rename_noreplace_at

    def fail_target_publish(
        source_dir_fd: int,
        source_name: str,
        target_dir_fd: int,
        target_name: str,
        *,
        display_target: Path,
    ) -> None:
        if target_name == target.name:
            raise OSError("injected no-replace publish failure")
        real_rename(
            source_dir_fd,
            source_name,
            target_dir_fd,
            target_name,
            display_target=display_target,
        )

    monkeypatch.setattr(local_io, "_rename_noreplace_at", fail_target_publish)

    with pytest.raises(OSError, match="injected no-replace publish failure"):
        atomic_create_text(target, '{"owned": true}\n')

    assert not target.exists()
    assert not (tmp_path / "new").exists()
    assert not list(tmp_path.rglob(f".{target.name}.*.tmp"))


def test_atomic_create_post_write_failure_recaptures_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kronos_ops import local_io
    from kronos_ops.local_io import atomic_create_text

    target = tmp_path / "new" / "nested" / "evidence.json"
    real_token = local_io._token_from_descriptor
    calls = 0

    def fail_first_token(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("injected post-write metadata failure")
        return real_token(**kwargs)

    monkeypatch.setattr(local_io, "_token_from_descriptor", fail_first_token)

    with pytest.raises(OSError, match="injected post-write metadata failure"):
        atomic_create_text(target, '{"owned": true}\n')

    assert calls == 2
    assert not target.exists()
    assert not (tmp_path / "new").exists()
    assert not list(tmp_path.rglob(f".{target.name}.*.tmp"))

@pytest.mark.parametrize("dangling", [False, True])
def test_regular_reader_rejects_symlinked_ancestor(
    tmp_path: Path, dangling: bool
) -> None:
    from kronos_ops.local_io import read_regular_text_nofollow

    outside = tmp_path / "outside"
    if not dangling:
        outside.mkdir()
        (outside / "evidence.json").write_text("outside\n", encoding="utf-8")
    linked = tmp_path / "linked"
    linked.symlink_to(outside, target_is_directory=True)

    with pytest.raises(OSError):
        read_regular_text_nofollow(linked / "evidence.json")


@pytest.mark.parametrize("dangling", [False, True])
def test_atomic_create_rejects_symlinked_ancestor_without_external_write(
    tmp_path: Path, dangling: bool
) -> None:
    from kronos_ops.local_io import atomic_create_text

    outside = tmp_path / "outside"
    if not dangling:
        outside.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(outside, target_is_directory=True)

    with pytest.raises(OSError):
        atomic_create_text(linked / "evidence.json", "owned\n")

    assert not (outside / "evidence.json").exists()


def test_regular_reader_rejects_hard_linked_evidence(tmp_path: Path) -> None:
    from kronos_ops.local_io import read_regular_text_nofollow

    source = tmp_path / "source.json"
    source.write_text("outside\n", encoding="utf-8")
    target = tmp_path / "evidence.json"
    os.link(source, target)

    with pytest.raises(OSError, match="singly linked regular file"):
        read_regular_text_nofollow(target)


def test_atomic_create_refuses_target_hard_linked_to_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kronos_ops import local_io
    from kronos_ops.local_io import CrossResourceRollbackError, atomic_create_text

    target = tmp_path / "new" / "evidence.json"
    real_rename = local_io._rename_noreplace_at
    injected = False

    def hard_link_then_rename(
        source_dir_fd: int,
        source_name: str,
        target_dir_fd: int,
        target_name: str,
        *,
        display_target: Path,
    ) -> None:
        nonlocal injected
        if not injected and target_name == target.name:
            injected = True
            os.link(
                source_name,
                target_name,
                src_dir_fd=source_dir_fd,
                dst_dir_fd=target_dir_fd,
                follow_symlinks=False,
            )
        real_rename(
            source_dir_fd,
            source_name,
            target_dir_fd,
            target_name,
            display_target=display_target,
        )

    monkeypatch.setattr(local_io, "_rename_noreplace_at", hard_link_then_rename)

    with pytest.raises(CrossResourceRollbackError) as excinfo:
        atomic_create_text(target, "owned\n")

    assert isinstance(excinfo.value.primary_error, FileExistsError)
    assert isinstance(excinfo.value.rollback_error, OSError)
    assert injected is True
    assert target.read_text(encoding="utf-8") == "owned\n"
    assert target.stat().st_nlink == 2
    assert list(target.parent.glob(f".{target.name}.*.tmp"))


def test_atomic_create_directory_open_failure_cleans_private_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kronos_ops import local_io
    from kronos_ops.local_io import atomic_create_text

    target = tmp_path / "new" / "nested" / "evidence.json"
    real_open = local_io.os.open
    injected = False

    def fail_private_directory_open(path, flags, *args, **kwargs):
        nonlocal injected
        if (
            not injected
            and isinstance(path, str)
            and path.startswith(".new.create.")
        ):
            injected = True
            raise OSError("injected private directory open failure")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(local_io.os, "open", fail_private_directory_open)

    with pytest.raises(OSError, match="injected private directory open failure"):
        atomic_create_text(target, "owned\n")

    assert injected is True
    assert not target.exists()
    assert not list(tmp_path.glob(".new.create.*"))


def test_rollback_uses_pinned_parent_without_touching_replacement_tree(
    tmp_path: Path,
) -> None:
    from kronos_ops.local_io import atomic_create_text, rollback_created_files

    target = tmp_path / "owned" / "evidence.json"
    token = atomic_create_text(target, "owned\n")
    moved_parent = tmp_path / "moved-owned"
    target.parent.replace(moved_parent)
    external = tmp_path / "external"
    external.mkdir()
    external_target = external / "evidence.json"
    external_target.write_text("external\n", encoding="utf-8")
    target.parent.symlink_to(external, target_is_directory=True)

    with pytest.raises(OSError, match="refused or failed"):
        rollback_created_files((token,))

    assert external_target.read_text(encoding="utf-8") == "external\n"
    assert not (moved_parent / "evidence.json").exists()
    assert moved_parent.is_dir()
    assert target.parent.is_symlink()


def test_live_ownership_prevents_inode_aba_and_preserves_replacement(
    tmp_path: Path,
) -> None:
    from kronos_ops.local_io import atomic_create_text, rollback_created_files

    target = tmp_path / "evidence.json"
    token = atomic_create_text(target, "owned\n")
    owned_inode = token.inode
    target.unlink()
    target.write_text("owned\n", encoding="utf-8")
    replacement_inode = target.stat().st_ino

    assert replacement_inode != owned_inode
    with pytest.raises(OSError, match="refused or failed"):
        rollback_created_files((token,))

    assert target.read_text(encoding="utf-8") == "owned\n"
    assert target.stat().st_ino == replacement_inode


def test_successful_release_closes_all_ownership_descriptors(tmp_path: Path) -> None:
    import gc
    from kronos_ops.local_io import atomic_create_text, release_created_files

    fd_root = Path("/proc/self/fd")
    tmp_prefix = str(tmp_path.resolve())
    gc.collect()
    before = len(tuple(fd_root.iterdir()))
    for index in range(25):
        token = atomic_create_text(
            tmp_path / f"run-{index}" / "evidence.json",
            "owned\n",
        )
        assert token.ownership_fd >= 0
        release_created_files((token,))
        with pytest.raises(OSError, match="released"):
            _ = token.ownership_fd
    after = len(tuple(fd_root.iterdir()))

    leaked = []
    for entry in fd_root.iterdir():
        try:
            target = os.readlink(entry)
        except OSError:
            continue
        if target.startswith(tmp_prefix):
            leaked.append(target)

    assert not leaked
    assert after <= before


def test_double_release_cannot_close_reused_unrelated_descriptor(
    tmp_path: Path,
) -> None:
    from kronos_ops.local_io import atomic_create_text, release_created_files

    token = atomic_create_text(tmp_path / "evidence.json", "owned\n")
    released_fd = token.ownership_fd
    release_created_files((token,))

    sentinel = tmp_path / "sentinel.txt"
    sentinel.write_text("sentinel\n", encoding="utf-8")
    opened: list[int] = []
    sentinel_fd: int | None = None
    try:
        for _ in range(128):
            descriptor = os.open(sentinel, os.O_RDONLY)
            opened.append(descriptor)
            if descriptor == released_fd:
                sentinel_fd = descriptor
                break
        assert sentinel_fd == released_fd

        release_created_files((token,))
        assert os.read(sentinel_fd, 64) == b"sentinel\n"
    finally:
        for descriptor in opened:
            try:
                os.close(descriptor)
            except OSError:
                pass


def test_second_ownership_dup_failure_leaks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kronos_ops import local_io
    from kronos_ops.local_io import atomic_create_text

    target = tmp_path / "evidence.json"
    fd_root = Path("/proc/self/fd")
    before = len(tuple(fd_root.iterdir()))
    real_dup = local_io.os.dup
    calls = 0

    def fail_second_dup(descriptor: int) -> int:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected parent ownership duplication failure")
        return real_dup(descriptor)

    monkeypatch.setattr(local_io.os, "dup", fail_second_dup)
    with pytest.raises(
        OSError, match="injected parent ownership duplication failure"
    ):
        atomic_create_text(target, "owned\n")

    assert calls == 4
    assert not target.exists()
    assert not list(tmp_path.glob(f".{target.name}.*.tmp"))
    assert len(tuple(fd_root.iterdir())) == before


def test_regular_byte_reader_rejects_replacement_during_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kronos_ops import local_io

    target = tmp_path / "checkpoint.bin"
    target.write_bytes(b"verified-bytes")
    replacement = tmp_path / "replacement.bin"
    replacement.write_bytes(b"attacker-bytes")
    real_read = local_io.os.read
    replaced = False

    def replace_after_first_read(descriptor: int, size: int) -> bytes:
        nonlocal replaced
        payload = real_read(descriptor, size)
        if not replaced:
            replaced = True
            replacement.replace(target)
        return payload

    monkeypatch.setattr(local_io.os, "read", replace_after_first_read)
    with pytest.raises(OSError, match="changed while reading"):
        local_io.read_regular_bytes_nofollow(target)

    assert replaced
    assert target.read_bytes() == b"attacker-bytes"


def test_regular_byte_reader_rejects_wrong_size_before_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kronos_ops import local_io

    target = tmp_path / "checkpoint.bin"
    target.write_bytes(b"verified-bytes")

    def unexpected_read(descriptor: int, size: int) -> bytes:
        raise AssertionError("size mismatch must fail before os.read")

    monkeypatch.setattr(local_io.os, "read", unexpected_read)
    with pytest.raises(OSError, match="size mismatch"):
        local_io.read_regular_bytes_nofollow(
            target, expected_size=target.stat().st_size + 1
        )


def test_regular_byte_reader_rejects_expected_size_above_resource_cap(
    tmp_path: Path
) -> None:
    from kronos_ops.local_io import read_regular_bytes_nofollow

    target = tmp_path / "checkpoint.bin"
    target.write_bytes(b"small")
    with pytest.raises(ValueError, match="expected_size cannot exceed max_bytes"):
        read_regular_bytes_nofollow(target, expected_size=257, max_bytes=256)


def test_directory_snapshot_rejects_symlinked_ancestor(tmp_path: Path) -> None:
    from kronos_ops.local_io import snapshot_directory_nofollow

    real = tmp_path / "real"
    target = real / "snapshot"
    target.mkdir(parents=True)
    (target / "config.json").write_text("{}", encoding="utf-8")
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)

    with pytest.raises(OSError):
        snapshot_directory_nofollow(linked / "snapshot", max_entries=1)


def test_directory_snapshot_rejects_entry_overflow_without_fd_leak(
    tmp_path: Path,
) -> None:
    from kronos_ops.local_io import snapshot_directory_nofollow

    target = tmp_path / "snapshot"
    target.mkdir()
    (target / "a").write_bytes(b"a")
    (target / "b").write_bytes(b"b")
    fd_root = Path("/proc/self/fd")
    before = len(tuple(fd_root.iterdir()))

    with pytest.raises(OSError, match="entry limit"):
        snapshot_directory_nofollow(target, max_entries=1)

    assert len(tuple(fd_root.iterdir())) == before


def test_directory_snapshot_rejects_mutation_during_scan_without_fd_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kronos_ops import local_io

    target = tmp_path / "snapshot"
    target.mkdir()
    (target / "a").write_bytes(b"a")
    real_scandir = local_io.os.scandir
    mutated = False

    def mutate_then_scan(descriptor: int):
        nonlocal mutated
        if not mutated:
            mutated = True
            (target / "b").write_bytes(b"b")
            os.utime(target, ns=(1_000_000_000, 1_000_000_000))
        return real_scandir(descriptor)

    fd_root = Path("/proc/self/fd")
    before = len(tuple(fd_root.iterdir()))
    monkeypatch.setattr(local_io.os, "scandir", mutate_then_scan)
    with pytest.raises(OSError, match="changed while listing"):
        local_io.snapshot_directory_nofollow(target, max_entries=2)

    assert mutated
    assert len(tuple(fd_root.iterdir())) == before


def test_directory_snapshot_rejects_same_layout_substitution_without_fd_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kronos_ops import local_io

    target = tmp_path / "snapshot"
    target.mkdir()
    (target / "config.json").write_bytes(b"original")
    replacement = tmp_path / "replacement"
    replacement.mkdir()
    (replacement / "config.json").write_bytes(b"attacker")
    displaced = tmp_path / "displaced"
    real_open_chain = local_io._open_directory_chain
    calls = 0

    def substitute_before_revalidation(path: Path):
        nonlocal calls
        calls += 1
        if calls == 2:
            target.rename(displaced)
            replacement.rename(target)
        return real_open_chain(path)

    fd_root = Path("/proc/self/fd")
    before = len(tuple(fd_root.iterdir()))
    monkeypatch.setattr(local_io, "_open_directory_chain", substitute_before_revalidation)
    with pytest.raises(OSError, match="path changed while listing"):
        local_io.snapshot_directory_nofollow(target, max_entries=1)

    assert calls == 2
    assert (target / "config.json").read_bytes() == b"attacker"
    assert (displaced / "config.json").read_bytes() == b"original"
    assert len(tuple(fd_root.iterdir())) == before


def test_directory_snapshot_success_returns_to_fd_baseline(tmp_path: Path) -> None:
    from kronos_ops.local_io import snapshot_directory_nofollow

    target = tmp_path / "snapshot"
    target.mkdir()
    (target / "config.json").write_bytes(b"{}")
    fd_root = Path("/proc/self/fd")
    before = len(tuple(fd_root.iterdir()))

    snapshot = snapshot_directory_nofollow(target, max_entries=1)

    assert snapshot is not None
    assert snapshot.entries == ("config.json",)
    assert len(tuple(fd_root.iterdir())) == before


@pytest.mark.parametrize("chunk_size", [1, 7, 64])
def test_verified_scan_retains_exact_cross_chunk_region(tmp_path, chunk_size):
    import hashlib
    from kronos_ops.local_io import scan_regular_file_nofollow, file_sha256

    payload = bytes(range(251)) * 3
    target = tmp_path / "bars.csv"
    target.write_bytes(payload)
    selected = bytearray()

    def collect(offset, chunk):
        end = offset + len(chunk)
        if offset < 311 and end > 61:
            selected.extend(chunk[max(0, 61 - offset):min(len(chunk), 311 - offset)])

    digest = hashlib.sha256(payload).hexdigest()
    assert scan_regular_file_nofollow(target, collect, expected_size=len(payload),
                                     expected_sha256=digest, chunk_size=chunk_size) == digest
    assert bytes(selected) == payload[61:311]
    assert file_sha256(target, chunk_size=chunk_size) == digest


@pytest.mark.parametrize("kind", ["ancestor_symlink", "file_symlink", "hardlink", "fifo"])
def test_verified_scan_rejects_unsafe_namespace_before_consuming(tmp_path, kind):
    from kronos_ops.local_io import scan_regular_file_nofollow

    directory = tmp_path / "real"
    directory.mkdir()
    original = directory / "bars.csv"
    original.write_bytes(b"timestamps,open\n2024-01-01,1\n")
    target = original
    if kind == "ancestor_symlink":
        alias = tmp_path / "alias"
        alias.symlink_to(directory, target_is_directory=True)
        target = alias / "bars.csv"
    elif kind == "file_symlink":
        target = tmp_path / "alias.csv"
        target.symlink_to(original)
    elif kind == "hardlink":
        os.link(original, tmp_path / "linked.csv")
    else:
        target = tmp_path / "fifo"
        os.mkfifo(target)
    consumed = []
    with pytest.raises(OSError):
        scan_regular_file_nofollow(target, lambda *value: consumed.append(value))
    assert consumed == []


@pytest.mark.parametrize("mutation", ["same_size", "truncate", "grow", "replace_file", "replace_ancestor", "add_hardlink"])
def test_verified_scan_rejects_stream_or_namespace_changes_without_fd_leak(tmp_path, mutation):
    import hashlib
    from kronos_ops.local_io import scan_regular_file_nofollow

    parent = tmp_path / "generation"
    parent.mkdir()
    target = parent / "bars.csv"
    payload = b"original-data-" * 100
    target.write_bytes(payload)
    changed = False

    def consume(offset, chunk):
        nonlocal changed
        if changed:
            return
        changed = True
        if mutation == "same_size":
            with target.open("r+b") as stream:
                stream.seek(len(payload) - 1)
                stream.write(b"X")
        elif mutation == "truncate":
            target.write_bytes(b"short")
        elif mutation == "grow":
            with target.open("ab") as stream:
                stream.write(b"extra")
        elif mutation == "replace_file":
            replacement = parent / "replacement"
            replacement.write_bytes(payload)
            replacement.replace(target)
        elif mutation == "replace_ancestor":
            parent.rename(tmp_path / "displaced")
            parent.mkdir()
            target.write_bytes(payload)
        else:
            os.link(target, tmp_path / "new-link")

    before = len(tuple(Path("/proc/self/fd").iterdir()))
    result = None
    with pytest.raises(OSError):
        result = scan_regular_file_nofollow(target, consume, expected_size=len(payload),
                                            expected_sha256=hashlib.sha256(payload).hexdigest(), chunk_size=16)
    assert changed and result is None
    assert len(tuple(Path("/proc/self/fd").iterdir())) == before


def test_verified_scan_rejects_wrong_digest_and_size_and_closes_on_callback_error(tmp_path):
    from kronos_ops.local_io import scan_regular_file_nofollow

    target = tmp_path / "bars.csv"
    target.write_bytes(b"complete")
    before = len(tuple(Path("/proc/self/fd").iterdir()))
    with pytest.raises(OSError, match="SHA-256 mismatch"):
        scan_regular_file_nofollow(target, expected_sha256="0" * 64)
    with pytest.raises(OSError, match="size mismatch"):
        scan_regular_file_nofollow(target, expected_size=99)

    def abort(*_):
        raise RuntimeError("trusted consumer failed")

    with pytest.raises(RuntimeError, match="consumer failed"):
        scan_regular_file_nofollow(target, abort)
    assert len(tuple(Path("/proc/self/fd").iterdir())) == before
