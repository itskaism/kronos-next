#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UV_VERSION = "0.11.21"
PYPI_INDEX = "https://pypi.org/simple"
# Wheel file names use the normalized distribution name `kronos_next`.
WHEEL_GLOB = "kronos_next-*.whl"
STAGED_PATHS = (
    Path("LICENSE"),
    Path("README.md"),
    Path("pyproject.toml"),
    Path("kronos_next"),
    Path("kronos_ops"),
    Path("model"),
    Path("finetune/utils"),
    Path("finetune_csv"),
)


def _git_environment() -> dict[str, str]:
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("GIT_")
    }
    environment["GIT_NO_REPLACE_OBJECTS"] = "1"
    environment["GIT_OPTIONAL_LOCKS"] = "0"
    return environment


def _run_git(*arguments: str, text: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "git",
            "--no-replace-objects",
            "--no-optional-locks",
            "-C",
            str(ROOT),
            *arguments,
        ],
        env=_git_environment(),
        text=text,
        capture_output=True,
        check=True,
    )


def _source_commit() -> str:
    result = _run_git("rev-parse", "--verify", "HEAD^{commit}", text=True)
    commit = result.stdout.strip()
    if len(commit) not in {40, 64} or any(character not in "0123456789abcdef" for character in commit):
        raise ValueError("source commit must be a full lowercase Git object ID")
    return commit


def _source_date_epoch(source_commit: str) -> int:
    result = _run_git("show", "-s", "--format=%ct", source_commit, text=True)
    epoch = int(result.stdout.strip())
    if epoch < 315532800:
        raise ValueError("source commit timestamp must be at or after 1980-01-01")
    return epoch


def _tracked_source_files(source_commit: str) -> list[tuple[Path, str, str]]:
    result = _run_git(
        "ls-tree",
        "-r",
        "-z",
        source_commit,
        "--",
        *map(str, STAGED_PATHS),
    )
    records: list[tuple[Path, str, str]] = []
    for raw_record in result.stdout.split(b"\0"):
        if not raw_record:
            continue
        metadata, raw_path = raw_record.split(b"\t", maxsplit=1)
        mode, object_type, object_id = metadata.decode("ascii").split()
        relative_path = Path(os.fsdecode(raw_path))
        if mode not in {"100644", "100755"} or object_type != "blob":
            raise ValueError(
                f"package source must be a regular Git blob: {relative_path}"
            )
        records.append((relative_path, mode, object_id))

    relative_paths = [path for path, _mode, _object_id in records]
    if relative_paths != sorted(relative_paths):
        raise RuntimeError("git returned package source paths out of order")

    tracked = set(relative_paths)
    for required in STAGED_PATHS:
        if required in tracked:
            continue
        if not any(path.is_relative_to(required) for path in tracked):
            raise FileNotFoundError(
                f"required package source is absent from HEAD: {required}"
            )
    return records


def _git_blob_bytes(object_id: str) -> bytes:
    return _run_git("cat-file", "blob", object_id).stdout


def _stage_source(
    destination: Path, *, source_commit: str, source_date_epoch: int
) -> None:
    staged_files: list[Path] = []
    for relative_path, mode, object_id in _tracked_source_files(source_commit):
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"tracked package path escapes the repository: {relative_path}")
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_git_blob_bytes(object_id))
        target.chmod(0o755 if mode == "100755" else 0o644)
        os.utime(target, (source_date_epoch, source_date_epoch))
        staged_files.append(target)


def _validate_uv_version() -> None:
    result = subprocess.run(
        ["uv", "--version"],
        text=True,
        capture_output=True,
        check=True,
    )
    installed = result.stdout.strip().split()
    if installed[:2] != ["uv", UV_VERSION]:
        raise RuntimeError(
            f"wheel builder requires uv {UV_VERSION}, got {result.stdout.strip()!r}"
        )


def _build_environment(
    *, source_date_epoch: int, home: Path, temporary_directory: Path
) -> dict[str, str]:
    path = os.environ.get("PATH")
    if not path:
        raise RuntimeError("PATH is required to locate the pinned uv executable")
    return {
        "HOME": str(home),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PATH": path,
        "SOURCE_DATE_EPOCH": str(source_date_epoch),
        "TMPDIR": str(temporary_directory),
        "UV_NO_PROGRESS": "1",
    }


def build_wheel(output_dir: Path) -> Path:
    output_dir = output_dir.resolve()
    previous_umask = os.umask(0o022)
    try:
        return _build_wheel_with_normalized_umask(output_dir)
    finally:
        os.umask(previous_umask)


def _build_wheel_with_normalized_umask(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_dir.glob(WHEEL_GLOB))
    if existing:
        raise FileExistsError(
            f"output directory already contains a kronos-next wheel: {existing[0]}"
        )

    _validate_uv_version()
    source_commit = _source_commit()
    source_date_epoch = _source_date_epoch(source_commit)
    with tempfile.TemporaryDirectory(prefix="kronos-wheel-source-") as temp_dir:
        temporary_root = Path(temp_dir)
        staged_source = temporary_root / "source"
        build_home = temporary_root / "home"
        build_tmp = temporary_root / "tmp"
        staged_source.mkdir()
        build_home.mkdir(mode=0o700)
        build_tmp.mkdir(mode=0o700)
        _stage_source(
            staged_source,
            source_commit=source_commit,
            source_date_epoch=source_date_epoch,
        )
        env = _build_environment(
            source_date_epoch=source_date_epoch,
            home=build_home,
            temporary_directory=build_tmp,
        )
        subprocess.run(
            [
                "uv",
                "build",
                "--wheel",
                "--force-pep517",
                "--no-cache",
                "--no-config",
                "--no-sources",
                "--no-python-downloads",
                "--python",
                sys.executable,
                "--default-index",
                PYPI_INDEX,
                "--index-strategy",
                "first-index",
                "--keyring-provider",
                "disabled",
                "--out-dir",
                str(output_dir),
            ],
            cwd=staged_source,
            env=env,
            check=True,
        )

    wheels = sorted(output_dir.glob(WHEEL_GLOB))
    if len(wheels) != 1:
        raise RuntimeError(f"expected exactly one wheel, found {len(wheels)}")
    return wheels[0]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the supported kronos-next wheel from a clean staged source tree."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Empty output directory for the wheel.",
    )
    args = parser.parse_args()
    print(build_wheel(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
