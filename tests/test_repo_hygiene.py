from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _tracked_files() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    return [Path(line) for line in result.stdout.splitlines() if line]


def test_project_tests_package_cannot_be_shadowed(tmp_path: Path):
    foreign_tests = tmp_path / "foreign" / "tests"
    foreign_tests.mkdir(parents=True)
    (foreign_tests / "__init__.py").write_text("", encoding="utf-8")
    (foreign_tests / "test_repo_hygiene.py").write_text(
        "FOREIGN_TEST_MODULE = True\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    pythonpath = [str(ROOT), str(foreign_tests.parent)]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from tests import test_repo_hygiene; print(test_repo_hygiene.__file__)",
        ],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )

    imported_path = Path(result.stdout.strip()).resolve()
    assert imported_path.is_relative_to((ROOT / "tests").resolve())


def test_no_secret_or_auth_bundle_files_are_tracked():
    forbidden_names = {
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
    }
    forbidden_suffixes = {".pem", ".p12", ".pfx", ".key"}

    offenders: list[str] = []
    for path in _tracked_files():
        name = path.name
        if name in forbidden_names:
            offenders.append(str(path))
        if name.startswith(".env") and name not in {".env.example", ".env.sample", ".env.template"}:
            offenders.append(str(path))
        if path.suffix.lower() in forbidden_suffixes:
            offenders.append(str(path))
        if any(part.lower() in {"credentials", "secrets"} for part in path.parts):
            offenders.append(str(path))

    assert offenders == []
