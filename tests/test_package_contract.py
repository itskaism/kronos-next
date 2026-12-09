from __future__ import annotations

import configparser
from email import message_from_bytes
import hashlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from zipfile import ZipFile

import pytest
from packaging.specifiers import SpecifierSet
from packaging.requirements import Requirement



pytestmark = pytest.mark.package

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CONSOLE_SCRIPTS = {
    "kronos-forecast",
    "kronos-research",
    "kronos-dukascopy",
}
RUNTIME_PACKAGES = {"kronos_next", "kronos_ops", "model", "finetune", "finetune_csv"}
SOURCE_ONLY_PACKAGES = {"webui"}


def _build_wheel(output_dir: Path) -> Path:
    subprocess.run(
        [
            sys.executable,
            "scripts/build_wheel.py",
            "--out-dir",
            str(output_dir),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    wheels = list(output_dir.glob("*.whl"))
    assert len(wheels) == 1
    return wheels[0]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_wheel_contains_only_supported_runtime_packages(tmp_path: Path):
    wheel = _build_wheel(tmp_path)
    with ZipFile(wheel) as archive:
        names = archive.namelist()

    packaged = {
        name.split("/", maxsplit=1)[0]
        for name in names
        if "/" in name and ".dist-info/" not in name
    }
    assert packaged == RUNTIME_PACKAGES
    assert packaged.isdisjoint(SOURCE_ONLY_PACKAGES)
    assert not any("/node_modules/" in name or name.endswith(".test.cjs") for name in names)


def test_wheel_exposes_the_supported_console_scripts(tmp_path: Path):
    wheel = _build_wheel(tmp_path)
    with ZipFile(wheel) as archive:
        entry_points_path = next(
            name for name in archive.namelist() if name.endswith(".dist-info/entry_points.txt")
        )
        entry_points_text = archive.read(entry_points_path).decode("utf-8")

    parser = configparser.ConfigParser()
    parser.read_string(entry_points_text)
    assert set(parser["console_scripts"]) == EXPECTED_CONSOLE_SCRIPTS


def test_wheel_plotting_dependencies_are_optional(tmp_path: Path):
    wheel = _build_wheel(tmp_path)
    with ZipFile(wheel) as archive:
        metadata_path = next(name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
        metadata = message_from_bytes(archive.read(metadata_path))
    requirements = [Requirement(value) for value in metadata.get_all("Requires-Dist", [])]
    for name in ("matplotlib", "pillow"):
        matching = [requirement for requirement in requirements if requirement.name.lower() == name]
        assert len(matching) == 1
        assert not matching[0].marker.evaluate({"extra": ""})
        assert matching[0].marker.evaluate({"extra": "plotting"})


def test_wheel_namespace_imports_outside_checkout(tmp_path: Path):
    wheel = _build_wheel(tmp_path / "dist")
    installed = tmp_path / "installed"
    with ZipFile(wheel) as archive:
        archive.extractall(installed)
    outside = tmp_path / "outside"
    outside.mkdir()
    code = (
        "import sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(installed)!r}); "
        "import kronos_next, model; "
        "assert kronos_next.Kronos is model.Kronos; "
        "assert kronos_next.KronosPredictor is model.KronosPredictor; "
        f"assert Path(kronos_next.__file__).is_relative_to({str(installed)!r}); "
        f"assert Path(model.__file__).is_relative_to({str(installed)!r}); "
        "assert 'matplotlib' not in sys.modules"
    )
    subprocess.run([sys.executable, "-I", "-c", code], cwd=outside, check=True, capture_output=True, text=True)


def test_clean_staged_wheel_is_byte_reproducible(tmp_path: Path):
    first = _build_wheel(tmp_path / "first")
    second = _build_wheel(tmp_path / "second")
    assert _sha256(first) == _sha256(second)
    assert first.read_bytes() == second.read_bytes()


def test_clean_staged_wheel_is_independent_of_caller_umask(tmp_path: Path):
    previous = os.umask(0o022)
    try:
        permissive = _build_wheel(tmp_path / "umask-022")
        os.umask(0o077)
        restrictive = _build_wheel(tmp_path / "umask-077")
    finally:
        os.umask(previous)

    assert _sha256(permissive) == _sha256(restrictive)
    assert permissive.read_bytes() == restrictive.read_bytes()




def test_source_date_epoch_ignores_external_override(monkeypatch) -> None:
    import scripts.build_wheel as wheel_builder

    observed: list[tuple[list[str], dict]] = []

    def fake_run(command, **kwargs):
        observed.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, stdout="315532800\n")

    monkeypatch.setenv("SOURCE_DATE_EPOCH", "4102444800")
    monkeypatch.setenv("GIT_DIR", "/hostile/repository.git")
    monkeypatch.setattr(wheel_builder.subprocess, "run", fake_run)

    source_commit = "a" * 40
    assert wheel_builder._source_date_epoch(source_commit) == 315532800
    assert len(observed) == 1
    command, kwargs = observed[0]
    assert command == [
        "git",
        "--no-replace-objects",
        "--no-optional-locks",
        "-C",
        str(ROOT),
        "show",
        "-s",
        "--format=%ct",
        source_commit,
    ]
    assert "cwd" not in kwargs
    assert kwargs["env"]["GIT_NO_REPLACE_OBJECTS"] == "1"
    assert kwargs["env"]["GIT_OPTIONAL_LOCKS"] == "0"
    assert set(name for name in kwargs["env"] if name.startswith("GIT_")) == {
        "GIT_NO_REPLACE_OBJECTS",
        "GIT_OPTIONAL_LOCKS",
    }


def test_clean_stage_excludes_untracked_package_files(tmp_path: Path, monkeypatch) -> None:
    import scripts.build_wheel as wheel_builder

    root = tmp_path / "repo"
    for relative_path, payload in {
        "LICENSE": "license\n",
        "README.md": "readme\n",
        "pyproject.toml": "[build-system]\n",
        "kronos_next/__init__.py": "TRACKED = True\n",
        "kronos_ops/__init__.py": "TRACKED = True\n",
        "model/__init__.py": "TRACKED = True\n",
        "finetune/utils/__init__.py": "TRACKED = True\n",
        "finetune_csv/preprocessing.py": "TRACKED = True\n",
    }.items():
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=root, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.invalid"], cwd=root, check=True
    )
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-qm", "fixture"], cwd=root, check=True)

    untracked = root / "kronos_ops" / "untracked_probe.py"
    untracked.write_text("SHOULD_NOT_SHIP = True\n", encoding="utf-8")
    (root / "kronos_ops" / "__init__.py").write_text(
        "DIRTY = True\n", encoding="utf-8"
    )
    destination = tmp_path / "staged"
    destination.mkdir()
    monkeypatch.setattr(wheel_builder, "ROOT", root)
    source_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()

    wheel_builder._stage_source(
        destination,
        source_commit=source_commit,
        source_date_epoch=315532800,
    )

    assert (destination / "kronos_ops" / "__init__.py").read_text(
        encoding="utf-8"
    ) == "TRACKED = True\n"
    assert not (destination / "kronos_ops" / "untracked_probe.py").exists()


def test_git_reads_ignore_ambient_git_environment(
    tmp_path: Path, monkeypatch
) -> None:
    import scripts.build_wheel as wheel_builder

    root = tmp_path / "root"
    other = tmp_path / "other"
    for repo, payload in ((root, "root\n"), (other, "other\n")):
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True)
        subprocess.run(
            ["git", "config", "user.email", "test@example.invalid"],
            cwd=repo,
            check=True,
        )
        (repo / "README.md").write_text(payload, encoding="utf-8")
        subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-qm", "fixture"], cwd=repo, check=True)

    expected = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    monkeypatch.setattr(wheel_builder, "ROOT", root)
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.repositoryformatversion")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "0")

    assert wheel_builder._source_commit() == expected


def test_git_reads_ignore_replacement_objects(tmp_path: Path, monkeypatch) -> None:
    import scripts.build_wheel as wheel_builder

    root = tmp_path / "repo"
    for relative_path, payload in {
        "LICENSE": "license\n",
        "README.md": "readme\n",
        "pyproject.toml": "[build-system]\n",
        "kronos_next/__init__.py": "TRACKED = True\n",
        "kronos_ops/__init__.py": '"""ORIGINAL_TREE"""\n',
        "model/__init__.py": "TRACKED = True\n",
        "finetune/utils/__init__.py": "TRACKED = True\n",
        "finetune_csv/preprocessing.py": "TRACKED = True\n",
    }.items():
        target = root / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(payload, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=root, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.invalid"],
        cwd=root,
        check=True,
    )
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-qm", "original"], cwd=root, check=True)
    original = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()

    (root / "kronos_ops" / "__init__.py").write_text(
        "REPLACEMENT_TREE = True\n", encoding="utf-8"
    )
    subprocess.run(["git", "add", "kronos_ops/__init__.py"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-qm", "replacement"], cwd=root, check=True)
    replacement = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    subprocess.run(["git", "checkout", "-q", "--detach", original], cwd=root, check=True)
    subprocess.run(["git", "replace", original, replacement], cwd=root, check=True)

    monkeypatch.setattr(wheel_builder, "ROOT", root)
    source_commit = wheel_builder._source_commit()
    record = next(
        item
        for item in wheel_builder._tracked_source_files(source_commit)
        if item[0] == Path("kronos_ops/__init__.py")
    )

    assert source_commit == original
    assert wheel_builder._git_blob_bytes(record[2]) == b'"""ORIGINAL_TREE"""\n'


def test_clean_stage_rejects_committed_symlinks(
    tmp_path: Path, monkeypatch
) -> None:
    import scripts.build_wheel as wheel_builder

    root = tmp_path / "repo"
    for relative_path, payload in {
        "LICENSE": "license\n",
        "README.md": "readme\n",
        "pyproject.toml": "[build-system]\n",
        "kronos_next/__init__.py": "TRACKED = True\n",
        "kronos_ops/__init__.py": "TRACKED = True\n",
        "model/__init__.py": "TRACKED = True\n",
        "finetune/utils/__init__.py": "TRACKED = True\n",
        "finetune_csv/preprocessing.py": "TRACKED = True\n",
    }.items():
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")
    (root / "model" / "link.py").symlink_to("__init__.py")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=root, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.invalid"],
        cwd=root,
        check=True,
    )
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-qm", "fixture"], cwd=root, check=True)
    source_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    monkeypatch.setattr(wheel_builder, "ROOT", root)

    with pytest.raises(ValueError, match="regular Git blob.*model/link.py"):
        wheel_builder._stage_source(
            tmp_path / "staged",
            source_commit=source_commit,
            source_date_epoch=315532800,
        )


def test_builder_restores_caller_umask_after_failure(tmp_path: Path, monkeypatch) -> None:
    import scripts.build_wheel as wheel_builder

    def fail(_output_dir: Path) -> Path:
        assert os.umask(0o022) == 0o022
        os.umask(0o022)
        raise RuntimeError("fixture failure")

    monkeypatch.setattr(wheel_builder, "_build_wheel_with_normalized_umask", fail)
    previous = os.umask(0o077)
    try:
        with pytest.raises(RuntimeError, match="fixture failure"):
            wheel_builder.build_wheel(tmp_path)
        observed = os.umask(0o077)
        assert observed == 0o077
    finally:
        os.umask(previous)


def test_build_environment_is_minimal_and_ignores_host_overrides(
    tmp_path: Path, monkeypatch
) -> None:
    import scripts.build_wheel as wheel_builder

    monkeypatch.setenv("PATH", "/trusted/bin")
    for name in (
        "HF_TOKEN",
        "HTTPS_PROXY",
        "PIP_INDEX_URL",
        "PYTHONPATH",
        "UV_CONFIG_FILE",
        "UV_INDEX",
        "UV_NO_BUILD_ISOLATION",
        "UV_OFFLINE",
    ):
        monkeypatch.setenv(name, "attacker-controlled")

    environment = wheel_builder._build_environment(
        source_date_epoch=315532800,
        home=tmp_path / "home",
        temporary_directory=tmp_path / "tmp",
    )
    assert environment == {
        "HOME": str(tmp_path / "home"),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PATH": "/trusted/bin",
        "SOURCE_DATE_EPOCH": "315532800",
        "TMPDIR": str(tmp_path / "tmp"),
        "UV_NO_PROGRESS": "1",
    }


def test_builder_pins_uv_and_forces_isolated_pep517() -> None:
    import scripts.build_wheel as wheel_builder

    source = (ROOT / "scripts" / "build_wheel.py").read_text(encoding="utf-8")
    assert wheel_builder.UV_VERSION == "0.11.21"
    for token in (
        '"--force-pep517"',
        '"--no-cache"',
        '"--no-config"',
        '"--no-sources"',
        '"--no-python-downloads"',
        '"--default-index"',
        '"--index-strategy"',
        '"first-index"',
        '"--keyring-provider"',
        '"disabled"',
    ):
        assert token in source
    assert wheel_builder.PYPI_INDEX == "https://pypi.org/simple"
    assert '"--no-build-isolation"' not in source
    assert '"--offline"' not in source




def test_wheel_metadata_caps_the_verified_python_range(tmp_path: Path) -> None:
    wheel = _build_wheel(tmp_path)
    with ZipFile(wheel) as archive:
        metadata_path = next(
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        metadata = archive.read(metadata_path).decode("utf-8")
    requires_python = next(
        line.removeprefix("Requires-Python: ")
        for line in metadata.splitlines()
        if line.startswith("Requires-Python: ")
    )
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert SpecifierSet(requires_python) == SpecifierSet(declared["project"]["requires-python"])


def test_wheel_is_published_under_the_kronos_next_distribution_name(tmp_path: Path) -> None:
    wheel = _build_wheel(tmp_path)
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "version"
    ]
    assert wheel.name == f"kronos_next-{version}-py3-none-any.whl"
    with ZipFile(wheel) as archive:
        metadata_path = next(
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        metadata = archive.read(metadata_path).decode("utf-8")
    assert metadata_path == f"kronos_next-{version}.dist-info/METADATA"
    assert "Name: kronos-next" in metadata.splitlines()
