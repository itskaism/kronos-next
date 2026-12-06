from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path
from unittest import mock

import pytest

import scripts.verify_security_exceptions as verify_module
from scripts.verify_security_exceptions import (
    recompute_security_exceptions_hash,
    validate_security_exceptions_manifest,
    verify_security_exceptions,
)


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "evidence" / "security-exceptions.json"
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "tests.yml"
DOCUMENTATION_PATH = ROOT / "docs" / "security-exceptions.md"
LOCK_TEXT = """\
torch==2.13.0
setuptools==83.0.0
"""

# The real manifest is empty now that both advisories are patched, but the
# machinery that policed them must stay provably alive. These synthetic
# fixtures let the expiry, tampering, lock-mismatch, workflow and documentation
# guards keep exercising a populated manifest -- otherwise retiring the last
# exception would silently retire the tests protecting the next one.
_SYNTHETIC_EXCEPTION = {
    "advisory_id": "GHSA-test-0000-0000",
    "package": "torch",
    "locked_version": "2.13.0",
    "fixed_version": "2.14.0",
    "review_deadline": "2026-08-16",
}


def _manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _populated_manifest() -> dict:
    """The real manifest with one synthetic exception, hash recomputed."""
    manifest = _manifest()
    manifest["exceptions"] = [copy.deepcopy(_SYNTHETIC_EXCEPTION)]
    manifest["manifest_hash"] = recompute_security_exceptions_hash(manifest)
    return manifest


def _verify(**overrides):
    values = {
        "manifest": _manifest(),
        "runtime_lock_text": LOCK_TEXT,
        "workflow_text": WORKFLOW_PATH.read_text(encoding="utf-8"),
        "documentation_text": DOCUMENTATION_PATH.read_text(encoding="utf-8"),
        "source_tree_root": ROOT,
        "as_of": date(2026, 8, 2),
    }
    values.update(overrides)
    manifest = values.pop("manifest")
    return verify_security_exceptions(manifest, **values)


def test_real_security_exception_contract_is_valid_and_exact() -> None:
    receipt = _verify()
    assert receipt["status"] == "pass"
    # Both advisories were retired on 2026-08-05 after the checkpoint parity
    # gate passed under torch 2.13.0. pip-audit now runs with no --ignore-vuln
    # flags at all, so any new advisory fails the audit job outright.
    assert receipt["exception_ids"] == []


def test_exception_expires_fail_closed_on_review_deadline() -> None:
    # Exercised against a synthetic populated manifest: the expiry guard is
    # checked before the policy-match guard, so this still proves the deadline
    # itself fails closed rather than passing vacuously on an empty list.
    with pytest.raises(ValueError, match="expired on 2026-08-16"):
        validate_security_exceptions_manifest(
            _populated_manifest(), as_of=date(2026, 8, 16)
        )


def test_populated_manifest_is_rejected_while_no_exceptions_are_expected() -> None:
    # The inverse guard: with _EXPECTED_EXCEPTIONS empty, smuggling an entry
    # into the manifest must fail. Without this, the empty steady state would
    # be unpoliced in one direction.
    with pytest.raises(ValueError, match="exception policy mismatch"):
        validate_security_exceptions_manifest(
            _populated_manifest(), as_of=date(2026, 8, 2)
        )


def test_exception_manifest_hash_tampering_is_rejected() -> None:
    manifest = _populated_manifest()
    manifest["exceptions"][0]["locked_version"] = "0.0.0"
    with pytest.raises(ValueError, match="manifest_hash"):
        _verify(manifest=manifest)


def test_empty_manifest_hash_tampering_is_rejected() -> None:
    # The hash must still bind the empty manifest -- otherwise source_containment
    # could be edited freely once the exception list is empty.
    manifest = _manifest()
    manifest["source_containment"][0]["forbidden_api_prefixes"] = []
    with pytest.raises(ValueError, match="manifest_hash"):
        _verify(manifest=manifest)


def test_runtime_lock_version_must_match_exception_exactly() -> None:
    # The lock cross-check only runs over a populated exception list, and the
    # policy-match guard fires first -- so with _EXPECTED_EXCEPTIONS empty this
    # can no longer be reached through the real manifest. Patch the expectation
    # to match the synthetic entry, which isolates the lock check itself.
    manifest = _populated_manifest()
    with mock.patch.object(
        verify_module, "_EXPECTED_EXCEPTIONS", [copy.deepcopy(_SYNTHETIC_EXCEPTION)]
    ):
        with pytest.raises(ValueError, match="runtime lock mismatch for torch"):
            verify_security_exceptions(
                manifest,
                runtime_lock_text="torch==9.9.9\nsetuptools==83.0.0\n",
                workflow_text=WORKFLOW_PATH.read_text(encoding="utf-8"),
                documentation_text=DOCUMENTATION_PATH.read_text(encoding="utf-8"),
                source_tree_root=ROOT,
                as_of=date(2026, 8, 2),
            )


def test_workflow_ignore_set_must_match_manifest_exactly() -> None:
    # With no exceptions, the workflow must carry NO --ignore-vuln flags;
    # smuggling one in has to fail.
    workflow = WORKFLOW_PATH.read_text(encoding="utf-8").replace(
        "          --strict",
        "          --strict\n          --ignore-vuln GHSA-unknown-0000",
        1,
    )
    with pytest.raises(ValueError, match="ignore-vuln set mismatch"):
        _verify(workflow_text=workflow)


def test_documentation_must_match_machine_manifest() -> None:
    # With no exceptions, the documentation must declare no advisory sections.
    # Adding one has to fail even though the manifest is untouched.
    documentation = DOCUMENTATION_PATH.read_text(encoding="utf-8") + (
        "\n## GHSA-unknown-0000 - Phantom\n\n- Locked package: `phantom==1.0.0`.\n"
        "- Review deadline: 2099-01-01.\n"
    )
    with pytest.raises(ValueError, match="documented advisory set mismatch"):
        _verify(documentation_text=documentation)


def test_rehashed_coordinated_exception_policy_drift_is_rejected() -> None:
    # Even a fully self-consistent manifest+documentation pair must fail while
    # _EXPECTED_EXCEPTIONS is empty -- the hardcoded expectation is the anchor.
    manifest = _populated_manifest()
    documentation = DOCUMENTATION_PATH.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="exception policy mismatch"):
        _verify(manifest=manifest, documentation_text=documentation)


def test_rehashed_overbroad_manifest_still_requires_exact_workflow_and_lock() -> None:
    manifest = copy.deepcopy(_manifest())
    manifest["exceptions"].append(
        {
            "advisory_id": "ZZZ-2099-0001",
            "package": "urllib3",
            "locked_version": "2.7.0",
            "fixed_version": "2.8.0",
            "review_deadline": "2026-08-16",
        }
    )
    manifest["manifest_hash"] = recompute_security_exceptions_hash(manifest)
    with pytest.raises(
        ValueError,
        match="exception policy mismatch|runtime lock mismatch|ignore-vuln set mismatch",
    ):
        _verify(manifest=manifest)


def test_validator_cli_runs_without_project_package_on_pythonpath(tmp_path: Path) -> None:
    script = tmp_path / "verify_security_exceptions.py"
    shutil.copy2(ROOT / "scripts" / script.name, script)
    runtime_lock = tmp_path / "runtime-lock.txt"
    runtime_lock.write_text(LOCK_TEXT, encoding="utf-8")
    for root_name in ("kronos_ops", "model"):
        shutil.copytree(ROOT / root_name, tmp_path / root_name)
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": ""}
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--manifest",
            str(MANIFEST_PATH),
            "--runtime-lock",
            str(runtime_lock),
            "--workflow",
            str(WORKFLOW_PATH),
            "--documentation",
            str(DOCUMENTATION_PATH),
            "--source-tree-root",
            str(tmp_path),
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    receipt = json.loads(result.stdout)
    assert receipt["status"] == "pass"
    script_source = script.read_text(encoding="utf-8")
    assert "from kronos_ops" not in script_source
    assert "import kronos_ops" not in script_source


def test_manifest_declares_torchscript_source_containment() -> None:
    containment = _manifest()["source_containment"]
    assert containment == [
        {
            "advisory_id": "GHSA-rrmf-rvhw-rf47",
            "forbidden_api_prefixes": ["torch.jit"],
            "roots": ["kronos_ops", "model"],
        }
    ]


def _synthetic_source_tree(tmp_path: Path) -> None:
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "safe.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "kronos_ops").mkdir()
    for relative in verify_module._REVIEWED_REFLECTION_FILES:
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, tmp_path / relative)


def test_torchscript_containment_rejects_aliased_api(tmp_path: Path) -> None:
    _synthetic_source_tree(tmp_path)
    (tmp_path / "model" / "unsafe.py").write_text(
        "import torch as t\ncompiled = t.jit.script(lambda x: x)\n",
        encoding="utf-8",
    )
    manifest = copy.deepcopy(_manifest())
    manifest["source_containment"] = [
        {
            "advisory_id": "GHSA-rrmf-rvhw-rf47",
            "forbidden_api_prefixes": ["torch.jit"],
            "roots": ["kronos_ops", "model"],
        }
    ]
    manifest["manifest_hash"] = recompute_security_exceptions_hash(manifest)

    with pytest.raises(ValueError, match="torch.jit.*model/unsafe.py"):
        _verify(manifest=manifest, source_tree_root=tmp_path)


def test_rehashed_containment_policy_cannot_be_weakened() -> None:
    manifest = copy.deepcopy(_manifest())
    manifest["source_containment"][0]["forbidden_api_prefixes"] = [
        "torch.jit.script"
    ]
    manifest["manifest_hash"] = recompute_security_exceptions_hash(manifest)
    with pytest.raises(ValueError, match="source_containment policy mismatch"):
        _verify(manifest=manifest)


@pytest.mark.parametrize(
    "source",
    [
        "from torch import jit\n",
        "from torch.jit import script\n",
        "import importlib\nimportlib.import_module('torch.jit')\n",
        "__import__('torch.jit')\n",
        "compiled = __import__('torch').jit.script(lambda x: x)\n",
        "compiled = getattr(__import__('torch'), 'jit').script(lambda x: x)\n",
        "import torch\ncompiled = torch.__dict__['jit'].script(lambda x: x)\n",
        "import torch\nalias = torch\ncompiled = alias.jit.script(lambda x: x)\n",
        "import torch\ncompiled = getattr(torch, 'j' + 'it').script(lambda x: x)\n",
        "import torch\ncompiled = vars(torch)['jit'].script(lambda x: x)\n",
        "import torch\ncompiled = torch.__getattribute__('jit').script(lambda x: x)\n",
        "import sys\ncompiled = sys.modules['torch'].jit.script(lambda x: x)\n",
        "import importlib\ncompiled = importlib.__import__('torch').jit.script(lambda x: x)\n",
        "import pydoc\ncompiled = pydoc.locate('torch.jit.script')(lambda x: x)\n",
        "import inspect, torch\ncompiled = dict(inspect.getmembers(torch))['jit'].script(lambda x: x)\n",
        "import operator, torch\ncompiled = operator.methodcaller('__getattribute__', 'jit')(torch).script(lambda x: x)\n",
        "import torch\ncompiled = type(torch).__getattribute__(torch, 'jit').script(lambda x: x)\n",
        (
            "import ctypes\n"
            "load = ctypes.pythonapi.PyImport_ImportModule\n"
            "load.argtypes = [ctypes.c_char_p]\n"
            "load.restype = ctypes.py_object\n"
            "compiled = load(b'torch.jit').script(lambda x: x)\n"
        ),
        "import ctypes\nctypes.CDLL('libtorch.so')\n",
    ],
)
def test_torchscript_containment_rejects_import_reachability(
    tmp_path: Path, source: str
) -> None:
    _synthetic_source_tree(tmp_path)
    (tmp_path / "kronos_ops" / "unsafe.py").write_text(source, encoding="utf-8")

    with pytest.raises(
        ValueError,
        match=r"(torch\.jit|unreviewed reflection primitive).*kronos_ops/unsafe.py",
    ):
        _verify(source_tree_root=tmp_path)


def test_torchscript_containment_rejects_unreviewable_dynamic_import(
    tmp_path: Path,
) -> None:
    _synthetic_source_tree(tmp_path)
    (tmp_path / "model" / "unsafe.py").write_text(
        "name = bytes([116, 111, 114, 99, 104]).decode()\n"
        "compiled = __import__(name).jit.script(lambda x: x)\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=r"(torch\.jit|unreviewed reflection primitive).*model/unsafe.py",
    ):
        _verify(source_tree_root=tmp_path)


@pytest.mark.parametrize("relative", [
    "kronos_ops/__init__.py",
    "kronos_ops/experiment_matrix.py",
    "kronos_ops/research_training.py",
])
def test_reviewed_reflection_file_hash_drift_fails_closed(tmp_path: Path, relative: str) -> None:
    _synthetic_source_tree(tmp_path)
    (tmp_path / relative).write_text(
        "import importlib\nname = 'safe'\nimportlib.import_module(name)\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=f"reviewed reflection file hash mismatch.*{relative}",
    ):
        _verify(source_tree_root=tmp_path)



@pytest.mark.parametrize("relative", [
    "kronos_ops/__init__.py",
    "kronos_ops/experiment_matrix.py",
    "kronos_ops/research_training.py",
])
def test_reviewed_reflection_file_drift_without_reflection_fails_closed(
    tmp_path: Path, relative: str,
) -> None:
    _synthetic_source_tree(tmp_path)
    (tmp_path / relative).write_text(
        "VALUE = 1\n", encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match=f"reviewed reflection file hash mismatch.*{relative}",
    ):
        _verify(source_tree_root=tmp_path)


@pytest.mark.parametrize(
    ("injected_value", "match"),
    [("999", "duplicate key"), ("NaN", "non-finite")],
)
def test_validator_cli_rejects_ambiguous_manifest_without_project_import(
    tmp_path: Path, injected_value: str, match: str
) -> None:
    script = tmp_path / "verify_security_exceptions.py"
    shutil.copy2(ROOT / "scripts" / script.name, script)
    runtime_lock = tmp_path / "runtime-lock.txt"
    runtime_lock.write_text(LOCK_TEXT, encoding="utf-8")
    for root_name in ("kronos_ops", "model"):
        shutil.copytree(ROOT / root_name, tmp_path / root_name)
    canonical = MANIFEST_PATH.read_text(encoding="utf-8")
    hostile = canonical.replace(
        '  "schema_version": 2,',
        f'  "schema_version": {injected_value},\n  "schema_version": 2,',
        1,
    )
    manifest = tmp_path / "security-exceptions.json"
    manifest.write_text(hostile, encoding="utf-8")
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": ""}

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--manifest",
            str(manifest),
            "--runtime-lock",
            str(runtime_lock),
            "--workflow",
            str(WORKFLOW_PATH),
            "--documentation",
            str(DOCUMENTATION_PATH),
            "--source-tree-root",
            str(tmp_path),
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
    )

    assert result.returncode != 0
    assert match in result.stderr
    script_source = script.read_text(encoding="utf-8")
    assert "from kronos_ops" not in script_source
    assert "import kronos_ops" not in script_source


def test_standalone_security_serializer_rejects_non_scalar_unicode(
    tmp_path: Path,
) -> None:
    script = tmp_path / "verify_security_exceptions.py"
    script.write_text(
        (ROOT / "scripts" / "verify_security_exceptions.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import importlib.util; "
                f"s=importlib.util.spec_from_file_location('v', {str(script)!r}); "
                "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                "m._serialize_json_strict({'value':'\\ud800'}, label='probe')"
            ),
        ],
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": ""},
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "round-trip" in result.stderr or "Unicode scalar" in result.stderr


def test_source_containment_rejects_symlinked_source_root_ancestor(
    tmp_path: Path,
) -> None:
    real_root = tmp_path / "real"
    real_root.mkdir()
    _synthetic_source_tree(real_root)
    linked_root = tmp_path / "linked"
    linked_root.symlink_to(real_root, target_is_directory=True)

    with pytest.raises(
        ValueError,
        match="source_tree_root must be a regular directory without symlinks",
    ):
        _verify(source_tree_root=linked_root)


def test_source_containment_rejects_nested_symlinked_directory(
    tmp_path: Path,
) -> None:
    _synthetic_source_tree(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "unsafe.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "model" / "linked").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="rejects symlinked entries.*model/linked"):
        _verify(source_tree_root=tmp_path)


def test_source_containment_rejects_hard_linked_python_file(
    tmp_path: Path,
) -> None:
    _synthetic_source_tree(tmp_path)
    source = tmp_path / "outside.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "model" / "linked.py").hardlink_to(source)

    with pytest.raises(
        ValueError,
        match="singly linked regular files.*model/linked.py",
    ):
        _verify(source_tree_root=tmp_path)


def test_source_containment_rejects_file_replacement_during_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.verify_security_exceptions as verifier

    _synthetic_source_tree(tmp_path)
    target = tmp_path / "model" / "safe.py"
    real_read = verifier.os.read
    replaced = False

    def replace_after_read(descriptor: int, size: int) -> bytes:
        nonlocal replaced
        chunk = real_read(descriptor, size)
        if chunk and not replaced:
            opened = verifier.os.fstat(descriptor)
            current = target.stat()
            if (opened.st_dev, opened.st_ino) == (current.st_dev, current.st_ino):
                replaced = True
                replacement = target.with_suffix(".replacement")
                replacement.write_text("VALUE = 2\n", encoding="utf-8")
                replacement.replace(target)
        return chunk

    monkeypatch.setattr(verifier.os, "read", replace_after_read)
    with pytest.raises(ValueError, match="source file changed while reading.*model/safe.py"):
        _verify(source_tree_root=tmp_path)
    assert replaced