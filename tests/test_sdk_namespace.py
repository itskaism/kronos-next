"""The public package aliases checkpoint-compatible classes and needs no plotting imports."""
import os
from pathlib import Path
import subprocess
import sys
import tomllib

from packaging.requirements import Requirement

import kronos_next
import model


ROOT = Path(__file__).resolve().parents[1]


def test_public_classes_are_legacy_class_objects():
    for name in kronos_next.__all__:
        assert getattr(kronos_next, name) is getattr(model, name)
    assert kronos_next.Kronos.__module__ == "model.kronos"


def test_core_import_does_not_import_plotting_backends():
    code = (
        "import sys; import kronos_next; "
        "assert 'matplotlib' not in sys.modules; "
        "assert 'PIL' not in sys.modules; "
        "assert 'plotly' not in sys.modules"
    )
    environment = {**os.environ, "PYTHONPATH": str(ROOT)}
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=environment, check=True,
                   capture_output=True, text=True)


def test_plotting_is_explicit_and_numerical_pins_keep_bounded_library_dependencies():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    exact = {"numpy", "pandas", "torch", "huggingface-hub", "safetensors"}
    for dependency in project["dependencies"]:
        requirement = Requirement(dependency)
        operators = {specifier.operator for specifier in requirement.specifier}
        assert operators == ({"=="} if requirement.name.lower().replace("_", "-") in exact else {">=", "<"})
    assert not any(dependency.lower().startswith(("matplotlib", "pillow")) for dependency in project["dependencies"])
    assert project["optional-dependencies"]["plotting"] == ["matplotlib==3.9.3", "Pillow==13.0.0"]


def test_supported_python_versions_select_one_compatible_numeric_pair():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["requires-python"] == ">=3.11,<3.14"
    for version in ("3.11", "3.12", "3.13"):
        selected = [Requirement(value) for value in project["dependencies"]
                    if Requirement(value).marker is None or Requirement(value).marker.evaluate({"python_version": version})]
        numeric = {item.name: str(item.specifier) for item in selected if item.name in ("numpy", "pandas")}
        assert numeric == ({"numpy": "==2.3.5", "pandas": "==2.3.3"} if version == "3.13"
                           else {"numpy": "==1.26.4", "pandas": "==2.2.2"})
    assert (ROOT / "requirements.txt").read_text().splitlines() == project["dependencies"]
