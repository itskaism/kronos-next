"""The public package aliases checkpoint-compatible classes and needs no plotting imports."""
import os
from pathlib import Path
import subprocess
import sys
import tomllib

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


def test_plotting_is_an_explicit_extra_and_core_pins_stay_exact():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert all("==" in dependency for dependency in project["dependencies"])
    assert not any(dependency.lower().startswith(("matplotlib", "pillow")) for dependency in project["dependencies"])
    assert project["optional-dependencies"]["plotting"] == ["matplotlib==3.9.3", "Pillow==13.0.0"]
