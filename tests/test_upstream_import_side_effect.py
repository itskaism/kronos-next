"""Importing the model package does not change sys.path.

model/kronos.py appended the relative entry "../" on import, which makes Python search the parent of
whatever the working directory is.  Upstream pull request #245 removes the same line.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(code, cwd):
    return subprocess.run([sys.executable, "-B", "-c", code], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def test_importing_the_model_package_leaves_sys_path_alone():
    code = "import sys; before = list(sys.path); import model, model.kronos; print(sys.path == before)"
    assert run(code, ROOT) == "True"


def test_the_model_still_imports_from_another_working_directory(tmp_path):
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
            "from model import Kronos, KronosTokenizer, KronosPredictor; print('ok')")
    assert run(code, tmp_path) == "ok"
