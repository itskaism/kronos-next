"""webui/start.sh installs nothing: missing dependencies stop it, as webui/run.py already does.

Seen by two readers of fork pull requests whose start scripts no longer install (yuqzyai/Kronos #1,
drsr79-cmyk/Kronos #1).  The script runs here with a
made-up ``python3`` whose dependency check fails and a made-up ``pip3`` that only leaves a mark.
"""
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_start_script(tmp_path, dependency_check_status: int):
    work, tools = tmp_path / "webui", tmp_path / "bin"
    work.mkdir()
    tools.mkdir()
    shutil.copy(ROOT / "webui" / "start.sh", work / "start.sh")
    (work / "app.py").write_text("")
    (work / "requirements.txt").write_text("")
    (tools / "python3").write_text(
        f'#!/bin/sh\n[ "$1" = "-c" ] && exit {dependency_check_status}\necho "$@" >> "{tmp_path}/app-was-started"\nexit 0\n')
    (tools / "pip3").write_text(f'#!/bin/sh\necho "$@" >> "{tmp_path}/pip-was-called"\nexit 0\n')
    (tools / "pip").write_text(f'#!/bin/sh\necho "$@" >> "{tmp_path}/pip-was-called"\nexit 0\n')
    for tool in ("python3", "pip3", "pip"):
        os.chmod(tools / tool, 0o755)
    return subprocess.run(["/bin/bash", "start.sh"], cwd=work, env={"PATH": f"{tools}:/usr/bin:/bin"},
                          capture_output=True, text=True, timeout=20)


def test_missing_dependencies_stop_the_script_and_nothing_is_installed(tmp_path):
    done = run_start_script(tmp_path, dependency_check_status=1)
    assert not (tmp_path / "pip-was-called").exists(), "the start script ran pip"
    assert done.returncode != 0, "missing dependencies must stop the script, not be installed"
    assert not (tmp_path / "app-was-started").exists()
    assert "requirements.txt" in done.stdout  # it says what to install, and leaves the installing to the user


def test_with_its_dependencies_the_script_starts_the_application(tmp_path):
    done = run_start_script(tmp_path, dependency_check_status=0)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "app-was-started").read_text().strip() == "app.py"
    assert not (tmp_path / "pip-was-called").exists()


def test_the_script_names_no_installer():
    text = (ROOT / "webui" / "start.sh").read_text(encoding="utf-8")
    commands = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith(("#", "echo "))]
    assert not any("pip" in line or "install" in line for line in commands), commands
