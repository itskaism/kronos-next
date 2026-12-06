"""webui/run.py ends with an error status when it cannot start.

It returned, or only printed, when the dependency check or the server start failed, so the process ended
with status 0 and a supervisor or a script could not tell.  Named by a reader of the fork
promax-mafker/Kronos.  Nothing is started here: the dependency check and the application are replaced.
"""
import importlib
import sys
import types

import pytest


def launcher(monkeypatch):
    run = importlib.import_module("webui.run")
    monkeypatch.setenv("KRONOS_WEBUI_OPEN_BROWSER", "false")
    return run


def test_missing_dependencies_end_with_an_error_status(monkeypatch):
    run = launcher(monkeypatch)
    monkeypatch.setattr(run, "check_dependencies", lambda: False)
    with pytest.raises(SystemExit) as stop:
        run.main()
    assert stop.value.code not in (0, None)


def test_a_server_that_cannot_start_ends_with_an_error_status(monkeypatch, capsys):
    run = launcher(monkeypatch)
    monkeypatch.setattr(run, "check_dependencies", lambda: True)

    def refuse(**kwargs):
        raise OSError("Address already in use")

    monkeypatch.setitem(sys.modules, "app", types.SimpleNamespace(app=types.SimpleNamespace(run=refuse)))
    with pytest.raises(SystemExit) as stop:
        run.main()
    assert stop.value.code not in (0, None)
    assert "Startup failed: Address already in use" in capsys.readouterr().out


def test_a_server_that_ran_and_was_stopped_ends_normally(monkeypatch):
    run = launcher(monkeypatch)
    monkeypatch.setattr(run, "check_dependencies", lambda: True)
    started = []
    monkeypatch.setitem(sys.modules, "app", types.SimpleNamespace(
        app=types.SimpleNamespace(run=lambda **kwargs: started.append(kwargs))))
    assert run.main() is None
    assert len(started) == 1 and started[0]["host"] == "127.0.0.1"
