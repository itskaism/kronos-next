from pathlib import Path

import pytest


@pytest.mark.parametrize("invalid_worker", ["unset", "missing", "directory"])
def test_required_native_worker_cannot_silently_skip(pytester, monkeypatch, invalid_worker):
    pytester.makeconftest((Path(__file__).with_name("conftest.py")).read_text())
    pytester.makepyfile("""
        import os
        import pytest

        @pytest.mark.skipif(not os.environ.get('KRONOS_RUST_BIN'), reason='no worker')
        def test_native_case():
            pass
    """)
    if invalid_worker == "unset":
        monkeypatch.delenv("KRONOS_RUST_BIN", raising=False)
    else:
        worker = pytester.path if invalid_worker == "directory" else pytester.path / "missing"
        monkeypatch.setenv("KRONOS_RUST_BIN", str(worker))
    result = pytester.runpytest("--require-native-rust", "--disable-socket")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines([
        "ERROR: --require-native-rust requires KRONOS_RUST_BIN to name an executable file*"
    ])
