from __future__ import annotations

import errno
import json
import os
import socket
import subprocess
import sys

import pytest

from scripts import run_network_isolated


@pytest.mark.skipif(
    os.environ.get("KRONOS_NETWORK_NAMESPACE") != "1",
    reason="integration assertion runs only inside the CI network namespace",
)
def test_namespace_child_has_loopback_without_privilege() -> None:
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json, os, socket
from pathlib import Path
server = socket.socket()
server.bind(("127.0.0.1", 0))
server.listen()
client = socket.socket()
client.settimeout(2)
client.connect(server.getsockname())
peer, _ = server.accept()
client.sendall(b"isolated")
assert peer.recv(8) == b"isolated"
status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
print(json.dumps({"uid": os.getuid(), "gid": os.getgid(), "groups": os.getgroups(),
                  "caps": int(status["CapEff"].strip(), 16),
                  "no_new_privs": int(status["NoNewPrivs"].strip())}))
""",
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert child.returncode == 0, child.stderr
    report = json.loads(child.stdout)
    assert report["uid"] == os.getuid() != 0
    assert report["gid"] == os.getgid()
    assert report["groups"] == os.getgroups()
    assert report["caps"] == 0
    assert report["no_new_privs"] == 1


def test_namespace_command_refuses_missing_tools(monkeypatch) -> None:
    monkeypatch.setattr(run_network_isolated.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError):
        run_network_isolated._namespace_command(["python", "-V"])


def test_namespace_preserves_native_worker_without_widening_environment(monkeypatch) -> None:
    monkeypatch.setattr(run_network_isolated.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(run_network_isolated.sys, "platform", "linux")
    monkeypatch.setenv("KRONOS_RUST_BIN", "/tmp/compiled native worker")
    monkeypatch.setenv("PYTHONPATH", "/tmp/native-ext")
    monkeypatch.setenv("KRONOS_TEST_NATIVE_MODULE", "1")
    monkeypatch.setenv("KRONOS_TEST_NATIVE_WEB", "1")
    monkeypatch.setenv("KRONOS_WEB_TEST_SNAPSHOT", "/tmp/snapshot")
    monkeypatch.setenv("LD_PRELOAD", "/tmp/unapproved.so")
    monkeypatch.setenv("KRONOS_UNAPPROVED", "unapproved")
    command = run_network_isolated._namespace_command(["python", "-V"])
    assert "-i" in command
    assert "KRONOS_RUST_BIN=/tmp/compiled native worker" in command
    assert "PYTHONPATH=/tmp/native-ext" in command
    assert "KRONOS_TEST_NATIVE_MODULE=1" in command
    assert "KRONOS_TEST_NATIVE_WEB=1" in command
    assert "KRONOS_WEB_TEST_SNAPSHOT=/tmp/snapshot" in command
    assert not any(arg.startswith(("LD_PRELOAD=", "KRONOS_UNAPPROVED=")) for arg in command)


@pytest.mark.skipif(
    os.environ.get("KRONOS_NETWORK_NAMESPACE") != "1",
    reason="integration assertion runs only inside the CI network namespace",
)
def test_external_network_is_unreachable_in_a_child_process() -> None:
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import errno, json, socket; "
                "names=sorted(name for _,name in socket.if_nameindex()); "
                "print(json.dumps(names)); "
                "s=socket.socket(); s.settimeout(0.2); "
                "raise SystemExit("
                "0 if s.connect_ex(('198.51.100.1', 9)) == errno.ENETUNREACH else 2"
                ")"
            ),
        ],
        text=True,
        capture_output=True,
        timeout=5,
        check=False,
    )
    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout) == ["lo"]
    assert {name for _, name in socket.if_nameindex()} == {"lo"}
    assert errno.ENETUNREACH == 101 or sys.platform != "linux"


def test_disable_socket_blocks_connections_inside_xdist_workers(pytester) -> None:
    pytester.makepyfile(
        """
        import os
        import socket

        import pytest
        from pytest_socket import SocketBlockedError

        @pytest.mark.parametrize("attempt", range(2))
        def test_connect_is_refused(attempt):
            assert os.environ["PYTEST_XDIST_WORKER"].startswith("gw")
            with pytest.raises(SocketBlockedError):
                socket.create_connection(("192.0.2.1", 80), timeout=1)
        """
    )
    result = pytester.runpytest("-n", "2", "--disable-socket", "-p", "no:cacheprovider")
    result.assert_outcomes(passed=2)
