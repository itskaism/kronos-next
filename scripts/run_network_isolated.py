#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path


_ISOLATED_ENV = "KRONOS_NETWORK_NAMESPACE"
_PASSTHROUGH_ENV = (
    "HOME",
    "PATH",
    "PYTHONPATH",
    "HF_HOME",
    "KRONOS_CHECKPOINT_RECEIPT",
    "KRONOS_CHECKPOINT_SNAPSHOT",
    "KRONOS_RUST_BIN",
    "KRONOS_TEST_NATIVE_MODULE",
    "KRONOS_TEST_NATIVE_WEB",
    "KRONOS_WEB_TEST_SNAPSHOT",
    "TMPDIR",
    "XDG_CACHE_HOME",
)


def _interface_names() -> set[str]:
    return {name for _, name in socket.if_nameindex()}


def _assert_isolated_process_tree() -> None:
    interfaces = _interface_names()
    if interfaces != {"lo"}:
        raise RuntimeError(
            f"network namespace must expose only loopback; observed={sorted(interfaces)}"
        )

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json, socket; "
                "print(json.dumps(sorted(name for _, name in socket.if_nameindex())))"
            ),
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    child_interfaces = set(json.loads(probe.stdout))
    if child_interfaces != {"lo"}:
        raise RuntimeError(
            "network namespace was not inherited by a child process; "
            f"observed={sorted(child_interfaces)}"
        )


def _namespace_command(command: list[str]) -> list[str]:
    if sys.platform != "linux":
        raise RuntimeError("network-isolated test execution requires Linux")
    if not command:
        raise ValueError("a command is required after --")

    sudo = shutil.which("sudo")
    unshare = shutil.which("unshare")
    env = shutil.which("env")
    setpriv = shutil.which("setpriv")
    ip = shutil.which("ip")
    shell = shutil.which("sh")
    if any(tool is None for tool in (sudo, unshare, env, setpriv, ip, shell)):
        raise RuntimeError(
            "sudo, unshare, env, setpriv, ip, and sh are required for network isolation"
        )

    child_env = {
        _ISOLATED_ENV: "1",
        "HF_HUB_OFFLINE": "1",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TERM": "dumb",
        "UV_OFFLINE": "1",
    }
    child_env.update(
        (name, os.environ[name]) for name in _PASSTHROUGH_ENV if name in os.environ
    )
    assignments = [f"{name}={value}" for name, value in sorted(child_env.items())]
    script = Path(__file__).resolve(strict=True)
    groups = os.getgroups()
    group_args = ["--groups", ",".join(map(str, groups))] if groups else ["--clear-groups"]
    return [
        sudo,
        "-n",
        unshare,
        "--net",
        "--",
        shell,
        "-c",
        '"$1" link set lo up && shift && exec "$@"',
        "kronos-network-bootstrap",
        ip,
        setpriv,
        "--reuid",
        str(os.getuid()),
        "--regid",
        str(os.getgid()),
        *group_args,
        "--no-new-privs",
        env,
        "-i",
        *assignments,
        sys.executable,
        str(script),
        "--",
        *command,
    ]


def run_network_isolated(command: list[str]) -> int:
    if os.environ.get(_ISOLATED_ENV) == "1":
        _assert_isolated_process_tree()
        return subprocess.run(command, check=False).returncode
    return subprocess.run(_namespace_command(command), check=False).returncode


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] != "--" or len(args) == 1:
        raise SystemExit("usage: run_network_isolated.py -- COMMAND [ARG ...]")
    return run_network_isolated(args[1:])


if __name__ == "__main__":
    raise SystemExit(main())
