from __future__ import annotations

import os

import pytest

pytest_plugins = ["pytester"]


def pytest_addoption(parser) -> None:
    parser.addoption(
        "--require-native-rust",
        action="store_true",
        help="Require an executable KRONOS_RUST_BIN instead of skipping native worker tests",
    )


def pytest_sessionstart(session) -> None:
    if session.config.getoption("--require-native-rust"):
        executable = os.environ.get("KRONOS_RUST_BIN")
        if not executable or not os.path.isfile(executable) or not os.access(executable, os.X_OK):
            raise pytest.UsageError(
                "--require-native-rust requires KRONOS_RUST_BIN to name an executable file"
            )


def _share_cores_between_xdist_workers() -> None:
    # Each pytest-xdist worker would otherwise start one PyTorch/OpenMP thread
    # per core. Runs before any test module imports torch; child processes
    # inherit it. An explicit OMP_NUM_THREADS or MKL_NUM_THREADS wins.
    workers = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "0"))
    if workers < 1:
        return
    if hasattr(os, "sched_getaffinity"):
        cores = len(os.sched_getaffinity(0))
    else:
        cores = os.cpu_count() or 1
    threads = str(max(1, cores // workers))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, threads)


_share_cores_between_xdist_workers()
