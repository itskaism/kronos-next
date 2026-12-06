from __future__ import annotations

import os

pytest_plugins = ["pytester"]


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
