"""Private Linux subreaper for one Node invocation, including detached browsers.

Run in a separate process: subreaper/signal state must not alter the caller.
Only descendants spawned by this process can become its waitable children.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def _interrupted(signum, _frame):
    raise SystemExit(128 + signum)


def _own_descendants():
    if sys.platform != "linux":
        raise RuntimeError("Dukascopy process ownership requires Linux/WSL")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    libc.prctl.restype = ctypes.c_int
    parent = os.getppid()
    for option, value in ((36, 1), (1, signal.SIGTERM)):
        if libc.prctl(option, value, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "cannot establish private descendant ownership")
    if os.getppid() != parent:
        raise RuntimeError("caller exited before acquisition ownership was established")


def _signal_children(signum):
    children = Path(f"/proc/self/task/{os.getpid()}/children").read_text().split()
    for child in children:
        try:
            os.kill(int(child), signum)
        except ProcessLookupError:
            pass


def _reap_children():
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return False
        if pid == 0:
            return True


def _cleanup():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    deadline = time.monotonic() + 2
    while _reap_children():
        _signal_children(signal.SIGTERM if time.monotonic() < deadline else signal.SIGKILL)
        # Detached grandchildren are adopted here after their parent exits.
        time.sleep(0.01)


def main():
    node, bridge, timeout_text = sys.argv[1:]
    timeout = float(timeout_text)
    signal.signal(signal.SIGTERM, _interrupted)
    signal.signal(signal.SIGINT, _interrupted)
    _own_descendants()
    payload = sys.stdin.buffer.read(1024 * 1024 + 1)
    if len(payload) > 1024 * 1024:
        raise ValueError("JSON request exceeds 1 MiB")
    process = None
    status = 1
    stdout = stderr = b""
    try:
        process = subprocess.Popen([node, bridge], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            stdout, stderr = process.communicate(payload, timeout=timeout)
            status = process.returncode
        except subprocess.TimeoutExpired:
            status = 124
            stderr = f"Dukascopy operation exceeded {timeout} seconds; no complete capture is claimed\n".encode()
    finally:
        _cleanup()
        if process is not None:
            for stream in (process.stdin, process.stdout, process.stderr):
                stream.close()
            process.returncode = status
    sys.stdout.buffer.write(stdout)
    sys.stderr.buffer.write(stderr)
    return status


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Dukascopy process owner: {error}", file=sys.stderr)
        raise SystemExit(1)
