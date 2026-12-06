"""Offline QDM ownership/security checks using real files, locks and processes.

/bin/true is deliberately NOT a QDM emulator: its zero exit must never prove a
successful download/export. Real QDM acceptance is a separate integration run.
"""
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

from kronos_ops import qdm
from kronos_ops.qdm_dataset import get_qdm_dataset, publish_qdm_csv

pytestmark = [
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Native worker requires Linux process ownership"),
    pytest.mark.allow_hosts(["127.0.0.1"]),
]


def stand_in(path: Path, utility: str) -> None:
    """Make ``path`` run a system utility whatever name it is invoked under.

    A symlink is not enough: multi-call coreutils (Ubuntu 26.04) dispatch on
    argv[0] and reject the name ``qdmcli``.
    """
    path.unlink(missing_ok=True)
    path.write_text(f'#!/bin/sh\nexec {shutil.which(utility)} "$@"\n')
    path.chmod(0o755)


@pytest.fixture
def runtime(tmp_path):
    root = tmp_path / "runtime"
    (root / "internal").mkdir(parents=True)
    (root / "user" / "settings").mkdir(parents=True)
    (root / "user" / "data").mkdir()
    stand_in(root / "qdmcli", "true")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    (root / "internal" / "AppSettings.txt").write_text(f"<Settings><AppWebServerPortQDM>{port}</AppWebServerPortQDM></Settings>")
    (root / "user" / "settings" / "settings.xml").write_text(
        "<Settings><!-- retained --><parallelDownload>2</parallelDownload>"
        "<cdnParallelDownload>3</cdnParallelDownload><other>unchanged</other></Settings>"
    )
    with sqlite3.connect(root / "user" / "data" / "data.db") as connection:
        connection.execute("CREATE TABLE DATA (SYMBOL TEXT,TIMEFRAME TEXT,TIMEZONE TEXT,DATATYPE INT,ROWS INT,SOURCE INT DEFAULT 2,INSTRUMENT TEXT DEFAULT 'XAUUSD',USYMBOL TEXT DEFAULT 'XAUUSD')")
        connection.execute("INSERT INTO DATA (SYMBOL,TIMEFRAME,TIMEZONE,DATATYPE,ROWS) VALUES ('XAUUSD','M1','Etc/UCT',1,2)")
    return root


def manager(tmp_path, runtime):
    return qdm.JobManager(tmp_path / "data", runtime=runtime, state_dir=tmp_path / "state")


def stored_job(manager, status="running"):
    qdm._private_directory(manager.state_dir)
    identifier = "a" * 32
    job = {"id": identifier, "status": status, "phase": "preparing", "action": "publish", "symbol": "XAUUSD",
           "timeframe": "M1", "parallelism": manager.default_parallelism, "started_at": qdm._now(), "updated_at": qdm._now(),
           "finished_at": None, "progress_percent": None, "materialized_bytes": 0, "elapsed_seconds": 0,
           "materialized_bytes_per_second": None, "message": "Preparing.", "error": None, "dataset": None}
    path = manager._path(identifier)
    qdm._atomic_json(path, {"job": job, "runtime": str(manager.runtime), "data_dir": str(manager.data_dir)})
    qdm._atomic_json(manager.state_dir / "latest.json", {"id": identifier})
    return path, job


def wait_terminal(manager, identifier):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        job = manager.get(identifier)
        if job["status"] in qdm.TERMINAL:
            return job
        time.sleep(0.05)
    pytest.fail("Detached worker did not settle")


def test_native_stream_is_bounded_and_only_observed_numbers_escape():
    observed = qdm.NativeObservations()
    observed.feed(b"untrusted-output " * 50000)
    assert len(observed.buffer) <= 16384
    observed.feed(b"\nXAUUSD, Downloa")
    observed.feed(b"ding, 12.5%\n")
    assert observed.progress == 12.5
    assert not observed.completed
    observed.feed(b"EURUSD, Completed in 1s,100%\n")
    assert not observed.completed
    observed.feed(b"XAUUSD, Completed in 2s,100%\n")
    assert observed.completed
    observed.feed(b"License check failed: private diagnostics omitted\n")
    assert observed.activation_required


def test_transient_activation_warning_does_not_override_native_completion():
    observed = qdm.NativeObservations()
    observed.feed(b"License file validation has expired.\n")
    observed.feed(b"XAUUSD, Completed in 4s,100%\n")
    observed.check_exit(0, require_completion=True)
    assert observed.completed


@pytest.mark.parametrize("marker", [
    b"Failed to check license\n",
    b"Error - Invalid license file (8).\n",
    b"License file validation has expired.\n",
])
def test_final_activation_failure_is_not_zero_exit_success(marker):
    observed = qdm.NativeObservations()
    observed.feed(marker)
    with pytest.raises(qdm.QdmError) as error:
        observed.check_exit(0, require_completion=True)
    assert error.value.code == "activation_required"
    assert "invalid license" not in str(error.value).lower()


def test_runtime_flock_is_cross_process_and_not_state_directory_scoped(tmp_path, runtime):
    fd = qdm._lock(runtime)
    assert fd is not None
    try:
        assert qdm._lock(runtime) is None
        script = "from pathlib import Path; from kronos_ops.qdm import _lock; import sys; sys.exit(0 if _lock(Path(sys.argv[1])) is None else 9)"
        result = subprocess.run([sys.executable, "-c", script, str(runtime)], cwd=Path(__file__).resolve().parents[1], check=False)
        assert result.returncode == 0
        other = qdm.JobManager(tmp_path / "data", runtime=runtime, state_dir=tmp_path / "different-state")
        with pytest.raises(qdm.QdmError, match="already in use"):
            other.submit({"action": "publish", "symbol": "XAUUSD"})
    finally:
        os.close(fd)


def test_external_listener_is_busy_and_preserved(tmp_path, runtime):
    service = manager(tmp_path, runtime)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", qdm._port(runtime)))
        listener.listen()
        assert service.status()["external_busy"]
        with pytest.raises(qdm.QdmError) as error:
            service.submit({"action": "download", "symbol": "XAUUSD"})
        assert error.value.code == "busy"
        assert listener.fileno() >= 0


def test_stale_job_recovers_without_signalling_any_pid(tmp_path, runtime):
    service = manager(tmp_path, runtime)
    path, job = stored_job(service)
    # Deliberately include an unrelated live PID in private stale metadata.
    record = qdm._load(path)
    record["pid"] = os.getpid()
    qdm._atomic_json(path, record)
    result = service.get(job["id"])
    assert result["status"] == "interrupted"
    assert result["error"]["code"] == "interrupted"
    assert "pid" not in result
    assert str(tmp_path) not in json.dumps(service.status())


def test_cancellation_is_a_private_request_not_a_persisted_pid_signal(tmp_path, runtime):
    service = manager(tmp_path, runtime)
    path, job = stored_job(service)
    fd = qdm._lock(runtime)
    try:
        assert service.cancel(job["id"])["status"] == "cancelling"
        assert path.with_suffix(".cancel").exists()
        assert qdm._load(path)["job"]["status"] == "running"
    finally:
        os.close(fd)
    assert service.cancel(job["id"])["status"] == "interrupted"


def test_cancel_only_terminates_owned_process_group():
    owned = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        qdm._terminate_owned(owned)
        assert owned.poll() is not None
        assert unrelated.poll() is None
    finally:
        qdm._terminate_owned(owned)
        qdm._terminate_owned(unrelated)


def wait_for_process_condition(condition):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.01)
    pytest.fail("Owned process did not reach the expected state")


def process_stopped(pid):
    # A reparented descendant is reaped by init at any moment, and a /proc read
    # that races the reap fails with ESRCH after the open succeeded.
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except (FileNotFoundError, ProcessLookupError):
        return True


def descendant_script(pid_path, *, exit_leader, resistant):
    # Readiness is written only after the child has installed its signal policy.
    return (
        "import os, signal, time\n"
        "from pathlib import Path\n"
        f"ready = Path({str(pid_path)!r})\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        f"    signal.signal(signal.SIGTERM, {'signal.SIG_IGN' if resistant else 'signal.SIG_DFL'})\n"
        "    ready.with_suffix('.tmp').write_text(str(os.getpid()))\n"
        "    ready.with_suffix('.tmp').replace(ready)\n"
        "    time.sleep(60)\n"
        "else:\n"
        "    while not ready.exists(): time.sleep(0.01)\n"
        + ("    os._exit(0)\n" if exit_leader else "    time.sleep(60)\n")
    )


@pytest.mark.parametrize("exit_leader", [False, True])
@pytest.mark.parametrize("resistant", [False, True])
def test_owned_group_teardown_retains_leader_until_descendants_are_signalled(tmp_path, monkeypatch, exit_leader, resistant):
    ready = tmp_path / "descendant.pid"
    owned = subprocess.Popen(
        [sys.executable, "-c", descendant_script(ready, exit_leader=exit_leader, resistant=resistant)],
        start_new_session=True,
    )
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    signals = []
    real_killpg = os.killpg
    def checked_killpg(pgid, signum):
        if pgid == owned.pid:
            # waitid must still recognize the leader as our unreaped child,
            # including when it exited before teardown started.
            qdm._owned_exit(owned)
            assert os.getpgid(owned.pid) == owned.pid
            signals.append(signum)
        return real_killpg(pgid, signum)
    monkeypatch.setattr(qdm.os, "killpg", checked_killpg)
    try:
        wait_for_process_condition(ready.exists)
        descendant = int(ready.read_text())
        if exit_leader:
            wait_for_process_condition(lambda: qdm._owned_exit(owned) is not None)
        qdm._terminate_owned(owned)
        wait_for_process_condition(lambda: process_stopped(descendant))
        assert owned.returncode is not None
        assert signals == [signal.SIGTERM, signal.SIGKILL]
        assert unrelated.poll() is None
    finally:
        qdm._terminate_owned(owned)
        qdm._terminate_owned(unrelated)


@pytest.mark.parametrize("external_reap", [False, True])
def test_reaped_leader_never_authorizes_group_signals(monkeypatch, external_reap):
    owned = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        if external_reap:
            os.waitpid(owned.pid, 0)
            assert owned.returncode is None
        else:
            owned.wait()
        with monkeypatch.context() as patch:
            def forbidden_signal(*_args):
                pytest.fail("Reaped leader could identify a reused unrelated PGID")
            patch.setattr(qdm.os, "killpg", forbidden_signal)
            qdm._terminate_owned(owned)
        assert unrelated.poll() is None
    finally:
        qdm._terminate_owned(owned)
        qdm._terminate_owned(unrelated)


def test_native_exited_leader_does_not_wait_for_descendant_stdout(tmp_path, runtime):
    service = manager(tmp_path, runtime)
    path, _ = stored_job(service)
    (runtime / "qdmcli").unlink()
    (runtime / "qdmcli").symlink_to(sys.executable)
    ready = tmp_path / "descendant.pid"
    worker = qdm.Worker(path)
    watchdog = threading.Timer(10, lambda: setattr(worker, "stopping", True))
    watchdog.start()
    try:
        worker.native(["-c", descendant_script(ready, exit_leader=True, resistant=True)])
        assert not worker.stopping
        wait_for_process_condition(lambda: process_stopped(int(ready.read_text())))
    finally:
        watchdog.cancel()
        watchdog.join()


def test_native_environment_is_headless_utc_with_real_hostname(tmp_path, runtime, monkeypatch):
    path, _ = stored_job(manager(tmp_path, runtime))
    (runtime / "qdmcli").unlink()
    (runtime / "qdmcli").symlink_to(sys.executable)
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY"):
        monkeypatch.setenv(name, "broken-display")
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    monkeypatch.setenv("HOSTNAME", "wrong-host")
    monkeypatch.setenv("COMPUTERNAME", "wrong-host")
    qdm.Worker(path).native(["-c", (
        "import os; "
        "assert all(name not in os.environ for name in ('DISPLAY', 'WAYLAND_DISPLAY', 'XAUTHORITY')); "
        "assert os.environ['TZ'] == 'UTC'; "
        "assert os.environ['HOSTNAME'] == os.environ['COMPUTERNAME'] == os.uname().nodename"
    )])
    assert os.environ["DISPLAY"] == "broken-display"
    assert os.environ["TZ"] == "Asia/Tokyo"


@pytest.mark.parametrize("native", [False, True])
def test_protected_process_only_blocks_its_native_runtime(tmp_path, runtime, native):
    if os.geteuid() == 0:
        pytest.skip("The protected-process control requires an unprivileged reader")
    executable = sys.executable
    if native:
        (runtime / "qdmcli").unlink()
        (runtime / "qdmcli").symlink_to(sys.executable)
        executable = str(runtime / "qdmcli")
    script = (
        "import ctypes, sys; "
        "assert ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) == 0; "
        "print('ready', flush=True); sys.stdin.read()"
    )
    child = subprocess.Popen(
        [executable, "-c", script], cwd=runtime if native else tmp_path,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        assert child.stdout.readline().strip() == "ready"
        with pytest.raises(PermissionError):
            (Path("/proc") / str(child.pid) / "cwd").resolve(strict=True)
        assert qdm.external_busy(runtime) is native
    finally:
        qdm._terminate_owned(child)
        child.stdin.close()
        child.stdout.close()


def test_native_cancellation_stops_real_owned_child(tmp_path, runtime, monkeypatch):
    service = manager(tmp_path, runtime)
    path, _ = stored_job(service)
    stand_in(runtime / "qdmcli", "sleep")
    worker = qdm.Worker(path)
    real_popen = subprocess.Popen
    children = []
    def track(*args, **kwargs):
        child = real_popen(*args, **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(qdm.subprocess, "Popen", track)
    timer = threading.Timer(0.2, lambda: path.with_suffix(".cancel").touch())
    timer.start()
    try:
        with pytest.raises(qdm.Cancelled):
            worker.native(["60"])
        assert len(children) == 1
        assert children[0].poll() is not None
    finally:
        timer.join()
        for child in children:
            qdm._terminate_owned(child)


@pytest.mark.parametrize("action,code", [("download", "native_failed"), ("publish", "export_missing")])
def test_detached_zero_exit_is_not_success(tmp_path, runtime, action, code):
    service = manager(tmp_path, runtime)
    job = service.submit({"action": action, "symbol": "XAUUSD", "parallelism": 4})
    assert job["status"] == "queued"
    # Reconstructing the manager models a web-process reload, not a thread-local job.
    restarted = manager(tmp_path, runtime)
    final = wait_terminal(restarted, job["id"])
    assert final["status"] == "failed"
    assert final["error"]["code"] == code
    assert final["dataset"] is None
    assert str(tmp_path) not in json.dumps(final)
    assert get_qdm_dataset(service.data_dir) is None
    assert service.state_dir.stat().st_mode & 0o077 == 0
    assert service._path(job["id"]).stat().st_mode & 0o077 == 0


def test_settings_only_change_supported_parallel_fields(runtime):
    qdm._native_settings(runtime, 7)
    text = (runtime / "user" / "settings" / "settings.xml").read_text()
    assert "<!-- retained -->" in text
    assert "<other>unchanged</other>" in text
    assert "<parallelDownload>7</parallelDownload>" in text
    assert "<cdnParallelDownload>7</cdnParallelDownload>" in text


def test_history_requires_native_utc_m1_identity(runtime):
    assert qdm._history(runtime) == 2
    with sqlite3.connect(runtime / "user" / "data" / "data.db") as connection:
        connection.execute("UPDATE DATA SET TIMEZONE='America/New_York'")
    with pytest.raises(qdm.QdmError) as error:
        qdm._history(runtime)
    assert error.value.code == "history_unavailable"


def test_precommit_native_rowcount_gate_preserves_published_dataset(tmp_path, runtime):
    service = manager(tmp_path, runtime)
    path, _ = stored_job(service)
    source = tmp_path / "source.csv"
    source.write_text("Date,Time,Open,High,Low,Close,Volume\n2025.01.02,00:00,2,3,1,2,0\n")
    original = publish_qdm_csv(source, service.data_dir)
    worker = qdm.Worker(path)
    worker.expected_rows = 2
    with pytest.raises(qdm.QdmError) as error:
        publish_qdm_csv(source, service.data_dir, progress=worker.publication_progress, cancelled=worker.cancelled)
    assert error.value.code == "invalid_history"
    assert get_qdm_dataset(service.data_dir) == original


def test_interrupted_recovery_does_not_deny_a_committed_publication(tmp_path, runtime):
    service = manager(tmp_path, runtime)
    path, job = stored_job(service)
    record = qdm._load(path)
    record["job"]["phase"] = "publishing"
    qdm._atomic_json(path, record)
    source = tmp_path / "source.csv"
    source.write_text("Date,Time,Open,High,Low,Close,Volume\n2025.01.02,00:00,2,3,1,2,0\n")
    committed = publish_qdm_csv(source, service.data_dir)
    # Simulate losing the worker after the manifest commit but before job save.
    recovered = service.get(job["id"])
    assert recovered["status"] == "interrupted"
    assert "unchanged" not in recovered["message"].lower()
    assert "may have completed" in recovered["message"]
    assert recovered["error"]["message"] == recovered["message"]
    assert service.status()["dataset"] == committed


@pytest.mark.parametrize("outcome", ["completed", "failed", "cancelled"])
def test_job_export_scratch_is_removed_only_after_publication_or_terminal_failure(tmp_path, runtime, monkeypatch, outcome):
    service = manager(tmp_path, runtime)
    path, job = stored_job(service)
    raw = b"Date,Time,Open,High,Low,Close,Volume\r\n2025.01.02,00:00,2,3,1,2,0\r\n2025.01.02,00:01,2,3,1,2,0\r\n"
    previous_source = tmp_path / "previous.csv"
    previous_source.write_bytes(raw.replace(b"2025.01.02", b"2025.01.01"))
    previous = publish_qdm_csv(previous_source, service.data_dir)
    previous_raw = (service.data_dir / previous["file_id"]).with_name("source.csv")
    previous_bytes = previous_raw.read_bytes()
    other_export = service.state_dir / ("b" * 32 + "-export")
    other_export.mkdir()
    (other_export / "keep.csv").write_bytes(raw)
    worker = qdm.Worker(path)
    def export_fixture(_arguments, *, output_dir=None, **_kwargs):
        (output_dir / "XAUUSD-M1-No Session.csv").write_bytes(raw)
        if outcome == "failed":
            raise qdm.QdmError("native_failed")
        if outcome == "cancelled":
            raise qdm.Cancelled
        return qdm.NativeObservations()
    monkeypatch.setattr(worker, "native", export_fixture)
    worker.run()
    assert qdm._load(path)["job"]["status"] == outcome
    assert not (service.state_dir / (job["id"] + "-export")).exists()
    assert (other_export / "keep.csv").read_bytes() == raw
    assert previous_raw.read_bytes() == previous_bytes
    current = get_qdm_dataset(service.data_dir)
    if outcome == "completed":
        assert current != previous
        assert (service.data_dir / current["file_id"]).with_name("source.csv").read_bytes() == raw
    else:
        assert current == previous


@pytest.mark.parametrize("parallelism", [True, False, 0, 11, 1.5, "10", None])
def test_parallelism_rejects_coercion(tmp_path, runtime, parallelism):
    with pytest.raises(qdm.QdmError) as error:
        manager(tmp_path, runtime).submit({"action": "download", "symbol": "XAUUSD", "parallelism": parallelism})
    assert error.value.code == "invalid_request"


def isolated_tick_runtime(tmp_path, runtime):
    tick = tmp_path / "tick-runtime"
    shutil.copytree(runtime, tick, symlinks=True)
    with sqlite3.connect(tick / "user" / "data" / "data.db") as connection:
        connection.execute("UPDATE DATA SET TIMEFRAME='TICK'")
    return tick


def test_tick_requires_distinct_storage_and_never_converts_primary(tmp_path, runtime):
    original = (runtime / "user" / "data" / "data.db").read_bytes()
    service = qdm.JobManager(tmp_path / "data", runtime=runtime, tick_runtime=runtime, state_dir=tmp_path / "state")
    assert not service.tick_available
    with pytest.raises(qdm.QdmError) as error:
        service.submit({"action": "download", "symbol": "XAUUSD", "timeframe": "tick"})
    assert error.value.code == "tick_runtime_required"
    tick = isolated_tick_runtime(tmp_path, runtime)
    database = tick / "user" / "data" / "data.db"
    database.unlink()
    database.symlink_to(runtime / "user" / "data" / "data.db")
    service.tick_runtime = tick
    assert not service.tick_available
    assert (runtime / "user" / "data" / "data.db").read_bytes() == original


def test_tick_native_identity_is_not_m1_or_assumed_timezone(tmp_path, runtime):
    tick = isolated_tick_runtime(tmp_path, runtime)
    assert qdm._history(tick, "tick") == 2
    with pytest.raises(qdm.QdmError):
        qdm._history(tick)
    with sqlite3.connect(tick / "user" / "data" / "data.db") as connection:
        connection.execute("UPDATE DATA SET TIMEZONE=NULL, ROWS=0")
    assert qdm._history(tick, "tick") == 0
    with sqlite3.connect(tick / "user" / "data" / "data.db") as connection:
        connection.execute("UPDATE DATA SET ROWS=1")
    with pytest.raises(qdm.QdmError):
        qdm._history(tick, "tick")
    with sqlite3.connect(tick / "user" / "data" / "data.db") as connection:
        connection.execute("UPDATE DATA SET TIMEZONE='UTC', SOURCE=0")
    with pytest.raises(qdm.QdmError):
        qdm._history(tick, "tick")


def test_tick_job_owns_both_runtime_locks_and_safe_projection(tmp_path, runtime, monkeypatch):
    tick = isolated_tick_runtime(tmp_path, runtime)
    service = qdm.JobManager(tmp_path / "data", runtime=runtime, tick_runtime=tick, state_dir=tmp_path / "state")
    retained = []
    def retain_locks(args, **kwargs):
        assert len(kwargs["pass_fds"]) == 2
        retained.extend(os.dup(fd) for fd in kwargs["pass_fds"])
    monkeypatch.setattr(qdm.subprocess, "Popen", retain_locks)
    try:
        job = service.submit({"action": "publish", "symbol": "XAUUSD", "timeframe": "tick"})
        assert job["timeframe"] == "tick"
        assert job["runtime"] == "isolated_tick"
        assert str(tmp_path) not in json.dumps(job)
        assert qdm._load(service._path(job["id"]))["runtime"] == str(tick)
        assert qdm._lock(runtime) is None
        assert qdm._lock(tick) is None
        with pytest.raises(qdm.QdmError, match="already in use"):
            service.submit({"action": "publish", "symbol": "XAUUSD", "timeframe": "M1"})
        assert service.get(job["id"])["status"] == "queued"
    finally:
        for fd in retained:
            os.close(fd)
    assert service.get(job["id"])["status"] == "interrupted"


@pytest.mark.parametrize("outcome", ["completed", "failed", "cancelled"])
def test_tick_worker_publication_preserves_m1_and_removes_owned_scratch(tmp_path, runtime, monkeypatch, outcome):
    from kronos_ops.qdm_dataset import get_qdm_tick_dataset
    tick = isolated_tick_runtime(tmp_path, runtime)
    service = manager(tmp_path, runtime)
    path, job = stored_job(service)
    record = qdm._load(path)
    record["runtime"] = str(tick)
    record["job"]["timeframe"] = "tick"
    qdm._atomic_json(path, record)
    source = tmp_path / "bars.csv"
    source.write_text("Date,Time,Open,High,Low,Close,Volume\n2025.01.02,00:00,2,3,1,2,0\n")
    m1 = publish_qdm_csv(source, service.data_dir)
    before = (runtime / "user" / "data" / "data.db").read_bytes()
    raw = b"timestamps,bid,ask\n2025-01-02T00:00:00.123+00:00,2640,2641\n2025-01-02T00:00:00.123+00:00,2640.1,2641.1\n"
    worker = qdm.Worker(path)
    def export_fixture(arguments, *, output_dir=None, **_kwargs):
        assert "timeframe=TICK" in arguments
        assert "cHeader=timestamps,bid,ask" in arguments
        assert "cFormat=[DateTime:yyyy-MM-dd'T'HH:mm:ss.SSS'+00:00'],[Bid],[Ask]" in arguments
        (output_dir / "XAUUSD-TICK-No Session.csv").write_bytes(raw)
        if outcome == "failed":
            raise qdm.QdmError("native_failed")
        if outcome == "cancelled":
            raise qdm.Cancelled
        return qdm.NativeObservations()
    monkeypatch.setattr(worker, "native", export_fixture)
    worker.run()
    result = qdm._load(path)["job"]
    assert result["status"] == outcome
    assert get_qdm_dataset(service.data_dir) == m1
    assert (runtime / "user" / "data" / "data.db").read_bytes() == before
    assert not (service.state_dir / (job["id"] + "-export")).exists()
    if outcome == "completed":
        assert result["dataset"] == get_qdm_tick_dataset(service.data_dir)
        assert result["dataset"]["rows"] == 2
    else:
        assert get_qdm_tick_dataset(service.data_dir) is None


def test_tick_storage_guard_stops_before_launch_and_preserves_native_cache(tmp_path, runtime, monkeypatch):
    from collections import namedtuple
    from kronos_ops import qdm_dataset
    service = manager(tmp_path, runtime)
    path, _ = stored_job(service)
    record = qdm._load(path)
    record["job"]["timeframe"] = "tick"
    qdm._atomic_json(path, record)
    cache = runtime / "user" / "data" / "History" / "XAUUSD" / "keep.bin"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"native-cache")
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(qdm_dataset.shutil, "disk_usage", lambda _path: usage(1000, 999, 1))
    def forbidden_launch(*_args, **_kwargs):
        pytest.fail("Native process launched below storage reserve")
    monkeypatch.setattr(qdm.subprocess, "Popen", forbidden_launch)
    with pytest.raises(qdm.QdmError) as error:
        qdm.Worker(path).native(["-data", "action=update"])
    assert error.value.code == "storage_full"
    assert cache.read_bytes() == b"native-cache"


@pytest.mark.parametrize("alias", ["history", "subtree", "hardlink", "temporary"])
def test_tick_rejects_shared_native_history_and_temporary_storage(tmp_path, runtime, alias):
    tick = isolated_tick_runtime(tmp_path, runtime)
    primary_history = runtime / "user/data/History"
    (primary_history / "XAUUSD").mkdir(parents=True)
    original = primary_history / "XAUUSD/keep.bin"
    original.write_bytes(b"primary-native-cache")
    tick_history = tick / "user/data/History"
    service = qdm.JobManager(tmp_path / "data", runtime=runtime, tick_runtime=tick, state_dir=tmp_path / "state")
    assert service.tick_available
    if alias == "history":
        tick_history.symlink_to(primary_history, target_is_directory=True)
    elif alias == "subtree":
        tick_history.mkdir()
        (tick_history / "XAUUSD").symlink_to(primary_history / "XAUUSD", target_is_directory=True)
    elif alias == "hardlink":
        (tick_history / "XAUUSD").mkdir(parents=True)
        os.link(original, tick_history / "XAUUSD/keep.bin")
    else:
        (runtime / "internal/tmp").mkdir()
        (tick / "internal/tmp").symlink_to(runtime / "internal/tmp", target_is_directory=True)
    assert not service.tick_available
    with pytest.raises(qdm.QdmError) as error:
        service.submit({"action": "download", "symbol": "XAUUSD", "timeframe": "tick"})
    assert error.value.code == "tick_runtime_required"
    assert original.read_bytes() == b"primary-native-cache"
