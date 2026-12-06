"""Private, single-flight QDM worker; HTTP projections never contain native output.

The detached worker owns the runtime flock and every child it can cancel. Web
processes only write cancellation requests, never signal persisted process IDs.
"""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import re
import selectors
import signal
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

PARALLEL_MIN = 1
PARALLEL_MAX = 10  # Both native configuration controls advertise this ceiling.
PARALLEL_DEFAULT = 4
TERMINAL = frozenset({"completed", "failed", "cancelled", "interrupted"})
JOB_ID = re.compile(r"^[0-9a-f]{32}$")
MESSAGES = {
    "not_configured": "Configure the private QDM runtime and state directory on the server.",
    "runtime_unavailable": "The configured QDM runtime is unavailable on this server.",
    "busy": "QDM is already in use. Wait for the active job or close the external QDM application.",
    "activation_required": "Open QDM normally on the server and complete activation or renewal, then retry.",
    "native_failed": "QDM did not complete the requested operation. Inspect the private runtime on the server.",
    "export_missing": "QDM did not produce a nonempty historical export.",
    "invalid_history": "The exported history failed validation or does not match the native historical row count.",
    "history_unavailable": "Compatible XAUUSD history in the selected timeframe and UTC is not available in this QDM runtime.",
    "invalid_settings": "The private QDM settings are invalid. Check the server configuration.",
    "interrupted": "The QDM worker stopped before completion was recorded. Publication may have completed; check the current dataset before retrying.",
    "worker_failed": "The QDM job could not finish. Check the private server configuration.",
    "not_found": "QDM job not found.",
    "tick_runtime_required": "Configure a separate native tick runtime; the primary M1 runtime cannot be converted.",
    "storage_full": "Tick acquisition or publication stopped at the free-space safety reserve. Native cache and previously published datasets are preserved. Free storage before retrying.",
    "invalid_request": "Use download or publish, symbol XAUUSD, timeframe M1 or tick, and an integer parallelism within the advertised limits.",
}


class QdmError(Exception):
    def __init__(self, code: str):
        self.code = code
        super().__init__(MESSAGES[code])


class Cancelled(Exception):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, value):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, allow_nan=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _load(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _private_directory(path):
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.is_symlink() or path.stat().st_uid != os.getuid():
        raise QdmError("invalid_settings")
    path.chmod(0o700)


def _lock(runtime):
    import fcntl  # Ordinary forecasting remains importable on non-POSIX hosts.
    fd = os.open(runtime / ".kronos-qdm.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    except BaseException:
        os.close(fd)
        raise
    return fd


def _port(runtime):
    try:
        root = ET.parse(runtime / "internal" / "AppSettings.txt").getroot()
        elements = root.findall("AppWebServerPortQDM")
        if len(elements) != 1:
            raise ValueError
        port = int(elements[0].text)
        if not 1 <= port <= 65535:
            raise ValueError
        return port
    except (OSError, ValueError, TypeError, ET.ParseError) as exc:
        raise QdmError("invalid_settings") from exc


def external_busy(runtime):
    """Conservative Linux process/port detection; no process is ever signalled."""
    try:
        with socket.create_connection(("127.0.0.1", _port(runtime)), timeout=0.1):
            return True
    except (ConnectionRefusedError, TimeoutError, OSError):
        pass
    proc = Path("/proc")
    if not proc.is_dir():
        raise QdmError("runtime_unavailable")
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        candidate = False
        try:
            name = (entry / "comm").read_text().strip().lower()
            candidate = name in {"java", "qdmcli", "sqcli"} or name.startswith("qdatamanager")
            with (entry / "cmdline").open("rb") as stream:
                command = stream.read(16384).lower()
            native = b"qdmcli" in command or b"qdatamanager" in command or b"sqcli" in command
            candidate = candidate or native
            if not candidate:
                continue
            cwd = (entry / "cwd").resolve(strict=True)
            executable = (entry / "exe").resolve(strict=True)
            if (cwd == runtime and (native or executable.name == "java")) or (
                executable.is_relative_to(runtime) and executable.name in {"java", "qdmcli", "QDataManager_nocheck"}
            ):
                return True
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            # Protected browsers and other unrelated processes do not own QDM.
            if candidate:
                try:
                    if entry.stat().st_uid == os.getuid():
                        return True
                except FileNotFoundError:
                    continue
    return False


def _native_settings(runtime, parallelism):
    """Update only the two supported XML fields, never serialize secret values."""
    path = runtime / "user" / "settings" / "settings.xml"
    try:
        text = path.read_text(encoding="utf-8")
        root = ET.fromstring(text)
        for name in ("parallelDownload", "cdnParallelDownload"):
            if len(root.findall(name)) != 1:
                raise ValueError
            pattern = rf"(<{name}>)[^<]*(</{name}>)"
            text, count = re.subn(pattern, lambda match: match[1] + str(parallelism) + match[2], text)
            if count != 1:
                raise ValueError
        temporary = path.with_name(".kronos-settings-" + uuid.uuid4().hex)
        fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    except (OSError, ET.ParseError, ValueError) as exc:
        raise QdmError("invalid_settings") from exc


def _history(runtime, timeframe="M1"):
    database = runtime / "user" / "data" / "data.db"
    if not database.is_file():
        return None
    try:
        with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=1) as connection:
            columns = "TIMEFRAME,TIMEZONE,DATATYPE,ROWS"
            if timeframe == "tick":
                columns += ",SOURCE,INSTRUMENT,USYMBOL"
            rows = connection.execute(
                f"SELECT {columns} FROM DATA WHERE SYMBOL=?", ("XAUUSD",)
            ).fetchall()
    except sqlite3.Error as exc:
        raise QdmError("history_unavailable") from exc
    if not rows:
        return None
    native_frame = "TICK" if timeframe == "tick" else "M1"
    if len(rows) != 1 or rows[0][0] != native_frame or rows[0][2] != 1:
        raise QdmError("history_unavailable")
    # SOURCE=2 was observed from native datasource=dukascopy registration.
    # Refuse imported/other-provider ticks rather than mislabel their provenance.
    if timeframe == "tick" and rows[0][4:] != (2, "XAUUSD", "XAUUSD"):
        raise QdmError("history_unavailable")
    # A newly registered empty native symbol has no timezone until acquisition.
    if rows[0][1] not in ("Etc/UCT", "UTC", "Etc/UTC") and not (rows[0][1] is None and not rows[0][3]):
        raise QdmError("history_unavailable")
    return int(rows[0][3] or 0)


class NativeObservations:
    """Bounded streaming projection: retain flags/numbers, never native text."""
    def __init__(self):
        self.buffer = b""
        self.completed = False
        self.activation_required = False
        self.progress = None

    def feed(self, chunk):
        parts = (self.buffer + chunk).split(b"\n")
        self.buffer = parts.pop()[-16384:]
        for line in parts:
            self._line(line[-16384:])
        # Native progress can be carriage-return terminated rather than line based.
        self._line(self.buffer)

    def _line(self, raw):
        text = raw.decode("utf-8", errors="replace")
        lower = text.lower()
        if re.search(r"(?:licen[cs]e|activation).{0,100}(?:expired|invalid|failed|required|not valid|not found|not activated)", lower) or re.search(
            r"(?:please activate|activation required|license has expired|license is not valid|failed to check license|invalid license file)", lower
        ):
            self.activation_required = True
        if re.search(r"XAUUSD,\s*Completed[^\r\n]*100%", text):
            self.completed = True
        if "XAUUSD" in text:
            values = re.findall(r"(?<![\d.])(\d{1,3}(?:\.\d+)?)\s*%", text)
            if values and 0 <= float(values[-1]) <= 100:
                self.progress = float(values[-1])

    def check_exit(self, code, *, require_completion=False):
        # Cached verification warnings may precede successful normal renewal.
        # Export success still requires a fresh file and full-stream validation.
        if code != 0 or (require_completion and not self.completed):
            raise QdmError("activation_required" if self.activation_required else "native_failed")


def _owned_exit(child):
    """Observe without reaping: the retained leader reserves its process-group ID."""
    return os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)


def _terminate_owned(child):
    """Tear down a new-session child group before reaping its leader.

    Callers must not poll/wait the child first, or concurrently reap it. A reaped
    leader no longer proves group ownership, so it must never authorize a signal.
    """
    if child.returncode is not None:
        return child.returncode
    try:
        exited = _owned_exit(child)
    except ChildProcessError:
        return None
    if os.getpgid(child.pid) != child.pid:
        raise ValueError("Owned child must lead its own process group")
    with contextlib.suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGTERM)
    deadline = time.monotonic() + 5
    while exited is None and time.monotonic() < deadline:
        time.sleep(0.05)
        exited = _owned_exit(child)
    # The leader may already be a zombie while descendants still run (or ignore
    # SIGTERM). Kill the entire reserved group even when the leader exited first.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGKILL)
    return child.wait()


def _materialized_size(root):
    total = 0
    if root.is_dir():
        for directory, _, files in os.walk(root):
            for name in files:
                try:
                    total += (Path(directory) / name).stat().st_size
                except FileNotFoundError:
                    pass
    return total


class JobManager:
    def __init__(self, data_dir, *, runtime=None, state_dir=None, parallelism=None, tick_runtime=None):
        self.data_dir = Path(data_dir).expanduser().resolve()
        runtime = runtime if runtime is not None else os.environ.get("KRONOS_QDM_RUNTIME")
        state_dir = state_dir if state_dir is not None else os.environ.get("KRONOS_QDM_STATE_DIR")
        self.runtime = Path(runtime).expanduser().resolve() if runtime else None
        tick_runtime = tick_runtime if tick_runtime is not None else os.environ.get("KRONOS_QDM_TICK_RUNTIME")
        self.tick_runtime = Path(tick_runtime).expanduser().resolve() if tick_runtime else None
        self.state_dir = Path(state_dir).expanduser().resolve() if state_dir else None
        value = parallelism if parallelism is not None else os.environ.get("KRONOS_QDM_PARALLELISM", str(PARALLEL_DEFAULT))
        try:
            parsed = int(value) if str(value).isdigit() else 0
            self.settings_valid = PARALLEL_MIN <= parsed <= PARALLEL_MAX
        except (ValueError, TypeError):
            parsed, self.settings_valid = 0, False
        self.default_parallelism = parsed if self.settings_valid else PARALLEL_DEFAULT

    @property
    def configured(self):
        return self.runtime is not None and self.state_dir is not None

    @property
    def available(self):
        return bool(self.configured and sys.platform.startswith("linux") and self.settings_valid and
                    (self.runtime / "qdmcli").is_file() and os.access(self.runtime / "qdmcli", os.X_OK))

    @property
    def tick_available(self):
        if not self.available or self.tick_runtime is None or self.tick_runtime == self.runtime:
            return False
        for relative in ("user/data", "user/data/data.db", "user/settings", "user/settings/settings.xml",
                         "user/data/History", "internal/tmp"):
            left, right = self.runtime / relative, self.tick_runtime / relative
            if right.is_symlink() or not right.resolve().is_relative_to(self.tick_runtime):
                return False
            if right.exists() and left.exists() and left.samefile(right):
                return False
        # A separate database is not sufficient if the actual native cache is
        # shared. Refuse escaped subtree links and hardlinked cache artifacts.
        for relative in ("user/data/History", "internal/tmp"):
            root = self.tick_runtime / relative
            if not root.exists():
                continue
            for parent, directories, files in os.walk(root, followlinks=False):
                for name in (*directories, *files):
                    path = Path(parent) / name
                    if path.is_symlink() or (path.is_file() and path.stat().st_nlink > 1):
                        return False
        return (self.tick_runtime / "qdmcli").is_file() and os.access(self.tick_runtime / "qdmcli", os.X_OK)

    def _path(self, job_id):
        if not JOB_ID.fullmatch(job_id) or not self.state_dir:
            raise QdmError("not_found")
        return self.state_dir / (job_id + ".json")

    def _job(self, job_id):
        try:
            return _load(self._path(job_id))["job"]
        except (FileNotFoundError, KeyError, ValueError):
            raise QdmError("not_found") from None

    def get(self, job_id):
        job = self._job(job_id)
        if job["status"] not in TERMINAL and self.available:
            fd = _lock(self.runtime)
            if fd is not None:
                try:
                    # Reread under ownership: a worker may have just finished.
                    record = _load(self._path(job_id))
                    job = record["job"]
                    if job["status"] not in TERMINAL:
                        job.update(status="interrupted", finished_at=_now(), updated_at=_now(),
                                   message=MESSAGES["interrupted"], error={"code": "interrupted", "message": MESSAGES["interrupted"]})
                        _atomic_json(self._path(job_id), record)
                finally:
                    os.close(fd)
        if job["status"] not in TERMINAL and self._path(job_id).with_suffix(".cancel").exists():
            return dict(job, status="cancelling", message="Cancellation requested; waiting for the owned operation to stop.")
        return job

    def status(self):
        from kronos_ops.qdm_dataset import DISK_RESERVE_BYTES, get_qdm_dataset, get_qdm_tick_dataset
        last = None
        if self.state_dir:
            try:
                last = self.get(_load(self.state_dir / "latest.json")["id"])
            except (OSError, ValueError, KeyError, QdmError):
                pass
        busy = False
        runtime_available = self.available
        if runtime_available:
            try:
                fd = _lock(self.runtime)
                if fd is None:
                    busy = not (last and last["status"] not in TERMINAL)
                else:
                    try:
                        busy = external_busy(self.runtime)
                    finally:
                        os.close(fd)
            except (OSError, QdmError):
                runtime_available = False
        dataset_error = None
        try:
            dataset = get_qdm_dataset(self.data_dir)
        except (OSError, ValueError):
            dataset = None
            dataset_error = {
                "code": "dataset_unavailable",
                "message": "Published data is unavailable or changed. Check data storage, then publish cached history again.",
            }
        tick_dataset_error = None
        try:
            tick_dataset = get_qdm_tick_dataset(self.data_dir)
        except (OSError, ValueError):
            tick_dataset = None
            tick_dataset_error = {"code": "dataset_unavailable", "message": "Published tick data is unavailable or changed. Republish cached ticks."}
        return {
            "configured": self.configured, "runtime_available": runtime_available, "external_busy": busy,
            "parallelism": {"default": self.default_parallelism, "minimum": PARALLEL_MIN, "maximum": PARALLEL_MAX},
            "active_job": last if last and last["status"] not in TERMINAL else None,
            "last_job": last, "dataset": dataset, "dataset_error": dataset_error,
            "tick_dataset": tick_dataset, "tick_dataset_error": tick_dataset_error,
            "capabilities": {
                "symbol": "XAUUSD", "timeframe": "M1", "timeframes": ["M1", "tick"],
                "range": "provider_available_history", "cancel": True,
                "tick_storage_reserve_bytes": DISK_RESERVE_BYTES,
                "modes": [
                    {"timeframe": "M1", "configured": self.configured, "runtime_available": runtime_available,
                     "runtime": "primary", "range": "provider_available_history", "reason": None},
                    {"timeframe": "tick", "configured": bool(self.configured and self.tick_runtime),
                     "runtime_available": self.tick_available, "runtime": "isolated_tick",
                     "range": "provider_available_history",
                     "reason": None if self.tick_available else MESSAGES["tick_runtime_required"]},
                ],
            },
        }

    def submit(self, payload):
        if not isinstance(payload, dict) or set(payload) - {"action", "symbol", "parallelism", "timeframe"}:
            raise QdmError("invalid_request")
        parallelism = payload.get("parallelism", self.default_parallelism)
        timeframe = payload.get("timeframe", "M1")
        if payload.get("action") not in ("download", "publish") or payload.get("symbol") != "XAUUSD" or timeframe not in ("M1", "tick") or type(parallelism) is not int or not PARALLEL_MIN <= parallelism <= PARALLEL_MAX:
            raise QdmError("invalid_request")
        if not self.configured:
            raise QdmError("not_configured")
        if not self.settings_valid:
            raise QdmError("invalid_settings")
        if not self.available:
            raise QdmError("runtime_unavailable")
        if timeframe == "tick" and not self.tick_available:
            raise QdmError("tick_runtime_required")
        runtime = self.tick_runtime if timeframe == "tick" else self.runtime
        _private_directory(self.state_dir)
        fd = _lock(self.runtime)
        if fd is None:
            raise QdmError("busy")
        tick_fd = None
        try:
            if runtime != self.runtime:
                tick_fd = _lock(runtime)
                if tick_fd is None:
                    raise QdmError("busy")
            if external_busy(runtime) or (runtime != self.runtime and external_busy(self.runtime)):
                raise QdmError("busy")
            identifier = uuid.uuid4().hex
            now = _now()
            job = {
                "id": identifier, "status": "queued", "phase": "preparing", "action": payload["action"],
                "symbol": "XAUUSD", "timeframe": timeframe, "parallelism": parallelism,
                "runtime": "isolated_tick" if timeframe == "tick" else "primary",
                "range": "provider_available_history",
                "started_at": now, "updated_at": now, "finished_at": None, "progress_percent": None,
                "materialized_bytes": 0, "elapsed_seconds": 0.0, "materialized_bytes_per_second": None,
                "message": "Waiting for the private QDM worker.", "error": None, "dataset": None,
            }
            record = {"job": job, "runtime": str(runtime), "data_dir": str(self.data_dir)}
            path = self._path(identifier)
            _atomic_json(path, record)
            _atomic_json(self.state_dir / "latest.json", {"id": identifier})
            environment = os.environ.copy()
            package_root = str(Path(__file__).resolve().parents[1])
            environment["PYTHONPATH"] = package_root + os.pathsep + environment.get("PYTHONPATH", "")
            lock_fds = (fd,) if tick_fd is None else (fd, tick_fd)
            try:
                subprocess.Popen(
                    [sys.executable, "-m", "kronos_ops.qdm", "--worker", str(path), *(str(lock) for lock in lock_fds)],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    start_new_session=True, pass_fds=lock_fds, env=environment, cwd=package_root,
                )
            except OSError as exc:
                job.update(status="failed", finished_at=_now(), error={"code": "worker_failed", "message": MESSAGES["worker_failed"]}, message=MESSAGES["worker_failed"])
                _atomic_json(path, record)
                raise QdmError("worker_failed") from exc
            return job
        finally:
            # Do NOT LOCK_UN: the detached worker inherits the same lock description.
            os.close(fd)
            if tick_fd is not None:
                os.close(tick_fd)

    def cancel(self, job_id):
        job = self.get(job_id)
        if job["status"] not in TERMINAL:
            marker = self.state_dir / (job_id + ".cancel")
            fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            os.close(fd)
            # Only the worker writes job state, preventing lost updates/commit races.
            job = dict(job, status="cancelling", message="Cancellation requested; waiting for the owned operation to stop.")
        return job


class Worker:
    def __init__(self, path, lock_fd=None, runtime_fd=None):
        self.path = Path(path)
        self.record = _load(self.path)
        self.job = self.record["job"]
        self.runtime = Path(self.record["runtime"])
        self.data_dir = Path(self.record["data_dir"])
        self.cancel_path = self.path.with_suffix(".cancel")
        self.started = time.monotonic()
        self.phase_started = self.started
        self.lock_fd = lock_fd
        self.lock_fds = tuple(fd for fd in (lock_fd, runtime_fd) if fd is not None)
        self.last_save = 0.0
        self.stopping = False
        self.expected_rows = None

    def cancelled(self):
        return self.stopping or self.cancel_path.exists()

    def save(self, *, force=False, **fields):
        self.job.update(fields)
        elapsed = time.monotonic() - self.started
        self.job["elapsed_seconds"] = round(elapsed, 3)
        self.job["updated_at"] = _now()
        phase_elapsed = max(time.monotonic() - self.phase_started, 0.001)
        self.job["materialized_bytes_per_second"] = round(self.job["materialized_bytes"] / phase_elapsed, 3) if self.job["materialized_bytes"] else None
        if force or elapsed - self.last_save >= 0.5:
            _atomic_json(self.path, self.record)
            self.last_save = elapsed

    def phase(self, name, message):
        if self.cancelled():
            raise Cancelled
        self.phase_started = time.monotonic()
        self.save(force=True, status="running", phase=name, message=message, progress_percent=None, materialized_bytes=0)

    def check_storage(self):
        if self.job.get("timeframe") != "tick":
            return
        from kronos_ops.qdm_dataset import QdmInsufficientSpace, require_qdm_space
        try:
            free = min(require_qdm_space(path) for path in (self.runtime, self.path.parent, self.data_dir))
        except QdmInsufficientSpace:
            raise QdmError("storage_full") from None
        self.job["available_storage_bytes"] = free

    def native(self, arguments, *, require_completion=False, output_dir=None):
        if self.cancelled():
            raise Cancelled
        if external_busy(self.runtime):
            raise QdmError("busy")
        self.check_storage()
        environment = os.environ.copy()
        environment["HOSTNAME"] = environment["COMPUTERNAME"] = os.uname().nodename
        environment["TZ"] = "UTC"
        environment["_JAVA_OPTIONS"] = (environment.get("_JAVA_OPTIONS", "") + " -Duser.timezone=UTC").strip()
        for name in ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY"):
            environment.pop(name, None)
        observed = NativeObservations()
        source = output_dir or self.runtime / "user" / "data" / "History" / "XAUUSD"
        initial_size = _materialized_size(source)
        selector = None
        child = subprocess.Popen(
            [str(self.runtime / "qdmcli"), *arguments], cwd=self.runtime, env=environment,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=True, bufsize=0, pass_fds=self.lock_fds,
        )
        try:
            selector = selectors.DefaultSelector()
            selector.register(child.stdout, selectors.EVENT_READ)
            last_measure = 0.0
            while _owned_exit(child) is None:
                if self.cancelled():
                    self.save(force=True, status="cancelling", message="Stopping the owned QDM process.")
                    raise Cancelled
                for key, _ in selector.select(timeout=0.2):
                    chunk = os.read(key.fd, 8192)
                    if chunk:
                        observed.feed(chunk)
                    else:
                        selector.unregister(key.fileobj)
                now = time.monotonic()
                if now - last_measure >= 1:
                    self.check_storage()
                    self.save(progress_percent=observed.progress, materialized_bytes=max(0, _materialized_size(source) - initial_size))
                    last_measure = now
            code = _terminate_owned(child)
            # Descendants may inherit stdout. Tear down their group before
            # draining, rather than waiting forever for them to close the pipe.
            os.set_blocking(child.stdout.fileno(), False)
            while True:
                try:
                    chunk = os.read(child.stdout.fileno(), 8192)
                except BlockingIOError:
                    break
                if not chunk:
                    break
                observed.feed(chunk)
        finally:
            if selector is not None:
                selector.close()
            _terminate_owned(child)
            child.stdout.close()
        observed.check_exit(code, require_completion=require_completion)
        return observed

    def publication_progress(self, values):
        if self.cancelled():
            raise Cancelled
        phase = values.get("phase", "validating")
        if phase == "publishing" and values.get("rows") != self.expected_rows:
            raise QdmError("invalid_history")
        fields = {"phase": phase if phase in {"validating", "publishing"} else "validating"}
        size = values.get("materialized_bytes")
        if type(size) is int and size >= 0:
            fields["materialized_bytes"] = size
        self.save(**fields)

    def run(self):
        from kronos_ops.qdm_dataset import QdmInsufficientSpace, QdmPublicationCancelled, publish_qdm_csv
        from kronos_ops.qdm_ticks import publish_qdm_ticks
        timeframe = self.job.get("timeframe", "M1")
        native_frame = "TICK" if timeframe == "tick" else "M1"
        export = None
        try:
            self.phase("preparing", "Checking the private QDM runtime.")
            if external_busy(self.runtime):
                raise QdmError("busy")
            _native_settings(self.runtime, self.job["parallelism"])
            history = _history(self.runtime, timeframe)
            if history is None and self.job["action"] == "download":
                registration = self.native(["-symbol", "action=add", "symbols=XAUUSD", "datasource=dukascopy", "datatype=" + native_frame])
                if _history(self.runtime, timeframe) is None:
                    raise QdmError("activation_required" if registration.activation_required else "history_unavailable")
            if self.job["action"] == "download":
                self.phase("downloading", f"Updating available XAUUSD {timeframe} provider history.")
                self.native(["-data", "action=update", "symbols=XAUUSD"], require_completion=True)
            self.expected_rows = _history(self.runtime, timeframe)
            if not self.expected_rows:
                raise QdmError("history_unavailable")
            export_path = self.path.parent / (self.job["id"] + "-export")
            export_path.mkdir(mode=0o700)
            export = export_path
            self.phase("exporting", f"Exporting native XAUUSD {timeframe} history.")
            columns = ("timestamps,bid,ask" if timeframe == "tick" else "Date,Time,Open,High,Low,Close,Volume")
            format_fields = ("[DateTime:yyyy-MM-dd'T'HH:mm:ss.SSS'+00:00'],[Bid],[Ask]" if timeframe == "tick"
                             else "[Date:yyyy.MM.dd],[Time:HH:mm],[Open],[High],[Low],[Close],[Volume]")
            exported = self.native([
                "-data", "action=export", "symbols=XAUUSD", "timeframe=" + native_frame, "datefrom=2003.05.05",
                "dateto=" + datetime.now(timezone.utc).strftime("%Y.%m.%d"), "outputdir=" + str(export),
                "format=Custom", "cIncludeHeader=true", "cHeader=" + columns, "cFormat=" + format_fields,
            ], output_dir=export)
            source = export / f"XAUUSD-{native_frame}-No Session.csv"
            if not source.is_file() or source.stat().st_size == 0:
                raise QdmError("activation_required" if exported.activation_required else "export_missing")
            self.phase("validating", "Validating the complete export before atomic publication.")
            try:
                if timeframe == "tick":
                    dataset = publish_qdm_ticks(source, self.data_dir, progress=self.publication_progress,
                                                cancelled=self.cancelled, owned_export=True)
                else:
                    dataset = publish_qdm_csv(source, self.data_dir, progress=self.publication_progress, cancelled=self.cancelled)
            except QdmPublicationCancelled:
                raise Cancelled from None
            except QdmInsufficientSpace:
                raise QdmError("storage_full") from None
            except ValueError:
                raise QdmError("invalid_history") from None
            # The publisher's atomic commit is the cancellation linearization point.
            self.save(force=True, status="completed", phase="done", finished_at=_now(), dataset=dataset,
                      progress_percent=None, message=("Validated real ticks are published; derive bars before forecasting."
                                                     if timeframe == "tick" else "Validated historical data is published and ready to select."))
        except Cancelled:
            self.save(force=True, status="cancelled", finished_at=_now(), progress_percent=None,
                      message="Job cancelled. Previously published data is unchanged.")
        except QdmError as exc:
            self.save(force=True, status="failed", finished_at=_now(), progress_percent=None,
                      error={"code": exc.code, "message": str(exc)}, message=str(exc))
        except Exception:
            self.save(force=True, status="failed", finished_at=_now(), progress_percent=None,
                      error={"code": "worker_failed", "message": MESSAGES["worker_failed"]}, message=MESSAGES["worker_failed"])
        finally:
            # The publisher preserves exact source bytes before returning. Only
            # remove this job's newly created scratch, never a dataset generation.
            if export is not None and self.job["status"] in TERMINAL:
                with contextlib.suppress(OSError):
                    shutil.rmtree(export)


def _worker_main(path, lock_fd, runtime_fd=None):
    # Lock descriptors are handed off by the request process, never reopened here.
    lock_fds = tuple(fd for fd in (lock_fd, runtime_fd) if fd is not None)
    for fd in lock_fds:
        os.fstat(fd)
    worker = Worker(path, lock_fd, runtime_fd)
    def stop(_signum, _frame):
        worker.stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        worker.run()
    finally:
        for fd in lock_fds:
            os.close(fd)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5) or sys.argv[1] != "--worker":
        raise SystemExit(2)
    _worker_main(sys.argv[2], *(int(value) for value in sys.argv[3:]))
