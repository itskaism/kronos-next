"""Synthetic boundary failures; no provider traffic or optional npm install."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest

from kronos_ops import dukascopy as client
from kronos_ops.config_hash import hash_mapping


@pytest.fixture
def acquisition(tmp_path):
    request = {"operation": "historical", "rights_reference": "synthetic boundary test only",
               "config": {"instrument": "xauusd", "timeframe": "m1", "priceType": "bid",
                          "dates": {"from": "2024-01-01T00:00:00Z", "to": "2024-01-01T00:01:00Z"}}}
    path = tmp_path / "input.json"
    path.write_text(json.dumps(request))
    return request, path, tmp_path / "capture"


def _response(request):
    config = {"batchSize": 1, "pauseBetweenBatchesMs": 1000, "requestIntervalMs": 1000,
              "rateLimitRetryCount": 0, "useCache": False, "cacheFolderPath": "",
              "retryCount": 0, "retryOnEmpty": False, "pauseBetweenRetriesMs": 1000,
              "wafMode": "off", "chromePath": "", "wafTimeoutMs": 60000, "timeoutMs": 120000,
              "format": "json", "utcOffset": 0, "volumes": True, "volumeUnits": "units",
              "ignoreFlats": False, "wafTokenCache": False, "wafTokenCachePath": "",
              "failAfterRetryCount": True, **deepcopy(request["config"])}
    return {"operation": request["operation"], "instrument": config["instrument"],
            "timeframe": config["timeframe"], "price_type": config["priceType"],
            "rights_reference": request["rights_reference"],
            "rights_status": "caller_declared_not_independently_verified", "synthetic": False,
            "request": config, "rows": [{"timestamp": 1704067200000, "open": 100,
                                         "high": 102, "low": 99, "close": 101, "volume": 1}]}


def _manifest(destination):
    return json.loads((destination / "capture_manifest.json").read_text())


def test_paired_acquisition_binds_both_sides_and_request(acquisition, monkeypatch):
    _, path, destination = acquisition
    monkeypatch.setattr(client, "invoke_bridge", lambda request, **_: _response(request))
    result = client.fetch_capture(path, destination, paired=True)
    assert result["status"] == "complete"
    assert [item["price_type"] for item in result["captures"]] == ["bid", "ask"]
    for item in result["captures"]:
        assert sha256((destination / item["path"]).read_bytes()).hexdigest() == item["sha256"]
    assert sha256((destination / "request.json").read_bytes()).hexdigest() == result["request_sha256"]
    unsigned = dict(result)
    assert unsigned.pop("manifest_hash") == hash_mapping(unsigned)
    assert client.main(["fetch", "--request", str(path), "--output-dir", str(destination)]) == 2
    assert _manifest(destination) == result


@pytest.mark.parametrize("mutation", [
    lambda capture: capture.pop("request"),
    lambda capture: capture["request"]["dates"].update(to="2024-01-01T00:02:00Z"),
    lambda capture: capture["request"].update(volumeUnits="millions"),
    lambda capture: capture["request"].update(volumes=1),
    lambda capture: capture["request"].update(useCache=True),
    lambda capture: capture["request"].update(retryCount=1),
    lambda capture: capture["request"].update(unexpected=True),
    lambda capture: capture.update(instrument="eurusd"),
    lambda capture: capture.update(synthetic=True),
])
def test_mismatched_capture_never_becomes_complete(acquisition, monkeypatch, mutation):
    request, path, destination = acquisition
    capture = _response(request)
    mutation(capture)
    monkeypatch.setattr(client, "invoke_bridge", lambda *_, **__: capture)
    with pytest.raises(ValueError):
        client.fetch_capture(path, destination)
    result = _manifest(destination)
    assert result["status"] == "incomplete" and result["captures"] == []
    assert not (destination / "bid.json").exists()


@pytest.mark.parametrize("empty", [False, True])
def test_second_side_failure_or_empty_cannot_claim_complete(acquisition, monkeypatch, empty):
    _, path, destination = acquisition

    def acquire(request, **_):
        result = _response(request)
        if request["config"]["priceType"] == "ask":
            if not empty:
                raise RuntimeError("controlled second-side outage")
            result["rows"] = []
        return result

    monkeypatch.setattr(client, "invoke_bridge", acquire)
    if empty:
        client.fetch_capture(path, destination, paired=True)
    else:
        with pytest.raises(RuntimeError, match="second-side outage"):
            client.fetch_capture(path, destination, paired=True)
    result = _manifest(destination)
    assert result["status"] == ("empty" if empty else "incomplete")
    assert json.loads((destination / "bid.json").read_text())["rows"][0]["close"] == 101
    assert (destination / "ask.json").exists() is empty


@pytest.mark.parametrize("filename", ["request.json", "bid.json"])
def test_mutation_during_paired_fetch_invalidates_manifest(acquisition, monkeypatch, filename):
    _, path, destination = acquisition

    def acquire(request, **_):
        if request["config"]["priceType"] == "ask":
            (destination / filename).write_text('{"replaced":true}')
        return _response(request)

    monkeypatch.setattr(client, "invoke_bridge", acquire)
    with pytest.raises(OSError, match="bytes changed"):
        client.fetch_capture(path, destination, paired=True)
    assert _manifest(destination)["status"] == "incomplete"


def test_directory_substitution_preserves_unrelated_replacement(acquisition, monkeypatch):
    _, path, destination = acquisition
    moved = destination.with_name("moved-original")

    def acquire(request, **_):
        destination.rename(moved)
        destination.mkdir()
        (destination / "unrelated.txt").write_text("user-owned")
        return _response(request)

    monkeypatch.setattr(client, "invoke_bridge", acquire)
    with pytest.raises(OSError, match="directory changed"):
        client.fetch_capture(path, destination)
    assert (moved / "request.json").exists()
    assert sorted(item.name for item in destination.iterdir()) == ["unrelated.txt"]
    assert (destination / "unrelated.txt").read_text() == "user-owned"


@pytest.mark.skipif(sys.platform != "linux", reason="private Linux descendant ownership")
@pytest.mark.parametrize("finish", ["timeout", "success", "failure"])
def test_process_owner_reaps_detached_term_ignoring_descendants(tmp_path, finish):
    pid_path = tmp_path / "descendant.pid"
    executable = tmp_path / "controlled-node"
    response = {"schema_version": 1, "provider": "dukascopy", "package_version": client.PACKAGE_VERSION,
                "source_revision": client.SOURCE_REVISION}
    child_code = ("import os,signal,time;from pathlib import Path;"
                  "signal.signal(signal.SIGTERM,signal.SIG_IGN);"
                  f"Path({str(pid_path)!r}).write_text(str(os.getpid()));time.sleep(60)")
    executable.write_text(
        f"#!{sys.executable}\nimport json,subprocess,sys,time\nfrom pathlib import Path\n"
        f"child=subprocess.Popen([sys.executable,'-c',{child_code!r}],start_new_session=True,"
        "stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)\n"
        f"while not Path({str(pid_path)!r}).exists(): time.sleep(.01)\n"
        + ("time.sleep(60)\n" if finish == "timeout" else
           f"print({json.dumps(response)!r},flush=True)\nsys.exit({0 if finish == 'success' else 7})\n")
    )
    executable.chmod(0o700)
    # An unrelated sibling must survive acquisition cleanup.
    sibling = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(60)"])
    try:
        if finish == "success":
            assert client.invoke_bridge({"operation": "catalog"}, node=str(executable), timeout=1)["provider"] == "dukascopy"
        else:
            with pytest.raises(RuntimeError, match="exceeded" if finish == "timeout" else "exited 7"):
                client.invoke_bridge({"operation": "catalog"}, node=str(executable), timeout=1)
        pid = int(pid_path.read_text())
        assert not Path(f"/proc/{pid}").exists(), "owned descendant must be reaped, not left as a zombie"
        assert sibling.poll() is None
    finally:
        sibling.kill()
        sibling.wait()
        if pid_path.exists():
            pid = int(pid_path.read_text())
            if Path(f"/proc/{pid}").exists():
                os.kill(pid, signal.SIGKILL)
