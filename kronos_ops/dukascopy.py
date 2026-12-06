"""Optional pinned Dukascopy acquisition, separate from research/training execution.

Catalog reads the installed library's complete offline metadata. Only explicit
fetch commands contact the provider; caller rights references are declarations,
not license verification. Partial paired captures remain inspectable on failure.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import subprocess
import sys

from .config_hash import hash_mapping
from .local_io import (
    atomic_create_text,
    file_sha256,
    parse_json_strict,
    read_regular_text_nofollow,
    release_created_files,
    rollback_created_files,
    serialize_json_strict,
    snapshot_directory_nofollow,
)

PACKAGE_VERSION = "1.51.0"
SOURCE_REVISION = "33a6c6e3de97fab9904afc80a3a2fac8b46d8bfb"


def runtime_info():
    directory = Path(__file__).absolute().with_name("dukascopy_node")
    return {
        "provider": "dukascopy",
        "package_version": PACKAGE_VERSION,
        "source_revision": SOURCE_REVISION,
        "bridge": str(directory / "bridge.cjs"),
        "process_owner": str(directory / "process_owner.py"),
        "install_directory": str(directory),
        "install_argv": ["npm", "ci", "--ignore-scripts", "--no-bin-links", "--prefix", str(directory)],
        "automatic_install": False,
        "automatic_browser_install": False,
    }


def invoke_bridge(request, *, node="node", timeout=300):
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive finite number of seconds")
    runtime = runtime_info()
    bridge = Path(runtime["bridge"])
    if not bridge.is_file():
        raise FileNotFoundError("Bundled Dukascopy bridge is missing; reinstall the Kronos package")
    environment = os.environ.copy()
    for key in ("NODE_OPTIONS", "NODE_PATH", "DEBUG"):
        environment.pop(key, None)
    if sys.platform != "linux":
        raise RuntimeError("Controlled Node acquisition requires Linux/WSL process ownership")
    payload = serialize_json_strict(request, label="Dukascopy request")
    try:
        with subprocess.Popen([sys.executable, "-I", runtime["process_owner"], node, str(bridge), str(timeout)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, env=environment,
                              start_new_session=True) as process:
            try:
                stdout, stderr = process.communicate(payload)
            finally:
                if process.poll() is None:
                    process.terminate()
                process.wait()
    except FileNotFoundError as exc:
        raise RuntimeError("Node.js is unavailable; install a supported Node runtime and the pinned optional npm package") from exc
    if process.returncode:
        detail = stderr.strip() or f"bridge exited {process.returncode}"
        raise RuntimeError(f"Dukascopy bridge failed: {detail}")
    response = parse_json_strict(stdout, label="Dukascopy bridge response")
    if not isinstance(response, dict) or type(response.get("schema_version")) is not int or response["schema_version"] != 1 or response.get("provider") != "dukascopy":
        raise ValueError("Dukascopy bridge returned an unsupported response identity")
    if response.get("package_version") != PACKAGE_VERSION or response.get("source_revision") != SOURCE_REVISION:
        raise ValueError("Dukascopy bridge version differs from the pinned integration")
    return response


def instrument_catalog(*, search=None, summary=False, node="node", timeout=300):
    result = invoke_bridge({"operation": "catalog"}, node=node, timeout=timeout)
    instruments = result.get("instruments")
    if not isinstance(instruments, list) or any(not isinstance(item, dict) or not isinstance(item.get("id"), str) for item in instruments):
        raise ValueError("Dukascopy catalog is malformed")
    identifiers = [item["id"] for item in instruments]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Dukascopy catalog contains duplicate instrument ids")
    total = len(instruments)
    if search:
        query = search.casefold()
        instruments = [item for item in instruments if query in serialize_json_strict(item, label="instrument metadata").casefold()]
    result = dict(result, total_instruments=total, matching_instruments=len(instruments))
    if summary:
        result.pop("instruments")
    else:
        result["instruments"] = instruments
    return result


def _request_document(path):
    text = read_regular_text_nofollow(Path(path).expanduser())
    if text is None:
        raise FileNotFoundError(path)
    request = parse_json_strict(text, label="Dukascopy acquisition request")
    _validate_request(request)
    return request


def _validate_request(request):
    if not isinstance(request, dict) or set(request) != {"operation", "rights_reference", "config"}:
        raise ValueError("request requires exactly operation, rights_reference and config")
    if request["operation"] not in {"historical", "realtime"}:
        raise ValueError("fetch operation must be historical or realtime")
    if not isinstance(request["rights_reference"], str) or not request["rights_reference"].strip():
        raise ValueError("a nonempty rights_reference for the intended automated use is required")
    config = request["config"]
    if not isinstance(config, dict) or not isinstance(config.get("instrument"), str) or not config["instrument"].strip():
        raise ValueError("config requires an explicit upstream instrument id")
    if not isinstance(config.get("timeframe"), str):
        raise ValueError("config requires an explicit timeframe")
    dates = config.get("dates")
    if not isinstance(dates, dict) or set(dates) != {"from", "to"}:
        raise ValueError("dates requires explicit from and to timestamps")
    parsed = []
    for name in ("from", "to"):
        value = dates[name]
        if not isinstance(value, str):
            raise ValueError(f"dates.{name} must be a timezone-aware ISO timestamp")
        instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if instant.tzinfo is None or instant.utcoffset() is None:
            raise ValueError(f"dates.{name} must include its timezone")
        parsed.append(instant)
    if parsed[0] >= parsed[1]:
        raise ValueError("dates.from must be before dates.to")
    if config.get("priceType", "bid") not in {"bid", "ask"}:
        raise ValueError("priceType must be bid or ask; use --paired for both candle sides")


def _publish(path, document, parent_identities):
    token = atomic_create_text(path, serialize_json_strict(document, label=path.name, indent=2, sort_keys=True) + "\n")
    if token.parent_identities != parent_identities:
        rollback_created_files((token,))
        raise OSError("capture output directory changed during acquisition")
    return token


def _validate_capture(capture, request):
    config = request["config"]
    expected_side = "both" if config["timeframe"] == "tick" else config["priceType"]
    expected = {"operation": request["operation"], "instrument": config["instrument"],
                "timeframe": config["timeframe"], "price_type": expected_side,
                "rights_reference": request["rights_reference"],
                "rights_status": "caller_declared_not_independently_verified"}
    if any(capture.get(key) != value for key, value in expected.items()) or not isinstance(capture.get("rows"), list):
        raise ValueError("capture identity or rows do not match the requested source")
    if capture.get("synthetic") is not False:
        raise ValueError("provider fetch cannot silently substitute a synthetic capture")
    effective = capture.get("request")
    _validate_request({"operation": request["operation"], "rights_reference": request["rights_reference"], "config": effective})
    defaults = {"priceType": "bid", "batchSize": 1, "pauseBetweenBatchesMs": 1000,
                "requestIntervalMs": 1000, "rateLimitRetryCount": 0, "useCache": False,
                "cacheFolderPath": "", "retryCount": 0, "retryOnEmpty": False,
                "pauseBetweenRetriesMs": 1000, "wafMode": "off", "chromePath": "",
                "wafTimeoutMs": 60000, "timeoutMs": 120000}
    required = {"format": "json", "utcOffset": 0, "volumes": True, "volumeUnits": "units",
                "ignoreFlats": False, "wafTokenCache": False, "wafTokenCachePath": "",
                "failAfterRetryCount": True}
    expected_config = {**defaults, **config, **required}
    if set(effective) != set(expected_config):
        raise ValueError("capture effective request has missing or unexpected settings")
    for key, value in expected_config.items():
        actual = effective.get(key)
        if key == "dates":
            if any(datetime.fromisoformat(actual[name].replace("Z", "+00:00")) !=
                   datetime.fromisoformat(value[name].replace("Z", "+00:00")) for name in ("from", "to")):
                raise ValueError("capture request dates differ from the requested window")
        elif key == "cacheFolderPath" and value:
            if actual != os.path.abspath(value):
                raise ValueError("capture cache path differs from the requested path")
        elif type(actual) is not type(value) or actual != value:
            raise ValueError(f"capture effective request differs for {key}")
    return expected_side


def fetch_capture(request_path, output_dir, *, paired=False, node="node", timeout=300):
    request = _request_document(request_path)
    if paired and request["config"]["timeframe"] == "tick":
        raise ValueError("ticks already contain both quote sides; --paired is for candles")
    destination = Path(os.path.abspath(Path(output_dir).expanduser()))
    if snapshot_directory_nofollow(destination, max_entries=1) is not None:
        raise FileExistsError("capture output directory must be absent")
    # Claim the directory through the same no-follow ownership primitive as data artifacts.
    claim = atomic_create_text(destination / "request.json", serialize_json_strict(request, label="request", indent=2, sort_keys=True) + "\n")
    if not any(token.path == destination for token in claim.created_directories):
        rollback_created_files((claim,))
        raise FileExistsError("capture output directory appeared concurrently")
    request_hash = claim.sha256
    manifest = {
        "schema_version": 1, "provider": "dukascopy", "status": "incomplete",
        "request_sha256": request_hash, "rights_reference": request["rights_reference"],
        "rights_status": "caller_declared_not_independently_verified",
        "package_version": PACKAGE_VERSION, "source_revision": SOURCE_REVISION,
        "captures": [], "paired": bool(paired), "synthetic": False,
        "coverage_status": "not_independently_verified",
    }
    first_side = request["config"].get("priceType", "bid")
    sides = [first_side, "ask" if first_side == "bid" else "bid"] if paired else [first_side]
    owned = [claim]
    try:
        for side in sides:
            current = copy.deepcopy(request)
            current["config"]["priceType"] = side
            capture = invoke_bridge(current, node=node, timeout=timeout)
            expected_side = _validate_capture(capture, current)
            name = "ticks.json" if expected_side == "both" else f"{side}.json"
            token = _publish(destination / name, capture, claim.parent_identities)
            owned.append(token)
            digest = token.sha256
            manifest["captures"].append({"path": name, "sha256": digest, "rows": len(capture["rows"]), "price_type": expected_side})
        for token in owned:
            if file_sha256(token.path) != token.sha256:
                raise OSError("capture or request bytes changed during acquisition")
        manifest["status"] = "complete" if all(item["rows"] > 0 for item in manifest["captures"]) else "empty"
    except Exception as exc:
        manifest["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest["manifest_hash"] = hash_mapping(manifest)
        try:
            owned.append(_publish(destination / "capture_manifest.json", manifest, claim.parent_identities))
        finally:
            release_created_files(owned)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", default="node", help="Node.js executable; never installed automatically")
    parser.add_argument("--timeout", type=float, default=300, help="Maximum seconds per bridge invocation")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("runtime", help="Show the bundled bridge and explicit npm installation command")
    catalog = commands.add_parser("catalog", help="List every instrument supported by the pinned package, without network access")
    catalog.add_argument("--search")
    catalog.add_argument("--summary", action="store_true")
    fetch = commands.add_parser("fetch", help="Explicit bounded acquisition; requires a provider-use rights reference")
    fetch.add_argument("--request", required=True)
    fetch.add_argument("--output-dir", required=True)
    fetch.add_argument("--paired", action="store_true", help="Capture both bid and ask candle sides")
    convert = commands.add_parser("import", help="Validate local captures and produce research-compatible CSV/data metadata")
    convert.add_argument("--capture", required=True)
    convert.add_argument("--paired-capture")
    convert.add_argument("--output-dir", required=True)
    convert.add_argument("--as-of", required=True)
    convert.add_argument("--price-basis", choices=("bid", "ask", "mid"), default="bid")
    convert.add_argument("--tick-bar-interval", default="1min")
    args = parser.parse_args(argv)
    try:
        if args.command == "runtime":
            result = runtime_info()
        elif args.command == "catalog":
            result = instrument_catalog(search=args.search, summary=args.summary, node=args.node, timeout=args.timeout)
        elif args.command == "fetch":
            result = fetch_capture(args.request, args.output_dir, paired=args.paired, node=args.node, timeout=args.timeout)
        else:
            from .dukascopy_import import import_dukascopy_capture
            result = import_dukascopy_capture(args.capture, args.output_dir, as_of=args.as_of,
                                             paired_capture_path=args.paired_capture, price_basis=args.price_basis,
                                             tick_bar_interval=args.tick_bar_interval)
        print(serialize_json_strict(result, label="Dukascopy command result", indent=2, sort_keys=True))
        return 0 if result.get("status") != "empty" else 3
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"kronos-dukascopy: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
