"""Fixed-scope QDM HTTP boundary, independent of forecasting dependencies."""
from contextlib import closing
from itertools import islice
import json
from urllib.parse import urlsplit

from flask import Blueprint, current_app, jsonify, render_template, request

from kronos_ops.qdm import JobManager, QdmError

bp = Blueprint("qdm", __name__)


def _manager():
    return JobManager(
        current_app.config["KRONOS_DATA_DIR"],
        runtime=current_app.config.get("KRONOS_QDM_RUNTIME"),
        state_dir=current_app.config.get("KRONOS_QDM_STATE_DIR"),
        parallelism=current_app.config.get("KRONOS_QDM_PARALLELISM"),
        tick_runtime=current_app.config.get("KRONOS_QDM_TICK_RUNTIME"),
    )


def _error(code, message, status):
    return jsonify(error={"code": code, "message": message}), status


def _origin_tuple(value):
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise ValueError
    return parsed.scheme, parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)


def _mutation_body():
    # CORS allowlists do not authorize native-process mutations. Deployment must
    # configure trusted proxy handling in Flask, not trust forwarded headers here.
    origin = request.headers.get("Origin")
    fetch_site = request.headers.get("Sec-Fetch-Site")
    try:
        if fetch_site and fetch_site != "same-origin":
            raise ValueError
        if origin:
            if _origin_tuple(origin) != _origin_tuple(request.host_url):
                raise ValueError
        elif fetch_site != "same-origin":
            raise ValueError
    except ValueError:
        return None, _error("same_origin_required", "QDM changes require a same-origin request.", 403)
    if request.mimetype != "application/json":
        return None, _error("invalid_json", "Send a JSON object with Content-Type application/json.", 415)
    if request.content_length is not None and request.content_length > 4096:
        return None, _error("invalid_json", "The JSON request is too large.", 413)

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError
            result[key] = value
        return result

    def invalid_constant(_value):
        raise ValueError

    try:
        raw = request.stream.read(4097)
        if len(raw) > 4096:
            return None, _error("invalid_json", "The JSON request is too large.", 413)
        body = json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid_constant)
        if not isinstance(body, dict):
            raise ValueError
    except (ValueError, UnicodeError):
        return None, _error("invalid_json", "Send one strict JSON object without duplicate keys or nonfinite numbers.", 400)
    return body, None


@bp.errorhandler(QdmError)
def _qdm_error(exc):
    status = {"not_found": 404, "busy": 409, "invalid_request": 400}.get(exc.code, 503)
    return _error(exc.code, str(exc), status)


@bp.errorhandler(OSError)
def _storage_error(_exc):
    return _error("storage_unavailable", "Private QDM storage is unavailable. Check the server configuration.", 503)


@bp.get("/data")
def data_page():
    return render_template("data.html")


@bp.get("/api/qdm/status")
def status():
    return jsonify(_manager().status())


@bp.post("/api/qdm/jobs")
def create_job():
    body, error = _mutation_body()
    if error is not None:
        return error
    return jsonify(job=_manager().submit(body)), 202


@bp.get("/api/qdm/jobs/<job_id>")
def get_job(job_id):
    return jsonify(job=_manager().get(job_id))


@bp.post("/api/qdm/jobs/<job_id>/cancel")
def cancel_job(job_id):
    body, error = _mutation_body()
    if error is not None:
        return error
    if body:
        return _error("invalid_request", "Cancellation accepts only an empty JSON object.", 400)
    # Cancelling a terminal job is idempotent: return that terminal job unchanged.
    return jsonify(job=_manager().cancel(job_id)), 202


@bp.get("/api/qdm/ticks")
def ticks():
    from kronos_ops.qdm_dataset import get_qdm_tick_dataset, iter_qdm_ticks
    if set(request.args) - {"limit"} or len(request.args.getlist("limit")) > 1:
        return _error("invalid_request", "Tick preview accepts only one limit from 1 to 100.", 400)
    raw_limit = request.args.get("limit", "20")
    if len(raw_limit) > 3 or not raw_limit.isascii() or not raw_limit.isdigit() or not 1 <= int(raw_limit) <= 100:
        return _error("invalid_request", "Tick preview limit must be from 1 to 100.", 400)
    data_dir = current_app.config["KRONOS_DATA_DIR"]
    try:
        dataset = get_qdm_tick_dataset(data_dir)
        if dataset is None:
            return jsonify(dataset=None, rows=[])
        with closing(iter_qdm_ticks(data_dir, dataset["file_id"])) as stream:
            rows = list(islice(stream, int(raw_limit)))
        return jsonify(dataset=dataset, rows=rows)
    except ValueError:
        return _error("dataset_unavailable", "Published tick data is unavailable or changed. Republish cached ticks.", 503)
