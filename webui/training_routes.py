"""Same-origin managed training API; configuration and model paths stay private."""
import json

from flask import Blueprint, current_app, jsonify, render_template, request

from kronos_ops.training_jobs import TrainingJobError, TrainingJobManager
try:
    from .qdm_routes import _origin_tuple
except ImportError:  # Match app.py's supported direct-script entrypoint.
    from qdm_routes import _origin_tuple

bp = Blueprint("training", __name__)


def training_manager():
    config = current_app.config
    paths = None
    if config.get("KRONOS_TRAINING_TOKENIZER") or config.get("KRONOS_TRAINING_PREDICTOR"):
        paths = {"tokenizer": config.get("KRONOS_TRAINING_TOKENIZER"), "predictor": config.get("KRONOS_TRAINING_PREDICTOR")}
    contract = config.get("KRONOS_TRAINING_SOURCE_CONTRACT")
    if isinstance(contract, str):
        try:
            with open(contract) as stream:
                contract = json.load(stream)
        except (OSError, ValueError):
            contract = None
    return TrainingJobManager(config["KRONOS_DATA_DIR"], state_dir=config.get("KRONOS_TRAINING_STATE_DIR"),
                              model_paths=paths, source_contract=contract,
                              before_start=config.get("KRONOS_TRAINING_BEFORE_START"))


def _error(code, message, status):
    return jsonify(error={"code": code, "message": message}), status


def _body():
    origin, site = request.headers.get("Origin"), request.headers.get("Sec-Fetch-Site")
    try:
        if site and site != "same-origin":
            raise ValueError
        if origin:
            if _origin_tuple(origin) != _origin_tuple(request.host_url):
                raise ValueError
        elif site != "same-origin":
            raise ValueError
    except ValueError:
        return None, _error("same_origin_required", "Training changes require a same-origin request", 403)
    if request.mimetype != "application/json":
        return None, _error("invalid_json", "Send Content-Type application/json", 415)
    if request.content_length is not None and request.content_length > 4096:
        return None, _error("invalid_json", "JSON request is too large", 413)

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError
            result[key] = value
        return result

    def constant(_value):
        raise ValueError

    try:
        payload = request.stream.read(4097)
        if len(payload) > 4096:
            return None, _error("invalid_json", "JSON request is too large", 413)
        body = json.loads(payload, object_pairs_hook=pairs, parse_constant=constant)
        if not isinstance(body, dict):
            raise ValueError
    except (ValueError, UnicodeError):
        return None, _error("invalid_json", "Send one strict JSON object without duplicate keys or nonfinite numbers", 400)
    return body, None


@bp.errorhandler(TrainingJobError)
def _job_error(exc):
    status = {"invalid_request": 400, "not_found": 404, "busy": 409, "integrity": 409}.get(exc.code, 503)
    return _error(exc.code, str(exc), status)


@bp.errorhandler(OSError)
def _storage_error(_exc):
    return _error("storage_unavailable", "Private training storage is unavailable", 503)


@bp.get("/training")
def training_page():
    return render_template("training.html")


@bp.get("/api/training/status")
def status():
    return jsonify(training_manager().status())


@bp.post("/api/training/jobs")
def create_job():
    body, error = _body()
    if error is not None:
        return error
    return jsonify(job=training_manager().submit(body)), 202


@bp.get("/api/training/jobs/<job_id>")
def get_job(job_id):
    return jsonify(job=training_manager().get_job(job_id))


@bp.post("/api/training/jobs/<job_id>/cancel")
def cancel_job(job_id):
    body, error = _body()
    if error is not None:
        return error
    if body:
        return _error("invalid_request", "Pause accepts only an empty JSON object", 400)
    return jsonify(job=training_manager().cancel(job_id)), 202


@bp.post("/api/training/jobs/<job_id>/resume")
def resume_job(job_id):
    body, error = _body()
    if error is not None:
        return error
    if body:
        return _error("invalid_request", "Resume preserves immutable settings and accepts only an empty JSON object", 400)
    return jsonify(job=training_manager().resume(job_id)), 202
