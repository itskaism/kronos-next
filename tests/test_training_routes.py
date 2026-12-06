"""HTTP mutations are same-origin, strict, bounded and path-free."""
import pytest
from flask import Flask

from webui.training_routes import bp, training_manager


@pytest.fixture
def app(tmp_path):
    application = Flask(__name__)
    application.config.update(TESTING=True, KRONOS_DATA_DIR=str(tmp_path / "data"),
                              KRONOS_TRAINING_STATE_DIR=str(tmp_path / "state"))
    application.register_blueprint(bp)
    return application


@pytest.mark.parametrize("headers,status", [({}, 403), ({"Origin": "https://attacker.invalid"}, 403),
    ({"Origin": "http://localhost", "Sec-Fetch-Site": "cross-site"}, 403),
    ({"Sec-Fetch-Site": "same-origin", "Content-Type": "text/plain"}, 415)])
def test_mutations_require_same_origin_json(app, headers, status):
    assert app.test_client().post("/api/training/jobs", data="{}", headers=headers).status_code == status


@pytest.mark.parametrize("body,status", [('[]', 400), ('{"epochs":1,"epochs":2}', 400),
                                         ('{"epochs":NaN}', 400), (' ' * 4097, 413)])
def test_strict_bounded_json_rejected_before_manager(app, body, status):
    response = app.test_client().post("/api/training/jobs", data=body,
        headers={"Sec-Fetch-Site": "same-origin", "Content-Type": "application/json"})
    assert response.status_code == status


def test_client_cannot_select_checkpoint_paths_or_cpu(app):
    response = app.test_client().post("/api/training/jobs", json={"device": "cpu", "predictor": "/tmp/weights"},
                                      headers={"Sec-Fetch-Site": "same-origin"})
    assert response.status_code == 400
    assert response.json["error"]["code"] == "invalid_request"


def test_resume_never_accepts_mutated_settings(app):
    response = app.test_client().post("/api/training/jobs/" + "a" * 32 + "/resume", json={"epochs": 2},
                                      headers={"Sec-Fetch-Site": "same-origin"})
    assert response.status_code == 400


def test_manager_observes_updated_application_configuration(app, tmp_path):
    with app.app_context():
        first = training_manager()
        app.config["KRONOS_TRAINING_STATE_DIR"] = str(tmp_path / "other-state")
        second = training_manager()
    assert first.state_dir != second.state_dir


def test_new_requests_reject_historical_scalar_timeframe(app):
    response = app.test_client().post("/api/training/jobs", json={"timeframe": "H1"},
                                      headers={"Sec-Fetch-Site": "same-origin"})
    assert response.status_code == 400
    assert response.json["error"]["code"] == "invalid_request"


@pytest.mark.parametrize("selection", [None, ["H1", "MN1"]])
def test_new_request_submits_one_multitimeframe_job(app, monkeypatch, selection):
    import os
    import json
    from pathlib import Path
    import kronos_ops.training_jobs as jobs
    from model.timeframes import TIMEFRAME_NAMES

    app.config.update(
        KRONOS_TRAINING_TOKENIZER=app.config["KRONOS_TRAINING_STATE_DIR"] + "/tokenizer",
        KRONOS_TRAINING_PREDICTOR=app.config["KRONOS_TRAINING_STATE_DIR"] + "/predictor",
    )

    source_id = "qdm/generations/" + "a" * 32 + "/XAUUSD_M1.csv"
    monkeypatch.setattr(jobs.TrainingJobManager, "_capabilities", lambda _: {"ready": True})
    monkeypatch.setattr(jobs, "source_choices", lambda *_: [
        {"ready": True, "source": "M1", "file_id": source_id}])
    launched = []

    def launch(self, job, worker, gpu, before_start):
        os.close(worker)
        os.close(gpu)
        launched.append(job)
        return jobs._public(job)

    monkeypatch.setattr(jobs.TrainingJobManager, "_launch", launch)
    request = {"source": "M1", "source_file_id": source_id, "test_end": "2026-01-31T23:59:59Z"}
    if selection is not None:
        request["timeframes"] = selection
    response = app.test_client().post("/api/training/jobs", json=request,
                                      headers={"Sec-Fetch-Site": "same-origin"})
    assert response.status_code == 202
    assert len(launched) == 1
    settings = response.json["job"]["settings"]
    assert settings["timeframes"] == (list(TIMEFRAME_NAMES) if selection is None else selection)
    assert "timeframe" not in settings and "private" not in response.json["job"]
    records = list((Path(app.config["KRONOS_TRAINING_STATE_DIR"]) / "jobs").glob("*/job.json"))
    assert len(records) == 1
    durable = json.loads(records[0].read_text())
    assert durable["id"] == response.json["job"]["id"]
    assert durable["settings"] == settings and durable["status"] == "queued"
    assert durable["private"]["model_paths"]["predictor"] not in response.get_data(as_text=True)


@pytest.mark.parametrize("gate", ["not_applied", "accepted"])
def test_available_models_preserves_price_gate_and_manual_selection(monkeypatch, gate):
    import importlib
    from types import SimpleNamespace

    web = importlib.import_module("webui.app")
    entry = {
        "label": "Historical test checkpoint", "file_id": "training/test/bars.csv",
        "approved": gate == "accepted", "price_gate": gate,
        "gate_policy": "validation-price-v2" if gate == "accepted" else None,
        "pretrained_ratio_macro": 0.812 if gate == "accepted" else None,
        "persistence_ratio_macro": 1.031 if gate == "accepted" else None,
        "beats_persistence": False if gate == "accepted" else None,
    }
    monkeypatch.setattr(web, "training_manager", lambda: SimpleNamespace(completed_models=lambda: {"test": entry}))
    response = web.app.test_client().get("/api/available-models")
    assert response.status_code == 200
    model = response.json["models"]["trained-test"]
    for key in ("approved", "price_gate", "gate_policy", "pretrained_ratio_macro",
                "persistence_ratio_macro", "beats_persistence"):
        assert model[key] == entry[key]
    expected = (
        "Validation-accepted fine-tune: macro MAE ratio 0.812 vs pretrained, 1.031 vs last-close. Manual selection only."
        if gate == "accepted" else "Historical fine-tune; price gate not applied. Manual selection only."
    )
    assert model["description"] == expected
