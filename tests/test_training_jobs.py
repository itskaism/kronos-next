"""Durable ownership and API policy tests; no training subprocess is launched."""
import json
import os
import subprocess
import sys
import select

import pytest

from kronos_ops.training_data import atomic_json
from kronos_ops.training_jobs import TrainingJobError, TrainingJobManager, _lock


def manager(tmp_path):
    return TrainingJobManager(tmp_path / "data", state_dir=tmp_path / "state", model_paths={})


def stored_job(owner, status="training"):
    job_id = "a" * 32
    directory = owner._job_dir(job_id)
    directory.mkdir()
    job = {"id": job_id, "status": status, "stage": status, "resumable": False,
           "settings": {}, "private": {"secret_path": "/private/never-public"}}
    atomic_json(directory / "job.json", job)
    atomic_json(owner.state_dir / "latest.json", {"id": job_id})
    return job_id, directory


def test_gpu_inference_lease_blocks_training_and_exclusive_blocks_inference(tmp_path):
    owner = manager(tmp_path)
    with owner.inference_guard("cuda:0"):
        with pytest.raises(TrainingJobError, match="currently owns"):
            owner._reserve()
    worker, gpu = owner._reserve()
    try:
        with pytest.raises(TrainingJobError, match="reserved"):
            with owner.inference_guard("cuda:0"):
                pytest.fail("exclusive lease must prevent inference")
        with owner.inference_guard("cpu"):
            pass
    finally:
        os.close(gpu)
        os.close(worker)


def test_live_worker_is_not_interrupted_by_a_new_manager_instance(tmp_path):
    owner = manager(tmp_path)
    job_id, _ = stored_job(owner)
    descriptor = _lock(owner.state_dir / ".worker.lock")
    try:
        recreated = manager(tmp_path)
        assert recreated.get_job(job_id)["status"] == "training"
        assert "private" not in recreated.get_job(job_id)
    finally:
        os.close(descriptor)
    assert manager(tmp_path).get_job(job_id)["status"] == "interrupted"
    assert owner.active_job() is None


def test_pause_is_durable_request_without_rewriting_worker_state(tmp_path):
    owner = manager(tmp_path)
    job_id, directory = stored_job(owner)
    descriptor = _lock(owner.state_dir / ".worker.lock")
    try:
        assert owner.cancel(job_id)["status"] == "pause_requested"
        assert (directory / "pause").is_file()
        assert json.loads((directory / "job.json").read_text())["status"] == "training"
    finally:
        os.close(descriptor)


def test_incomplete_jobs_never_resolve_as_models_and_ids_are_not_paths(tmp_path):
    owner = manager(tmp_path)
    job_id, _ = stored_job(owner, "paused")
    assert owner.completed_models() == {}
    with pytest.raises(TrainingJobError, match="completed"):
        owner.resolve_model(job_id)
    with pytest.raises(TrainingJobError, match="Unknown"):
        owner.get_job("../../etc/passwd")
    with pytest.raises(TrainingJobError, match="exact checkpoint"):
        owner.resume(job_id)


def test_private_state_cannot_live_under_public_data(tmp_path):
    with pytest.raises(TrainingJobError, match="Private training state"):
        TrainingJobManager(tmp_path, state_dir=tmp_path / "private")


def test_owned_subprocess_keeps_reservations_until_exit(tmp_path, monkeypatch):
    owner = manager(tmp_path)
    job_id, _ = stored_job(owner, "queued")
    worker, gpu = owner._reserve()
    release = tmp_path / "release"
    children = []
    real_popen = subprocess.Popen

    def before_start():
        with pytest.raises(TrainingJobError, match="reserved"):
            with owner.inference_guard("cuda:0"):
                pytest.fail("callback must run after exclusive GPU reservation")

    def spawn(_command, **kwargs):
        code = (
            "import pathlib,sys,time\n"
            "release=pathlib.Path(sys.argv[1]); deadline=time.monotonic()+10\n"
            "print('ready',flush=True)\n"
            "while not release.exists() and time.monotonic()<deadline: time.sleep(.01)\n"
            "sys.exit(0 if release.exists() else 2)\n"
        )
        child = real_popen([sys.executable, "-c", code, str(release)],
                           **{**kwargs, "stdout": subprocess.PIPE})
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", spawn)
    owner._launch(owner._read_job(job_id), worker, gpu, before_start)
    child = children[0]
    try:
        assert select.select([child.stdout], [], [], 5)[0]
        assert child.stdout.readline() == b"ready\n"
        with pytest.raises(TrainingJobError, match="currently owns"):
            owner._reserve()
        with pytest.raises(TrainingJobError, match="reserved"):
            with owner.inference_guard("cuda:0"):
                pytest.fail("child must retain the inherited exclusive GPU lease")
    finally:
        release.touch()
        child.wait(timeout=12)
        child.stdout.close()
    assert child.returncode == 0
    worker, gpu = owner._reserve()
    os.close(gpu)
    os.close(worker)


def test_actual_cuda_callback_pause_resumes_exact_optimizer_and_rng(tmp_path):
    import copy
    import torch
    from finetune.utils.exact_resume import rng_state
    from tests.test_training_resume import assert_equal, latest, make_session, step
    if not torch.cuda.is_available():
        pytest.skip("Managed training requires actual CUDA")
    model, optimizer, scheduler, recovery = make_session(tmp_path)
    recovery.interval = 0
    recovery.stop_requested = lambda: True
    observed = []
    recovery.progress_callback = observed.append
    step(model, optimizer, scheduler)
    assert recovery.boundary(0, 1, 1, float("inf"))
    checkpoint = latest(recovery)
    assert observed[0]["checkpoint_saved"] is True
    for _ in range(5):
        step(model, optimizer, scheduler)
    expected = copy.deepcopy((model.state_dict(), optimizer.state_dict(), scheduler.state_dict(), rng_state()))
    model, optimizer, scheduler, recovery = make_session(tmp_path, resume=checkpoint)
    assert recovery.step == 1
    for _ in range(5):
        step(model, optimizer, scheduler)
    assert_equal(expected, (model.state_dict(), optimizer.state_dict(), scheduler.state_dict(), rng_state()))


def unified_manifest(job_id):
    from model.timeframes import TIMEFRAME_IDS

    frames = {name: {
        "timeframe": name, "timeframe_id": TIMEFRAME_IDS[name],
        "file_id": f"training/{job_id}/{name}/bars.csv", "sha256": name + "-public",
        "fit_file": f"fit/{name}.csv", "fit_sha256": name + "-fit",
        "contract": {"instrument": "XAUUSD"}, "lookback": 4 if name == "H1" else 2, "horizon": 1,
        "rows": 8, "split_counts": {"train": 4, "validation": 2, "test": 2},
        "evaluation_origins": [6], "evaluation_sample_count": 8, "excluded_bins": 0,
        "sampling": {"train_unique_windows": 2, "train_replay_windows": 30},
    } for name in ("H1", "MN1")}
    return {"schema_version": 2, "timeframes": list(frames), "frames": frames,
            "source_sha256": "source-hash", "quote_basis": "bid", "identity": "manifest-identity",
            "source": {"private_path": "/private/source"}}


def test_public_multitimeframe_data_and_one_registered_model(tmp_path):
    from kronos_ops.training_jobs import _public_data

    owner = manager(tmp_path)
    job_id, directory = stored_job(owner, "completed")
    manifest = unified_manifest(job_id)
    public = _public_data(manifest)
    assert public["timeframes"] == ["H1", "MN1"]
    assert public["rows"] == 16
    assert public["frames"]["MN1"]["lookback"] == 2
    assert public["frames"]["H1"]["sampling"]["train_replay_windows"] == 30
    assert "fit_file" not in json.dumps(public) and "/private" not in json.dumps(public)
    job = owner._read_job(job_id)
    job.update(settings={"timeframes": ["H1", "MN1"], "mode": "lora"}, data=public,
               checkpoint={"sha256": "one-checkpoint"}, evaluation={"per_timeframe": {"H1": {}, "MN1": {}}})
    atomic_json(directory / "job.json", job)
    catalog = owner.completed_models()
    assert list(catalog) == [job_id]
    registered = catalog[job_id]
    assert registered["timeframes"] == ["H1", "MN1"]
    assert registered["file_id"] == public["frames"]["H1"]["file_id"]
    assert registered["file_ids"] == {name: public["frames"][name]["file_id"] for name in public["timeframes"]}
    assert registered["automatic_promotion"] is False
    # Historical schema2 jobs stay readable, but no price gate was ever applied to them.
    assert registered["approved"] is False and registered["price_gate"] == "not_applied"
    assert registered["gate_policy"] is None and registered["pretrained_ratio_macro"] is None


def test_historical_completed_model_keeps_scalar_dataset(tmp_path):
    owner = manager(tmp_path)
    job_id, directory = stored_job(owner, "completed")
    job = owner._read_job(job_id)
    job.update(settings={"timeframe": "H1", "mode": "full"}, data={"file_id": f"training/{job_id}/bars.csv"},
               checkpoint={"sha256": "historical"}, evaluation={"mae_delta": 0})
    atomic_json(directory / "job.json", job)
    registered = owner.completed_models()[job_id]
    assert registered["file_id"] == job["data"]["file_id"]
    assert "file_ids" not in registered and "timeframes" not in registered
    assert registered["approved"] is False and registered["price_gate"] == "not_applied"


def test_registered_model_config_must_match_manifest_timeframes(tmp_path, monkeypatch):
    import kronos_ops.research_training as research
    import kronos_ops.training_jobs as jobs

    owner = manager(tmp_path)
    job_id, directory = stored_job(owner, "completed")
    manifest = unified_manifest(job_id)
    identity = {"sha256": "trained"}
    job = owner._read_job(job_id)
    job.update(data=jobs._public_data(manifest), evaluation={"per_timeframe": {}},
               checkpoint={"sha256": "trained"},
               private={"model_paths": {"tokenizer": "/private/tokenizer"}, "trained_identity": identity})
    # A nonempty evaluation is required for registration.
    job["evaluation"]["automatic_promotion"] = False
    atomic_json(directory / "job.json", job)
    atomic_json(directory / "data.json", manifest)
    checkpoint = directory / "predictor" / "best_model"
    checkpoint.mkdir(parents=True)
    atomic_json(checkpoint / "config.json", {"timeframes": ["H1", "MN1"]})
    monkeypatch.setattr(research, "inspect_research_checkpoints", lambda _: identity)
    monkeypatch.setattr(jobs, "verify_data", lambda *_: {"H1": "public-H1", "MN1": "public-MN1"})
    resolved = owner.resolve_model(job_id)
    assert resolved["timeframes"] == ["H1", "MN1"]
    assert len(resolved["file_ids"]) == 2
    atomic_json(checkpoint / "config.json", {"timeframes": ["H1"]})
    with pytest.raises(TrainingJobError, match="integrity"):
        owner.resolve_model(job_id)


@pytest.mark.parametrize("outcome,selection_change,registered", [
    ("completed", {}, True),
    ("rejected", {}, False),
    ("completed", {"status": "rejected"}, False),
    ("completed", {"policy": "validation-price-v1"}, False),
    ("completed", {"selected_step": None}, False),
    ("completed", {"selected_epoch": 2}, False),
    ("completed", {"best_score": 1.01}, False),
])
def test_development_model_requires_matching_approved_selection(tmp_path, outcome, selection_change, registered):
    from kronos_ops.training_jobs import _public_data

    owner = manager(tmp_path)
    job_id, directory = stored_job(owner, outcome)
    manifest = unified_manifest(job_id)
    manifest.update(schema_version=3, validation_cohort={"identity": "frozen-validation"})
    selection = {"status": "accepted", "policy": "validation-price-v2", "selected_step": 7, "selected_epoch": 1,
                 "best_score": 0.9, "persistence_score": 1.08, "beats_persistence": False,
                 "cohort_identity": "frozen-validation", **selection_change}
    job = owner._read_job(job_id)
    job.update(settings={"timeframes": ["H1", "MN1"], "mode": "full"}, data=_public_data(manifest),
               checkpoint={"sha256": "selected-checkpoint", "step": 7, "epoch": 1},
               validation=selection, evaluation={"status": "not_run", "reason": "Development only"})
    atomic_json(directory / "job.json", job)
    catalog = owner.completed_models()
    assert (job_id in catalog) is registered
    if registered:
        assert catalog[job_id]["evaluation"]["status"] == "not_run"
        assert catalog[job_id]["validation"]["cohort_identity"] == "frozen-validation"
        assert catalog[job_id]["approved"] is True and catalog[job_id]["price_gate"] == "accepted"
        assert catalog[job_id]["gate_policy"] == "validation-price-v2"
        assert catalog[job_id]["pretrained_ratio_macro"] == 0.9
        assert catalog[job_id]["persistence_ratio_macro"] == 1.08 and catalog[job_id]["beats_persistence"] is False
    else:
        with pytest.raises(TrainingJobError) as rejected:
            owner.resolve_model(job_id)
        assert rejected.value.code == "not_ready"


def test_selection_artifact_must_match_registered_validation(tmp_path, monkeypatch):
    from finetune.utils.exact_resume import json_digest
    import kronos_ops.research_training as research
    import kronos_ops.training_jobs as jobs

    owner = manager(tmp_path)
    job_id, directory = stored_job(owner, "completed")
    manifest = unified_manifest(job_id)
    manifest.update(schema_version=3, validation_cohort={"identity": "frozen-validation"})
    selection = {"status": "accepted", "policy": "validation-price-v2", "selected_step": 7, "selected_epoch": 1,
                 "best_score": 0.9, "cohort_identity": "frozen-validation"}
    identity = {"sha256": "trained"}
    job = owner._read_job(job_id)
    job.update(data=jobs._public_data(manifest), evaluation={"status": "not_run"}, validation=selection,
               checkpoint={"sha256": "trained", "step": 7, "epoch": 1},
               private={"model_paths": {"tokenizer": "/private/tokenizer"}, "trained_identity": identity,
                        "validation_sha256": json_digest(selection)})
    atomic_json(directory / "job.json", job)
    atomic_json(directory / "data.json", manifest)
    best = directory / "predictor" / "best_model"
    best.mkdir(parents=True)
    atomic_json(best / "config.json", {"timeframes": ["H1", "MN1"]})
    atomic_json(best.parent / "selection.json", selection)
    monkeypatch.setattr(research, "inspect_research_checkpoints", lambda _: identity)
    monkeypatch.setattr(jobs, "verify_data", lambda *_: {"H1": "public-H1", "MN1": "public-MN1"})
    assert owner.resolve_model(job_id)["checkpoint_identity"] == identity
    atomic_json(best.parent / "selection.json", {**selection, "selected_epoch": 2})
    with pytest.raises(TrainingJobError) as changed:
        owner.resolve_model(job_id)
    assert changed.value.code == "integrity"
