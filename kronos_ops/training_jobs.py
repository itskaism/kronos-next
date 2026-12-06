"""Durable CUDA-only jobs using the existing CSV trainer and exact recovery.

Workers are detached subprocesses, own inherited advisory locks, and never trust
persisted PIDs for process control. Only generated IDs enter the public API.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import logging
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
import uuid

from .training_data import (BOUNDS, DEFAULTS, FLOAT_BOUNDS, atomic_json, curate_data, source_choices,
                            validate_settings, validate_source_contract, verify_data)
from model.timeframes import TIMEFRAME_NAMES, validate_timeframes

ACTIVE = {"queued", "preparing", "training", "evaluating", "pause_requested"}
_ID = re.compile(r"[0-9a-f]{32}\Z")


class TrainingJobError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class TrainingPaused(Exception):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat()


def _read(path):
    with Path(path).open() as stream:
        return json.load(stream)


def _lock(path, exclusive=True):
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(descriptor, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _public(job):
    return {key: job.get(key) for key in ("id", "status", "stage", "created_at", "updated_at", "settings",
            "progress", "data", "checkpoint", "validation", "evaluation", "error", "resumable", "gpu")}


def _public_data(data):
    """Project manifests without publishing private fit paths/source evidence."""
    if data.get("schema_version") not in (2, 3):
        return {key: data[key] for key in ("file_id", "sha256", "rows", "split_counts",
                "source_sha256", "quote_basis", "excluded_bins")}
    frame_keys = ("timeframe", "timeframe_id", "file_id", "sha256", "rows", "split_counts",
                  "lookback", "horizon", "excluded_bins", "evaluation_origins",
                  "evaluation_sample_count", "sampling", "coverage_policy", "window_policy",
                  "aggregation", "coverage", "train_unique_windows", "train_replay_windows",
                  "validation_unique_windows", "evaluation_eligible_origins")
    frames = {name: {key: data["frames"][name][key] for key in frame_keys if key in data["frames"][name]}
              for name in data["timeframes"]}
    projected = {"schema_version": data["schema_version"], "timeframes": data["timeframes"], "frames": frames,
                 "source_sha256": data["source_sha256"], "quote_basis": data["quote_basis"],
                 "rows": sum(frame["rows"] for frame in frames.values())}
    if data["schema_version"] == 3:
        projected["validation_cohort"] = data["validation_cohort"]
    return projected


def _model_datasets(job):
    data = job["data"]
    if data.get("schema_version") in (2, 3):
        names = list(validate_timeframes(data["timeframes"]))
        files = {name: data["frames"][name]["file_id"] for name in names}
        if not names or any(file_id != f"training/{job['id']}/{name}/bars.csv" for name, file_id in files.items()):
            raise ValueError("Registered timeframe dataset identity changed")
        return {"timeframes": names, "file_ids": files, "file_id": files["H1" if "H1" in files else names[0]]}
    return {"file_id": data["file_id"]}


def _model_gate(job):
    """Listing and approval status: only schema3 jobs can pass the price gate."""
    absent = {"listed": False, "approved": False, "price_gate": "not_applied", "gate_policy": None,
              "pretrained_ratio_macro": None, "persistence_ratio_macro": None, "beats_persistence": None}
    if job.get("status") != "completed" or not job.get("checkpoint"):
        return absent
    if (job.get("data") or {}).get("schema_version") == 3:
        selection = job.get("validation") or {}
        step, epoch, score = (selection.get(key) for key in ("selected_step", "selected_epoch", "best_score"))
        persistence = selection.get("persistence_score")
        approved = (selection.get("status") == "accepted" and selection.get("policy") == "validation-price-v2"
                    and type(step) is int and step > 0 and type(epoch) is int and epoch > 0
                    and type(score) in (int, float) and math.isfinite(score) and 0 <= score < 1
                    and step == job["checkpoint"].get("step") and epoch == job["checkpoint"].get("epoch"))
        if not approved:
            return absent
        return {"listed": True, "approved": True, "price_gate": "accepted", "gate_policy": selection["policy"],
                "pretrained_ratio_macro": float(score),
                "persistence_ratio_macro": float(persistence) if type(persistence) in (int, float) and math.isfinite(persistence) else None,
                "beats_persistence": selection.get("beats_persistence") is True}
    # Historical schema1/2 jobs stay readable for manual research; no price gate was applied.
    return dict(absent, listed=bool(job.get("evaluation")))


class TrainingJobManager:
    def __init__(self, data_dir, *, state_dir=None, model_paths=None, source_contract=None, before_start=None):
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.state_dir = Path(state_dir or os.environ.get("KRONOS_TRAINING_STATE_DIR", "~/.local/state/kronos-training")).expanduser().resolve()
        if self.state_dir == self.data_dir or self.data_dir in self.state_dir.parents:
            raise TrainingJobError("not_ready", "Private training state cannot be inside the public data directory")
        self.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        (self.state_dir / "jobs").mkdir(exist_ok=True, mode=0o700)
        self.model_paths = model_paths or {"tokenizer": os.environ.get("KRONOS_TRAINING_TOKENIZER"),
                                           "predictor": os.environ.get("KRONOS_TRAINING_PREDICTOR")}
        self.source_contract = source_contract
        if source_contract is None:
            configured = os.environ.get("KRONOS_TRAINING_SOURCE_CONTRACT")
            if configured:
                try:
                    self.source_contract = _read(configured)
                except (OSError, ValueError):
                    self.source_contract = None
        self.before_start = before_start

    def _job_dir(self, job_id):
        if not isinstance(job_id, str) or not _ID.fullmatch(job_id):
            raise TrainingJobError("not_found", "Unknown training job")
        return self.state_dir / "jobs" / job_id

    @contextmanager
    def _mutation(self):
        try:
            descriptor = _lock(self.state_dir / ".manager.lock")
        except BlockingIOError as exc:
            raise TrainingJobError("busy", "Another training operation is updating state") from exc
        try:
            yield
        finally:
            os.close(descriptor)

    @contextmanager
    def inference_guard(self, device):
        """Shared CUDA lease; a training worker holds the exclusive same lease."""
        value = str(device)
        if value in {"cpu", "mps", "mps:0"}:
            yield
            return
        if not re.fullmatch(r"cuda(?::[0-9]+)?", value):
            raise TrainingJobError("invalid_request", "Unsupported inference device")
        try:
            descriptor = _lock(self.state_dir / ".gpu.lock", exclusive=False)
        except BlockingIOError as exc:
            raise TrainingJobError("busy", "CUDA is reserved for managed training; reload the forecast model after it finishes") from exc
        try:
            yield
        finally:
            os.close(descriptor)

    def _read_job(self, job_id):
        path = self._job_dir(job_id) / "job.json"
        try:
            job = _read(path)
        except FileNotFoundError as exc:
            raise TrainingJobError("not_found", "Unknown training job") from exc
        return job

    def _reconcile(self, job):
        if job["status"] not in ACTIVE:
            return job
        try:
            descriptor = _lock(self.state_dir / ".worker.lock")
        except BlockingIOError:
            return job
        try:
            # Holding worker ownership rules out a still-running subprocess.
            job = self._read_job(job["id"])
            if job["status"] in ACTIVE:
                job.update(status="interrupted", stage="interrupted", updated_at=_now(),
                           error="Worker exited before publishing a terminal result", resumable=self._has_resume(job["id"]))
                atomic_json(self._job_dir(job["id"]) / "job.json", job)
            return job
        finally:
            os.close(descriptor)

    def _has_resume(self, job_id):
        directory = self._job_dir(job_id)
        return (directory / "data.json").is_file() and (directory / "predictor" / "resume" / "latest.json").is_file()

    def get_job(self, job_id):
        result = _public(self._reconcile(self._read_job(job_id)))
        if result["status"] in ACTIVE and (self._job_dir(job_id) / "pause").is_file():
            result["status"] = "pause_requested"
        return result

    def active_job(self):
        pointer = self.state_dir / "latest.json"
        if not pointer.is_file():
            return None
        job = self._reconcile(self._read_job(_read(pointer)["id"]))
        return _public(job) if job["status"] in ACTIVE else None

    def _capabilities(self):
        import torch
        configured = all(isinstance(self.model_paths.get(k), (str, Path))
                         and (Path(self.model_paths[k]) / "config.json").is_file()
                         and (Path(self.model_paths[k]) / "model.safetensors").is_file()
                         for k in ("tokenizer", "predictor"))
        cuda = torch.cuda.is_available()
        reasons = []
        if not configured:
            reasons.append("Pinned local pretrained tokenizer/predictor checkpoints are not configured; downloads are disabled")
        if not cuda:
            reasons.append("CUDA is unavailable; CPU fallback is disabled")
        try:
            validate_source_contract(self.source_contract)
        except (ValueError, TypeError):
            reasons.append("Documented source contract is required before training")
        return {"configured": configured, "cuda_available": cuda, "ready": not reasons, "reasons": reasons,
                "sources": ["M1", "tick"], "timeframes": list(TIMEFRAME_NAMES), "modes": ["lora", "full"],
                "tokenizer_policy": "frozen", "pretrained_only": True}

    def status(self):
        datasets = source_choices(self.data_dir, self.source_contract)
        defaults = dict(DEFAULTS)
        if datasets:
            selected = next((item for item in datasets if item["source"] == "M1"), datasets[0])
            defaults.update(source=selected["source"], source_file_id=selected["file_id"], test_end=selected["available_through"])
        pointer = self.state_dir / "latest.json"
        last = self.get_job(_read(pointer)["id"]) if pointer.is_file() else None
        capabilities = self._capabilities()
        if not any(item["ready"] for item in datasets):
            capabilities["ready"] = False
            capabilities["reasons"].append("No registered evidence-ready source dataset is available")
        return {"capabilities": capabilities, "defaults": defaults, "bounds": {**BOUNDS, **FLOAT_BOUNDS}, "datasets": datasets,
                "active_job": last if last and last["status"] in ACTIVE else None,
                "last_job": last, "completed_models": self.completed_models()}

    def _reserve(self):
        worker = gpu = None
        try:
            worker = _lock(self.state_dir / ".worker.lock")
            gpu = _lock(self.state_dir / ".gpu.lock")
        except OSError as exc:
            if worker is not None:
                os.close(worker)
            if isinstance(exc, BlockingIOError):
                raise TrainingJobError("busy", "A training worker or CUDA inference currently owns the GPU") from exc
            raise
        return worker, gpu

    def _launch(self, job, worker, gpu, before_start):
        try:
            callback = before_start or self.before_start
            if callback is not None:
                callback()
            directory = self._job_dir(job["id"])
            (directory / "pause").unlink(missing_ok=True)
            job.update(status="queued", stage="queued", updated_at=_now(), error=None, resumable=False)
            atomic_json(directory / "job.json", job)
            atomic_json(self.state_dir / "latest.json", {"id": job["id"]})
            environment = dict(os.environ)
            environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
            subprocess.Popen([sys.executable, "-m", "kronos_ops.training_jobs", "--worker", str(self.state_dir),
                              job["id"], str(gpu), str(worker)], cwd=Path(__file__).resolve().parents[1],
                             env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True, pass_fds=(gpu, worker))
        except BaseException:
            job.update(status="failed", stage="failed", updated_at=_now(), error="Unable to start the owned CUDA worker")
            atomic_json(self._job_dir(job["id"]) / "job.json", job)
            raise
        finally:
            os.close(gpu)
            os.close(worker)
        return _public(job)

    def submit(self, payload, *, before_start=None):
        try:
            settings = validate_settings(payload)
        except (ValueError, TypeError, KeyError) as exc:
            raise TrainingJobError("invalid_request", str(exc)) from exc
        capabilities = self._capabilities()
        if not capabilities["ready"]:
            raise TrainingJobError("not_ready", "; ".join(capabilities["reasons"]))
        choices = source_choices(self.data_dir, self.source_contract)
        if not any(item["ready"] and item["source"] == settings["source"] and item["file_id"] == settings["source_file_id"] for item in choices):
            raise TrainingJobError("invalid_request", "Select a registered evidence-ready source generation")
        with self._mutation():
            if self.active_job() is not None:
                raise TrainingJobError("busy", "A managed training job is already active")
            worker, gpu = self._reserve()
            job_id = uuid.uuid4().hex
            try:
                directory = self._job_dir(job_id)
                directory.mkdir(mode=0o700)
                job = {"id": job_id, "status": "queued", "stage": "queued", "created_at": _now(), "updated_at": _now(),
                       "settings": settings, "progress": {"epoch": 0, "epochs": settings["epochs"], "optimizer_step": 0,
                       "total_steps": None, "train_loss": None, "validation_loss": None}, "data": None,
                       "checkpoint": None, "validation": None, "evaluation": None, "error": None, "resumable": False, "gpu": None,
                       "private": {"data_dir": str(self.data_dir), "model_paths": {k: str(Path(v).resolve()) for k, v in self.model_paths.items()},
                                   "source_contract": self.source_contract}}
                atomic_json(directory / "job.json", job)
            except BaseException:
                os.close(worker)
                os.close(gpu)
                raise
            return self._launch(job, worker, gpu, before_start)

    def cancel(self, job_id):
        with self._mutation():
            job = self._reconcile(self._read_job(job_id))
            if job["status"] not in ACTIVE:
                return _public(job)
            # Only the worker writes its job state; cancellation is a separate
            # durable request, avoiding lost progress updates and PID signalling.
            atomic_json(self._job_dir(job_id) / "pause", {"requested_at": _now()})
            result = _public(job)
            result["status"] = "pause_requested"
            return result

    def resume(self, job_id, *, before_start=None):
        with self._mutation():
            job = self._reconcile(self._read_job(job_id))
            if job["status"] not in {"paused", "interrupted"} or not self._has_resume(job_id):
                raise TrainingJobError("invalid_request", "Only a paused/interrupted job with an exact checkpoint can resume")
            active = self.active_job()
            if active is not None:
                raise TrainingJobError("busy", "Another managed training job is active")
            capabilities = self._capabilities()
            if not capabilities["cuda_available"]:
                raise TrainingJobError("not_ready", "CUDA is unavailable; CPU fallback is disabled")
            worker, gpu = self._reserve()
            try:
                verify_data(self.data_dir, self._job_dir(job_id), _read(self._job_dir(job_id) / "data.json"))
                from .research_training import inspect_research_checkpoints
                if inspect_research_checkpoints(job["private"]["model_paths"]) != job["private"]["base_identity"]:
                    raise ValueError("Pinned pretrained checkpoint bytes changed")
            except (ValueError, OSError, KeyError) as exc:
                os.close(gpu)
                os.close(worker)
                raise TrainingJobError("integrity", "Immutable data or pretrained checkpoint integrity check failed") from exc
            return self._launch(job, worker, gpu, before_start)

    def completed_models(self):
        result = {}
        for path in sorted((self.state_dir / "jobs").glob("*/job.json")):
            job = _read(path)
            gate = _model_gate(job)
            if not gate["listed"]:
                continue
            names = job["settings"].get("timeframes", [job["settings"].get("timeframe", "unknown")])
            result[job["id"]] = {"id": job["id"], "label": f"XAUUSD {'/'.join(names)} {job['settings']['mode']} · {job['id'][:8]}",
                **_model_datasets(job), "mode": job["settings"]["mode"],
                "checkpoint_sha256": job["checkpoint"]["sha256"], "evaluation": job["evaluation"],
                "validation": job.get("validation"), "tokenizer_policy": "frozen", "automatic_promotion": False,
                **{key: gate[key] for key in ("approved", "price_gate", "gate_policy", "pretrained_ratio_macro",
                                              "persistence_ratio_macro", "beats_persistence")}}
        return result

    def resolve_model(self, job_id):
        job = self._read_job(job_id)
        if not _model_gate(job)["listed"]:
            raise TrainingJobError("not_ready", "Only completed jobs with a registered checkpoint expose a forecast model")
        directory = self._job_dir(job_id)
        paths = {"tokenizer": job["private"]["model_paths"]["tokenizer"], "predictor": str(directory / "predictor" / "best_model")}
        try:
            from .research_training import inspect_research_checkpoints
            identity = inspect_research_checkpoints(paths)
            if identity != job["private"]["trained_identity"]:
                raise ValueError("Trained checkpoint bytes changed")
            data = _read(directory / "data.json")
            verify_data(self.data_dir, directory, data)
            datasets = _model_datasets(job)
            configured = _read(Path(paths["predictor"]) / "config.json").get("timeframes", [])
            if data.get("schema_version") in (2, 3):
                if (list(validate_timeframes(configured)) != datasets["timeframes"]
                        or datasets["timeframes"] != data["timeframes"]
                        or datasets["file_ids"] != {name: data["frames"][name]["file_id"] for name in data["timeframes"]}):
                    raise ValueError("Registered timeframe configuration changed")
            elif configured:
                raise ValueError("Historical model unexpectedly enables timeframe conditioning")
            if data.get("schema_version") == 3:
                from finetune.utils.exact_resume import json_digest
                selection = _read(directory / "predictor" / "selection.json")
                if (selection != job["validation"] or json_digest(selection) != job["private"]["validation_sha256"]
                        or selection["cohort_identity"] != data["validation_cohort"]["identity"]):
                    raise ValueError("Registered validation selection changed")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise TrainingJobError("integrity", "Registered model or curated dataset integrity check failed") from exc
        return {**paths, **datasets, "checkpoint_identity": identity}


def _worker(state_dir, job_id, gpu_fd, worker_fd):
    # Descriptors are intentionally held until this process exits. No PID from
    # durable state is ever adopted, signalled or assumed to be our worker.
    os.fstat(gpu_fd)
    os.fstat(worker_fd)
    directory = Path(state_dir) / "jobs" / job_id
    job = _read(directory / "job.json")
    private, settings = job["private"], job["settings"]

    def publish(**changes):
        job.update(changes, updated_at=_now())
        atomic_json(directory / "job.json", job)

    def paused():
        return (directory / "pause").is_file()

    def progress(value):
        metrics = value["metrics"]
        train_loss = metrics.get("train_loss")
        if train_loss is None and metrics.get("train_batches"):
            train_loss = metrics["epoch_train_loss"] / metrics["train_batches"]
        current = {"epoch": value["epoch"] if value["epoch_end"] else value["epoch"] + 1,
                   "epochs": settings["epochs"], "optimizer_step": value["optimizer_step"], "total_steps": value["total_steps"],
                   "train_loss": train_loss,
                   "validation_loss": metrics.get("validation_loss", None if "forecast_selection" in metrics else value["best_validation_loss"]),
                   "validation_loss_by_timeframe": metrics.get("validation_loss_by_timeframe")}
        if "forecast_selection" in metrics:
            current["forecast_selection"] = metrics["forecast_selection"]
        checkpoint = job["checkpoint"]
        if value["checkpoint_saved"]:
            from finetune.utils.exact_resume import read_checkpoint_manifest, json_digest
            _, manifest = read_checkpoint_manifest(directory / "predictor" / "resume")
            checkpoint = {"sha256": json_digest(manifest), "step": value["optimizer_step"]}
        publish(progress=current, checkpoint=checkpoint, status="pause_requested" if paused() else "training")

    try:
        import numpy as np
        import pandas as pd
        import random
        import torch
        from finetune.utils.exact_resume import json_digest
        from finetune_csv.finetune_base_model import train_model
        from finetune_csv.preprocessing import load_csv_frame
        from .research_training import (_cuda_device, _gpu_measurement, _load_models, _local_models,
                                        forecast_research_origins)
        device = _cuda_device("cuda:0")
        paths, identity = _local_models(private["model_paths"])
        if private.get("base_identity", identity) != identity:
            raise ValueError("Pinned pretrained identity changed")
        private["base_identity"] = identity
        publish(stage="preparing", status="preparing")
        if paused() and not (directory / "data.json").is_file():
            publish(stage="cancelled", status="cancelled")
            return
        if (directory / "data.json").is_file():
            data = _read(directory / "data.json")
            verify_data(private["data_dir"], directory, data)
        else:
            data = curate_data(private["data_dir"], directory, job_id, settings, private["source_contract"])
        unified = data.get("schema_version") in (2, 3)
        price_selection = data.get("schema_version") == 3
        publish(data=_public_data(data))
        if unified:
            if data["timeframes"] != settings["timeframes"]:
                raise ValueError("Manifest timeframe selection changed")
            evaluation_frames = data["frames"]
        else:
            evaluation_frames = {settings["timeframe"]: dict(data, lookback=settings["lookback"], horizon=settings["horizon"])}
        evaluation_spec = {"data_identity": data["identity"], "frames": {
            name: {key: frame[key] for key in ("evaluation_origins", "evaluation_sample_count", "lookback", "horizon")}
            for name, frame in evaluation_frames.items()}, "seed": settings["seed"], "base_identity": identity}
        if not unified:
            # Preserve the identity of durable historical exact-resume jobs.
            evaluation_spec = {"data_identity": data["identity"], "origins": data["evaluation_origins"],
                               "sample_count": data["evaluation_sample_count"], "seed": settings["seed"],
                               "lookback": settings["lookback"], "horizon": settings["horizon"], "base_identity": identity}
        evaluation_identity = json_digest(evaluation_spec)
        if private.get("evaluation_identity", evaluation_identity) != evaluation_identity:
            raise ValueError("Held-out evaluation identity changed")
        private["evaluation_identity"] = evaluation_identity
        config = SimpleNamespace(data_path=str(directory / ("data.json" if unified else "fit.csv")),
            data_contract=None if unified else dict(data["contract"], expected_sha256=data["fit_sha256"]),
            lookback_window=settings["lookback"], predict_window=settings["horizon"], clip=5., seed=settings["seed"],
            split_mode="time", train_end_time=settings["train_end"], val_end_time=settings["validation_end"], test_end_time=None,
            train_ratio=.8, val_ratio=.2, test_ratio=0., batch_size=settings["batch_size"], num_workers=0, persistent_workers=False,
            basemodel_epochs=settings["epochs"], predictor_learning_rate=settings.get("learning_rate", 4e-5), adam_beta1=.9, adam_beta2=.95,
            adam_weight_decay=.1, adapter_rank=8 if settings["mode"] == "lora" else 0,
            adapter_alpha=8. if settings["mode"] == "lora" else 1., accumulation_steps=1, log_interval=100,
            resume_from=str(directory / "predictor" / "resume") if (directory / "predictor" / "resume" / "latest.json").is_file() else None,
            checkpoint_interval=250, stop_after_step=0)
        if unified:
            config.multitimeframe_manifest = data
            config.multitimeframe_root = str(directory)
            config.windows_per_timeframe = settings["windows_per_timeframe"]
        if price_selection:
            for name in ("max_replays_per_window", "validation_windows_per_timeframe", "validation_origins_per_timeframe",
                         "early_stopping_patience", "early_stopping_min_delta", "max_validation_regression"):
                setattr(config, name, settings[name])
            # Jobs stored before these controls existed resume with their historical defaults.
            for name in ("lr_schedule", "validation_interval_steps", "trainable_layers"):
                setattr(config, name, settings.get(name, DEFAULTS[name]))
            # Pretrained forecasts over an identical frozen cohort are reused across jobs.
            config.baseline_cache_dir = str(Path(state_dir) / "baseline-cache")
        publish(stage="training", status="training")
        torch.manual_seed(settings["seed"])
        np.random.seed(settings["seed"])
        random.seed(settings["seed"])
        with _gpu_measurement(device) as gpu:
            tokenizer, model = _load_models(paths, identity)
            if unified:
                model.configure_timeframes(settings["timeframes"])
            tokenizer, model = tokenizer.to(device), model.to(device)
            loss = train_model(model, tokenizer, device, config, str(directory / "predictor"), logging.getLogger(__name__),
                               progress_callback=progress, stop_requested=paused)
            del model, tokenizer
        publish(gpu=gpu)
        if paused():
            publish(status="paused", stage="paused", resumable=True)
            return
        selection = None
        if price_selection:
            selection = _read(directory / "predictor" / "selection.json")
            if selection["cohort_identity"] != data["validation_cohort"]["identity"]:
                raise ValueError("Validation selection cohort changed")
            private["validation_sha256"] = json_digest(selection)
            publish(validation=selection)
            if selection["status"] == "rejected":
                publish(status="rejected", stage="validation_rejected", checkpoint=None, resumable=False,
                        evaluation={"status": "not_run", "reason": "No validation-approved trained checkpoint"})
                return
            if selection["status"] != "accepted":
                raise ValueError("Unknown validation selection outcome")
        if not math.isfinite(loss):
            raise ValueError("Training did not produce a finite validation-selected checkpoint score")
        trained_paths = {"tokenizer": paths["tokenizer"], "predictor": str(directory / "predictor" / "best_model")}
        trained_paths, trained_identity = _local_models(trained_paths)
        private["trained_identity"] = trained_identity
        checkpoint = {"sha256": trained_identity["sha256"],
                      "step": selection["selected_step"] if selection else job["progress"]["optimizer_step"]}
        if selection:
            checkpoint["epoch"] = selection["selected_epoch"]
        publish(checkpoint=checkpoint, stage="evaluating", status="evaluating")
        if price_selection and not settings["evaluate_test"]:
            verify_data(private["data_dir"], directory, data)
            if _local_models(trained_paths)[1] != trained_identity or _local_models(paths)[1] != identity:
                raise ValueError("Checkpoint changed after validation")
            evaluation = {"status": "not_run", "reason": "Development run; held-out report disabled"}
            atomic_json(directory / "evaluation.json", evaluation)
            publish(status="completed", stage="completed", evaluation=evaluation, resumable=False)
            return
        verified = verify_data(private["data_dir"], directory, data)
        verified_frames = verified if unified else {settings["timeframe"]: verified}
        per_timeframe = {}
        total_origins = sum(len(frame["evaluation_origins"]) for frame in evaluation_frames.values()) * 2
        completed_origins = 0
        for name, frame_manifest in evaluation_frames.items():
            frame = load_csv_frame(verified_frames[name],
                                   dict(frame_manifest["contract"], expected_sha256=frame_manifest["sha256"]))
            origins = frame_manifest["evaluation_origins"]
            horizon = frame_manifest["horizon"]
            if not origins:
                raise ValueError("Every selected timeframe requires held-out evaluation origins")
            targets = np.array([float(frame.close.iloc[index + horizon]) for index in origins])
            reference = np.array([float(frame.close.iloc[index]) for index in origins])
            results = {}
            frame_identity = json_digest({"cohort": evaluation_identity, "timeframe": name,
                                          "origins": origins, "sha256": frame_manifest["sha256"]})

            def evaluation_progress(completed, total):
                current = dict(job["progress"], evaluation_completed=completed_origins + completed,
                               evaluation_total=total_origins, evaluation_timeframe=name)
                publish(progress=current, status="pause_requested" if paused() else "evaluating")
                if paused():
                    raise TrainingPaused()

            for label, selected in (("baseline", paths), ("trained", trained_paths)):
                publish(stage=f"evaluating_{label}")
                result = forecast_research_origins(frame, origins, horizon, selected,
                            lookback=frame_manifest["lookback"], sample_count=frame_manifest["evaluation_sample_count"],
                            seed=settings["seed"], device="cuda:0", progress_callback=evaluation_progress,
                            **({"timeframe": name} if unified else {}),
                            **({"max_context": frame_manifest["lookback"] + horizon} if price_selection else {}))
                estimates = result["predictions"]["mean_close"].to_numpy(dtype=float)
                if not np.isfinite(estimates).all():
                    raise ValueError("Held-out evaluation produced nonfinite forecasts")
                residual = estimates - targets
                results[label] = {"mae": float(np.abs(residual).mean()), "rmse": float(np.sqrt(np.square(residual).mean())),
                                  "directional_accuracy": float((np.sign(estimates-reference) == np.sign(targets-reference)).mean())}
                prefix = f"{name}-{label}" if unified else label
                result["predictions"].to_csv(directory / f"{prefix}-predictions.csv", index=False)
                np.save(directory / f"{prefix}-samples.npy", result["samples"], allow_pickle=False)
                atomic_json(directory / f"{prefix}-evaluation.json", {"identity": frame_identity if unified else evaluation_identity,
                            "metrics": results[label], "forecast_metadata": result["metadata"], "gpu": result["gpu"]})
                completed_origins += len(origins)
            low_evidence = len(origins) < 32
            per_timeframe[name] = {
                "identity": json_digest({"cohort": frame_identity, "baseline": identity, "trained": trained_identity}),
                "cohort_identity": frame_identity, "origins": origins, "origin_count": len(origins),
                "sample_count": frame_manifest["evaluation_sample_count"], "lookback": frame_manifest["lookback"],
                "horizon": horizon, **results, "mae_delta": results["trained"]["mae"] - results["baseline"]["mae"],
                "low_evidence": low_evidence,
                "limitations": ("Low evidence: fewer than 32 unique held-out origins. " if low_evidence else "")
                    + "Frozen bounded horizon-stride sample, not exhaustive coverage; samples are not independent evidence.",
            }
        evaluation = {"identity": json_digest({"cohort": evaluation_identity, "baseline": identity, "trained": trained_identity}),
                      "cohort_identity": evaluation_identity, "baseline_checkpoint_sha256": identity["sha256"],
                      "trained_checkpoint_sha256": trained_identity["sha256"], "automatic_promotion": False,
                      "target_policy": "Identical held-out terminal closes per timeframe, non-overlapping target windows",
                      "limitations": "Previously consumed 2026 holdout is report-only, never tuning evidence. One seed, uncalibrated samples; no alpha, generalization, trading or spread claims."}
        if unified:
            evaluation["per_timeframe"] = per_timeframe
            evaluation["macro"] = {label: {
                metric: float(np.mean([entry[label][metric] for entry in per_timeframe.values()]))
                for metric in ("mae", "rmse", "directional_accuracy")} for label in ("baseline", "trained")}
            evaluation["macro_policy"] = "Equal-weight arithmetic mean of per-timeframe metrics; horizons span different elapsed durations, not pooled observations."
        else:
            historical = next(iter(per_timeframe.values()))
            evaluation.update({key: historical[key] for key in ("baseline", "trained", "mae_delta", "origin_count", "sample_count")})
        verify_data(private["data_dir"], directory, data)
        if _local_models(trained_paths)[1] != trained_identity or _local_models(paths)[1] != identity:
            raise ValueError("Checkpoint changed during paired evaluation")
        atomic_json(directory / "evaluation.json", evaluation)
        publish(status="completed", stage="completed", evaluation=evaluation, resumable=False)
    except TrainingPaused:
        publish(status="paused", stage="paused", resumable=True)
    except BaseException as exc:
        # Public errors never contain private paths or dependency diagnostics.
        # Retain private exception details, never logs/environment, for repair.
        import traceback
        atomic_json(directory / "failure.json", {
            "type": type(exc).__name__, "stage": job.get("stage"),
            "message": str(exc),
            "frames": [{"file": Path(frame.filename).name, "line": frame.lineno, "function": frame.name}
                       for frame in traceback.extract_tb(exc.__traceback__)],
        })
        publish(status="failed", stage="failed", error=f"Training worker failed ({type(exc).__name__}); no model was published",
                resumable=False)
    # Inherited descriptors intentionally remain open through interpreter/CUDA
    # teardown. Only process exit releases these leases, including on failure.


def main():
    if len(sys.argv) != 6 or sys.argv[1] != "--worker" or not _ID.fullmatch(sys.argv[3]):
        raise SystemExit("This module only accepts a server-owned worker invocation")
    _worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))


if __name__ == "__main__":
    main()
