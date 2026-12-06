"""Local-checkpoint, CUDA-only research training and path forecasts.

``model_paths`` is {"tokenizer": directory, "predictor": directory}. Checkpoints
must contain config.json and model.safetensors; LoRA exports use the existing
merged inference checkpoint, not a second adapter injection at inference time.

Training accepts device (cuda:0), lookback (90), epochs (1), batch_size (8),
inner_validation_fraction (.2), predictor_learning_rate (4e-5),
tokenizer_learning_rate (2e-4), tokenizer_epochs (epochs), tokenizer_policy
('frozen', or 'full' activated only with mode='full'), adapter_rank (8 for LoRA),
adapter_alpha (rank), num_workers (0), clip (5), adam_beta1 (.9), adam_beta2
(.95), adam_weight_decay (.1), and log_interval (50). Unknown options fail.
One common configuration can serve all modes: pretrained/LoRA always freeze the
tokenizer; pretrained/full use effective adapter_rank=0 and adapter_alpha=1.
No downloads, random-initialization fallback, optimizer reimplementation, or
outer-fold model selection are permitted. The full-tokenizer policy first fits
and selects the tokenizer on the inner split, then fits the predictor with that
selected tokenizer frozen. Inner validation therefore selects both stages; it is
not an unbiased evaluation set. Calibration and outer validation remain separate.

Fold *_region_indices describe complete safe bar blocks; *_indices describe
eligible forecast origins. Training uses train_region_indices when supplied,
otherwise the conservative train_indices subset. Windows never cross the inner
fit/validation boundary. Prepared frames use UTC bar-close timestamps. Forecasts
require all six channels, including explicit zero sentinels for declared absence;
amount is never fabricated from tick volume. Resource peaks are process-local
PyTorch CUDA allocator peaks, not device-wide VRAM or nvidia-smi estimates.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import logging
import math
from pathlib import Path
import random
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from finetune.utils.exact_resume import file_digest, json_digest, state_digest
from finetune_csv.preprocessing import FEATURES, validate_data_contract
from model import Kronos, KronosPredictor, KronosTokenizer
from model.forecast import ForecastResult


_DEFAULTS = {
    "device": "cuda:0", "lookback": 90, "epochs": 1, "batch_size": 8,
    "inner_validation_fraction": .2, "predictor_learning_rate": 4e-5,
    "tokenizer_learning_rate": 2e-4, "tokenizer_policy": "frozen",
    "num_workers": 0, "clip": 5., "adam_beta1": .9, "adam_beta2": .95,
    "adam_weight_decay": .1, "log_interval": 50,
}
_PREDICTION_COLUMNS = ["origin", "target", "mean_close", "lower_close",
                       "upper_close", "probability_up", "reference_close"]


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _seed(value):
    value = _integer(value, "seed", 0)
    if value > 2**32 - 1:
        raise ValueError("seed must fit uint32")
    return value


def _cuda_device(value, *, required=True):
    try:
        device = torch.device(value)
    except (RuntimeError, TypeError) as exc:
        raise ValueError("Research execution requires an explicit CUDA device") from exc
    if device.type != "cuda":
        raise ValueError("Research execution is CUDA-only; CPU/MPS fallback is disabled")
    if required:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; research execution cannot fall back to CPU")
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError("Requested CUDA device does not exist")
        device = torch.device("cuda", index)
    return device


def _settings(training, mode):
    if not isinstance(training, dict):
        raise ValueError("training must be a mapping")
    unknown = set(training) - set(_DEFAULTS) - {"tokenizer_epochs", "adapter_rank", "adapter_alpha"}
    if unknown:
        raise ValueError(f"Unknown training options: {sorted(unknown)}")
    settings = dict(_DEFAULTS, **training)
    settings.setdefault("tokenizer_epochs", settings["epochs"])
    settings.setdefault("adapter_rank", 8 if mode == "lora" else 0)
    settings.setdefault("adapter_alpha", float(settings["adapter_rank"] or 1))
    for key in ("lookback", "epochs", "batch_size", "tokenizer_epochs", "log_interval"):
        settings[key] = _integer(settings[key], key)
    for key in ("num_workers", "adapter_rank"):
        settings[key] = _integer(settings[key], key, 0)
    for key in ("predictor_learning_rate", "tokenizer_learning_rate", "clip", "adapter_alpha"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    for key in ("inner_validation_fraction", "adam_beta1", "adam_beta2"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 < value < 1:
            raise ValueError(f"{key} must be strictly between zero and one")
    decay = settings["adam_weight_decay"]
    if isinstance(decay, bool) or not isinstance(decay, (float, int)) or not math.isfinite(decay) or decay < 0:
        raise ValueError("adam_weight_decay must be finite and nonnegative")
    if settings["tokenizer_policy"] not in ("frozen", "full"):
        raise ValueError("tokenizer_policy must be frozen or full")
    if mode != "full":
        settings["tokenizer_policy"] = "frozen"
    if mode == "lora":
        if settings["adapter_rank"] == 0:
            raise ValueError("lora mode requires a positive adapter_rank")
    else:
        settings["adapter_rank"] = 0
        settings["adapter_alpha"] = 1.
    _cuda_device(settings["device"], required=False)
    return settings


def _checkpoint(path, label):
    if not isinstance(path, (str, Path)) or not str(path).strip() or not Path(path).is_dir():
        raise ValueError(f"{label} must be an existing local checkpoint directory; downloads are disabled")
    directory = Path(path).resolve()
    names = ["config.json", "model.safetensors"]
    for name in names:
        if not (directory / name).is_file():
            raise ValueError(f"Local {label} checkpoint lacks {name}")
    adapter_names = ["adapter.safetensors", "adapter_lineage.json"]
    present = [(directory / name).is_file() for name in adapter_names]
    if any(present) and not all(present):
        raise ValueError("LoRA checkpoint requires both adapter weights and lineage")
    if all(present):
        names.extend(adapter_names)
    before = {name: (directory / name).stat() for name in names}
    identity = {"files": {name: file_digest(directory / name) for name in names}}
    for name in names:
        after = (directory / name).stat()
        if any(getattr(before[name], field) != getattr(after, field)
               for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")):
            raise ValueError("Checkpoint file changed while hashing")
    identity["sha256"] = json_digest(identity["files"])
    return str(directory), identity


def _local_models(model_paths):
    if not isinstance(model_paths, dict):
        raise ValueError("model_paths must declare local tokenizer and predictor directories")
    paths, identities = {}, {}
    for key in ("tokenizer", "predictor"):
        paths[key], identities[key] = _checkpoint(model_paths.get(key), key)
    identities["sha256"] = json_digest(identities)
    return paths, identities


def inspect_research_checkpoints(model_paths):
    """Hash required local checkpoint files without loading weights or CUDA."""
    return _local_models(model_paths)[1]


def _load_models(paths, identity):
    # local_files_only prevents the Hub mixin's fallback resolution from networking.
    tokenizer = KronosTokenizer.from_pretrained(paths["tokenizer"], local_files_only=True, strict=True)
    predictor = Kronos.from_pretrained(paths["predictor"], local_files_only=True, strict=True)
    _, after = _local_models(paths)
    if after != identity:
        raise ValueError("Checkpoint bytes changed while loading")
    lineage_path = Path(paths["predictor"]) / "adapter_lineage.json"
    if lineage_path.is_file():
        lineage = json.loads(lineage_path.read_text())
        if (lineage.get("kind") != "lora"
                or lineage.get("adapter_file_sha256") != identity["predictor"]["files"]["adapter.safetensors"]
                or lineage.get("merged_state_sha256") != state_digest(predictor)):
            raise ValueError("LoRA merged checkpoint does not match adapter lineage")
        if getattr(predictor, "timeframes", ()) and lineage.get("conditioning") != predictor.conditioning_identity:
            raise ValueError("LoRA conditioning config does not match adapter lineage")
    return tokenizer, predictor


def _timestamps(frame):
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique or "timestamps" not in frame:
        raise ValueError("Prepared frame must have unique columns and timestamps")
    if not frame.index.equals(pd.RangeIndex(len(frame))):
        raise ValueError("Prepared frame must use RangeIndex")
    stamps = pd.DatetimeIndex(frame["timestamps"])
    if (stamps.tz is None or str(stamps.tz) != "UTC" or stamps.hasnans
            or not stamps.is_unique or not stamps.is_monotonic_increasing):
        raise ValueError("Prepared timestamps must be strictly increasing UTC bar closes")
    return stamps


def _indices(values, size, label, *, nonempty=False):
    try:
        indices = [_integer(value, label, 0) for value in values]
    except TypeError as exc:
        raise ValueError(f"{label} must be a sequence of row positions") from exc
    if (nonempty and not indices) or indices != sorted(set(indices)) or any(i >= size for i in indices):
        raise ValueError(f"{label} must contain ordered unique in-range positions")
    return indices


def _training_partition(frame, contract, fold, settings, horizon, *, optimized):
    stamps = _timestamps(frame)
    validate_data_contract(contract)
    if contract["timezone"] != "UTC" or contract["bar_timestamp"] != "close":
        raise ValueError("Use the derived UTC bar-close contract, not original feed timestamps")
    chosen_key = "train_region_indices" if "train_region_indices" in fold else "train_indices"
    indices = _indices(fold.get(chosen_key, []), len(frame), chosen_key, nonempty=True)
    if indices != list(range(indices[0], indices[-1] + 1)):
        raise ValueError("Training rows must be contiguous; excluded rows cannot be stitched into windows")
    for region in ("calibration", "validation", "holdout"):
        for key in (region + "_indices", region + "_region_indices"):
            other = _indices(fold.get(key, []), len(frame), key)
            if set(indices).intersection(other) or (other and indices[-1] >= other[0]):
                raise ValueError(f"Training overlaps or follows {region}; outer data cannot enter fitting")
    if "train_region_indices" in fold:
        origins = _indices(fold.get("train_indices", []), len(frame), "train_indices")
        if not set(origins).issubset(indices):
            raise ValueError("Training origins escape train_region_indices")
    selected = frame.iloc[indices].copy()
    missing = set(FEATURES[:4]) - set(selected.columns)
    if missing:
        raise ValueError(f"Missing OHLC features: {sorted(missing)}")
    for feature in FEATURES[4:]:
        if contract[feature] == "absent":
            if feature in selected and not (selected[feature] == 0).all():
                raise ValueError(f"Absent {feature} must contain only explicit zero sentinels")
        elif feature not in selected:
            raise ValueError(f"Observed {feature} is missing")
    columns = ["timestamps", *FEATURES[:4], *[f for f in FEATURES[4:] if contract[f] != "absent"]]
    # The existing loader creates absent sentinels and rejects physically present
    # absent columns; serialize only actual observations, never context/factors.
    selected = selected[columns]
    split = len(indices) - max(1, math.ceil(len(indices) * settings["inner_validation_fraction"]))
    fit, validation = indices[:split], indices[split:]
    if optimized:
        window = settings["lookback"] + horizon + 1
        if len(fit) < window or len(validation) < window:
            raise ValueError(f"Each train-only inner partition needs at least {window} rows")
        if len(fit) - window + 1 < settings["batch_size"]:
            raise ValueError("Inner fitting partition has no complete training batch")
    manifest = {
        "source_indices_key": chosen_key, "train_region_indices": indices,
        "inner_fit_indices": fit if optimized else [],
        "inner_validation_indices": validation if optimized else [],
        "train_start": stamps[indices[0]].isoformat(), "train_end": stamps[indices[-1]].isoformat(),
        "outer_data_used_for_training": False,
        "inner_split_policy": "disjoint chronological complete windows; no boundary-crossing context or targets",
    }
    return selected, manifest


def _trainer_config(csv_path, contract, fold_manifest, frame, settings, horizon, seed):
    stamps = _timestamps(frame)
    return SimpleNamespace(
        data_path=str(csv_path), data_contract=contract, lookback_window=settings["lookback"],
        predict_window=horizon, clip=settings["clip"], seed=seed, split_mode="time",
        train_end_time=stamps[fold_manifest["inner_fit_indices"][-1]].isoformat(),
        val_end_time=stamps[fold_manifest["inner_validation_indices"][-1]].isoformat(),
        test_end_time=None, train_ratio=.8, val_ratio=.2, test_ratio=0., boundary_context=False,
        batch_size=settings["batch_size"], num_workers=settings["num_workers"], persistent_workers=False,
        basemodel_epochs=settings["epochs"], tokenizer_epochs=settings["tokenizer_epochs"],
        predictor_learning_rate=settings["predictor_learning_rate"],
        tokenizer_learning_rate=settings["tokenizer_learning_rate"],
        adam_beta1=settings["adam_beta1"], adam_beta2=settings["adam_beta2"],
        adam_weight_decay=settings["adam_weight_decay"], adapter_rank=settings["adapter_rank"],
        adapter_alpha=settings["adapter_alpha"], accumulation_steps=1,
        log_interval=settings["log_interval"], resume_from=None, checkpoint_interval=0, stop_after_step=0,
    )


def plan_training_partition(frame, fold, variant, training):
    """Preflight inner windows without loading models, writing files, or CUDA.

    The prepared frame must carry its derived contract in attrs['data_contract'].
    Returns the exact split manifest used by training, plus effective settings,
    minimum_rows_per_inner_partition and minimum_fit_rows (one complete batch).
    """
    mode = variant.get("mode")
    if mode not in ("pretrained", "lora", "full"):
        raise ValueError("variant.mode must be pretrained, lora, or full")
    _seed(variant.get("seed"))
    horizon = _integer(variant.get("horizon"), "horizon")
    settings = _settings(training, mode)
    _, partition = _training_partition(
        frame, frame.attrs.get("data_contract"), fold, settings, horizon,
        optimized=mode != "pretrained",
    )
    window = settings["lookback"] + horizon + 1
    return dict(partition, settings=settings, minimum_rows_per_inner_partition=window,
                minimum_fit_rows=window + settings["batch_size"] - 1)


@contextmanager
def _gpu_measurement(device):
    with torch.cuda.device(device):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        result = {"device": str(device), "device_name": torch.cuda.get_device_name(device),
                  "torch": str(torch.__version__), "cuda": torch.version.cuda,
                  "measured": True, "scope": "process PyTorch CUDA allocator; includes pre-existing allocations"}
        try:
            yield result
        finally:
            torch.cuda.synchronize(device)
            result.update(elapsed_seconds=time.perf_counter() - started,
                          peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
                          peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)))


def run_research_training(frame, contract, fold, variant, model_paths, training, output_dir):
    """Fit one fold/seed/mode using existing CSV trainers, never outer labels.

    Pretrained validates and binds local bytes without loading/optimizing models.
    Its GPU values are null, not zero-valued pretend measurements. The returned
    model_paths can be passed directly to forecast_research_origins. run_identity
    binds the seed even when pretrained checkpoint_identity is unchanged.
    """
    mode = variant.get("mode")
    if mode not in ("pretrained", "lora", "full"):
        raise ValueError("variant.mode must be pretrained, lora, or full")
    seed, horizon = _seed(variant.get("seed")), _integer(variant.get("horizon"), "horizon")
    settings = _settings(training, mode)
    optimized = mode != "pretrained"
    device = _cuda_device(settings["device"], required=optimized)
    paths, identity = _local_models(model_paths)
    selected, split = _training_partition(frame, contract, fold, settings, horizon, optimized=optimized)
    csv_bytes = selected.to_csv(index=False).encode()
    manifest = dict(split, variant=dict(variant), fold=fold.get("fold"), settings=settings,
                    source_checkpoint_identity=identity, data_contract=dict(contract),
                    train_csv_sha256=hashlib.sha256(csv_bytes).hexdigest(), optimized=optimized,
                    tokenizer_policy=settings["tokenizer_policy"], best_validation_loss=None,
                    requested_tokenizer_policy=training.get("tokenizer_policy", "frozen"),
                    tokenizer_best_validation_loss=None)
    manifest["run_identity"] = json_digest(manifest)
    if not optimized:
        manifest["optimization_skipped"] = "pretrained baseline: no optimizer or model-selection step executed"
        gpu = {"device": str(device), "torch": str(torch.__version__), "cuda": torch.version.cuda,
               "measured": False, "elapsed_seconds": None, "peak_allocated_bytes": None,
               "peak_reserved_bytes": None, "reason": "pretrained mode performs no GPU operation"}
    else:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            raise ValueError("Research training owns one CUDA process; active distributed groups are unsupported")
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        run_dir = root / manifest["run_identity"]
        run_dir.mkdir(exist_ok=False)
        from finetune_csv.finetune_base_model import train_model
        from finetune_csv.finetune_tokenizer import train_tokenizer
        logger = logging.getLogger(__name__)
        with tempfile.TemporaryDirectory(prefix="research-data-", dir=run_dir) as temp:
            csv_path = Path(temp) / "train-only.csv"
            csv_path.write_bytes(csv_bytes)
            config = _trainer_config(csv_path, contract, split, frame, settings, horizon, seed)
            with _gpu_measurement(device) as gpu:
                torch.manual_seed(seed)
                np.random.seed(seed)
                random.seed(seed)
                tokenizer, predictor = _load_models(paths, identity)
                tokenizer = tokenizer.to(device)
                if settings["tokenizer_policy"] == "full":
                    tokenizer_dir = run_dir / "tokenizer"
                    loss = float(train_tokenizer(tokenizer, device, config, str(tokenizer_dir), logger))
                    if not math.isfinite(loss):
                        raise ValueError("Tokenizer training produced no finite best inner-validation loss")
                    manifest["tokenizer_best_validation_loss"] = loss
                    paths["tokenizer"] = str(tokenizer_dir / "best_model")
                    del tokenizer
                    tokenizer = KronosTokenizer.from_pretrained(paths["tokenizer"], local_files_only=True, strict=True).to(device)
                predictor = predictor.to(device)
                predictor_dir = run_dir / "predictor"
                loss = float(train_model(predictor, tokenizer, device, config, str(predictor_dir), logger))
                if not math.isfinite(loss):
                    raise ValueError("Predictor training produced no finite best inner-validation loss")
                manifest["best_validation_loss"] = loss
                paths["predictor"] = str(predictor_dir / "best_model")
                # train_model exports LoRA as a merged ordinary Kronos checkpoint.
                del predictor, tokenizer
        paths, identity = _local_models(paths)
    manifest["checkpoint_identity"] = identity
    return {"tokenizer_path": paths["tokenizer"], "predictor_path": paths["predictor"],
            "model_paths": paths, "checkpoint_identity": identity, "gpu": gpu,
            "training_manifest": manifest}


def _origin_positions(stamps, origins, lookback, horizon):
    values = list(origins)
    if not values:
        raise ValueError("At least one forecast origin is required")
    positions = []
    for origin in values:
        if isinstance(origin, (int, np.integer)) and not isinstance(origin, bool):
            position = int(origin)
        else:
            if isinstance(origin, (bool, float, np.floating)):
                raise ValueError("Origins must be integer positions or exact timezone-aware timestamps")
            stamp = pd.Timestamp(origin)
            if stamp.tzinfo is None:
                raise ValueError("Forecast origins must have an explicit timezone")
            position = stamps.get_indexer([stamp.tz_convert("UTC")])[0]
        if position < lookback - 1 or position + horizon >= len(stamps):
            raise ValueError("Origin lacks complete past lookback or future calendar horizon")
        positions.append(int(position))
    if positions != sorted(set(positions)):
        raise ValueError("Forecast origins must be ordered and unique")
    return positions


def forecast_research_origins(frame, origins, horizon, model_paths, *, lookback, sample_count, seed, device="cuda:0", progress_callback=None, timeframe=None, max_context=None):
    """Forecast terminal-close samples from past-only windows using ForecastResult.

    Interval columns are uncalibrated empirical 5%/95% sample quantiles. Per-origin
    seed = (seed + row position) modulo 2**32, independent of request batching.
    Returned metadata preserves the canonical raw/repaired-path provenance. Only
    future timestamps (not future prices, volume, or context) enter prediction.
    An explicit max_context retains additional generated history for schema3;
    omitted values preserve the historical rolling-lookback forecast policy.
    """
    device = _cuda_device(device)
    horizon, lookback = _integer(horizon, "horizon"), _integer(lookback, "lookback")
    context_size = lookback if max_context is None else _integer(max_context, "max_context")
    if max_context is not None and not lookback <= context_size <= 512:
        raise ValueError("max_context must retain the lookback and not exceed 512")
    sample_count, seed = _integer(sample_count, "sample_count"), _seed(seed)
    stamps = _timestamps(frame)
    if any(feature not in frame for feature in FEATURES):
        raise ValueError("Forecast requires all six channels; declare absent volume/amount with explicit zero sentinels")
    contract = frame.attrs.get("data_contract")
    if contract is not None:
        validate_data_contract(contract)
        if contract["timezone"] != "UTC" or contract["bar_timestamp"] != "close":
            raise ValueError("Forecast requires the derived UTC bar-close contract")
    positions = _origin_positions(stamps, origins, lookback, horizon)
    paths, identity = _local_models(model_paths)
    rows, samples, provenance = [], [], []
    with _gpu_measurement(device) as gpu:
        tokenizer, model = _load_models(paths, identity)
        conditioned = bool(getattr(model, "timeframes", ()))
        if timeframe is not None:
            from model.timeframes import timeframe_id
            timeframe_id(timeframe)
        prediction_options = {"timeframe": timeframe} if conditioned else {}
        predictor = KronosPredictor(model, tokenizer, device=str(device), max_context=context_size)
        for position in positions:
            start = position - lookback + 1
            history = frame.iloc[start:position + 1][FEATURES]
            if contract is not None:
                for feature in FEATURES[4:]:
                    if contract[feature] == "absent" and not (history[feature] == 0).all():
                        raise ValueError(f"Absent {feature} must contain only explicit zero sentinels")
            future = stamps[position + 1:position + horizon + 1]
            result = predictor.forecast(
                history, stamps[start:position + 1], future, horizon,
                sample_count=sample_count, seed=(seed + position) % 2**32, verbose=False,
                provenance={"research": True, "checkpoint_identity": identity,
                            "data_contract": frame.attrs.get("data_contract", {}),
                            "timeframe": timeframe,
                            "future_inputs": "timestamps_only"},
                **prediction_options,
            )
            if not isinstance(result, ForecastResult) or result.raw_paths.shape != (1, sample_count, horizon, 6):
                raise TypeError("KronosPredictor must return canonical ForecastResult paths")
            terminal = result.repaired_paths[0, :, -1, 3].astype(np.float64)
            reference = float(history["close"].iloc[-1])
            lower, upper = np.quantile(terminal, [.05, .95])
            rows.append({"origin": stamps[position], "target": future[-1],
                         "mean_close": float(terminal.mean()), "lower_close": float(lower),
                         "upper_close": float(upper), "probability_up": float((terminal > reference).mean()),
                         "reference_close": reference})
            samples.append(terminal)
            provenance.append(result.metadata)
            if progress_callback is not None:
                progress_callback(len(rows), len(positions))
        del predictor, tokenizer, model
    metadata = {"checkpoint_identity": identity, "seed": seed, "origin_indices": positions,
                "lookback": lookback, "max_context": context_size, "horizon": horizon, "sample_count": sample_count,
                "timeframe": timeframe, "timeframe_conditioned": conditioned,
                "interval": {"quantiles": [.05, .95], "calibrated": False},
                "seed_policy": "(seed + origin row position) modulo 2**32",
                "future_inputs": "timestamps_only", "forecast_results": provenance,
                "path_policy": "ForecastResult per-path OHLC/nonnegative projection; terminal closes unchanged"}
    metadata["forecast_identity"] = json_digest(metadata)
    return {"predictions": pd.DataFrame(rows, columns=_PREDICTION_COLUMNS),
            "samples": np.stack(samples), "metadata": metadata, "gpu": gpu}
