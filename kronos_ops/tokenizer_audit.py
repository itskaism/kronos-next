"""Reproducible tokenizer reconstruction diagnostics on declared historical windows."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import torch

from .config_hash import hash_mapping
from .data_contract import parse_research_timestamps
from model.forecast import COLUMNS
from model.kronos import enforce_ohlc_invariants, forecast_workspace_bytes, FORECAST_WORKSPACE_BOUND
from model.kronos import KronosPredictor
from .checkpoint_pairing import require_pair


def _array_hash(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


def _invalid_rows(values):
    return ((values[..., 1] < np.maximum(values[..., 0], values[..., 3]))
            | (values[..., 2] > np.minimum(values[..., 0], values[..., 3]))
            | (values[..., 1] < values[..., 2]) | (values[..., 4:] < 0).any(axis=-1))


def audit_tokenizer(predictor, windows, timestamps, *, provenance, absent_channels=(), batch_size=8):
    """Audit ``[windows, history, 6]`` raw OHLCVA values using a predictor in temporary eval mode.

    Every timestamp sequence describes a historical window ending at its origin.
    Caller provenance should identify the source and split, and state whether the
    values are synthetic. Metrics describe only the supplied windows; repeated or
    overlapping rows are not independent observations.
    """
    if not isinstance(predictor, KronosPredictor):
        raise ValueError("audit_tokenizer requires a KronosPredictor")
    require_pair(predictor.model, predictor.tokenizer)
    raw = np.asarray(windows, dtype=float)
    if (raw.ndim != 3 or raw.shape[-1] != len(COLUMNS) or not raw.shape[0] or not raw.shape[1]
            or raw.size > 2_000_000 or raw.shape[0] > 256 or not np.isfinite(raw).all()):
        raise ValueError("windows require finite nonempty [B,L,6], B<=256 and <=2,000,000 values")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 32:
        raise ValueError("batch_size must be an integer in [1,32]")
    if not isinstance(provenance, dict) or not isinstance(provenance.get("synthetic"), bool):
        raise ValueError("provenance must explicitly declare synthetic as a boolean")
    declared = json.loads(json.dumps(provenance, allow_nan=False))
    absent = tuple(absent_channels)
    if len(set(absent)) != len(absent) or any(name not in ("volume", "amount") for name in absent):
        raise ValueError("absent_channels may declare volume and/or amount once")
    for name in absent:
        if np.any(raw[..., COLUMNS.index(name)] != 0):
            raise ValueError("declared absent channels require explicit zero sentinels")
    if len(timestamps) != raw.shape[0]:
        raise ValueError("timestamps must contain one sequence per window")
    clocks = []
    for values in timestamps:
        clock = parse_research_timestamps(values)
        if len(clock) != raw.shape[1] or not clock.is_unique or not clock.is_monotonic_increasing:
            raise ValueError("each timestamp sequence must be increasing, unique and match its window")
        clocks.append(clock)
    supplied_hash = _array_hash(raw)
    consumed = raw[:, -predictor.max_context:]
    clocks = [clock[-consumed.shape[1]:] for clock in clocks]
    count, history, _ = consumed.shape
    if forecast_workspace_bytes(predictor.model, predictor.tokenizer, batch=min(batch_size, count),
                                sample_count=1, max_context=predictor.max_context,
                                history=history) > FORECAST_WORKSPACE_BOUND:
        raise ValueError("audit batch exceeds estimated workspace bound; lower batch_size")
    # Forecasting normalizes a deep-copied DataFrame in column-major layout.
    # NumPy reductions can round differently for row-major audit arrays.
    normalized_windows = [predictor._normalize_history(np.asfortranarray(window)) for window in raw]
    _, mean, std, normalized, clipped = (np.stack(parts) for parts in zip(*normalized_windows))
    mean, std = mean[:, None, :], std[:, None, :]
    reconstructed = []
    token_parts = [[], []]
    training_modes = [(module, module.training)
                      for root in (predictor.tokenizer, predictor.model) for module in root.modules()]
    try:
        predictor.tokenizer.eval()
        predictor.model.eval()
        with torch.inference_mode():
            for start in range(0, count, batch_size):
                inputs = torch.from_numpy(clipped[start:start + batch_size]).to(predictor.device)
                tokens = predictor.tokenizer.encode(inputs, half=True)
                decoded = predictor.tokenizer.decode(tokens, half=True).float().cpu().numpy()
                reconstructed.append(decoded)
                for index in range(2):
                    token_parts[index].append(tokens[index].cpu().numpy())
    finally:
        for module, training in training_modes:
            module.training = training
    reconstruction = np.concatenate(reconstructed)
    if reconstruction.shape != clipped.shape or not np.isfinite(reconstruction).all():
        raise ValueError("tokenizer returned invalid reconstruction")
    decoded_raw = reconstruction.astype(float) * (std.astype(float) + 1e-5) + mean.astype(float)
    repaired = enforce_ohlc_invariants(decoded_raw)
    channels = {}
    for index, name in enumerate(COLUMNS):
        errors = (reconstruction[..., index].astype(float) - clipped[..., index],
                  decoded_raw[..., index] - consumed[..., index])
        channels[name] = {
            "observed": name not in absent,
            "normalized_mae": float(np.abs(errors[0]).mean()),
            "normalized_rmse": float(np.sqrt(np.square(errors[0]).mean())),
            "raw_mae": float(np.abs(errors[1]).mean()),
            "raw_rmse": float(np.sqrt(np.square(errors[1]).mean())),
            "clipped_fraction": float((np.abs(normalized[..., index]) > predictor.clip).mean()),
            "repair_changed_fraction": float((repaired[..., index] != decoded_raw[..., index]).mean()),
        }
    usage = {}
    vocabulary_bits = (predictor.tokenizer.s1_bits, predictor.tokenizer.s2_bits)
    for index, name in enumerate(("s1", "s2")):
        tokens = np.concatenate(token_parts[index]).ravel()
        ids, frequencies = np.unique(tokens, return_counts=True)
        probabilities = frequencies / len(tokens)
        usage[name] = {"observed_tokens": len(tokens), "unique_tokens": len(ids),
                       "vocabulary_size": 2 ** vocabulary_bits[index],
                       "empirical_entropy_nats": float(-(probabilities * np.log(probabilities)).sum()),
                       "counts": {str(int(key)): int(value) for key, value in zip(ids, frequencies)}}
    payload = {
        "schema_version": 1, "kind": "tokenizer_reconstruction_audit", "windows": count,
        "supplied_history": raw.shape[1], "consumed_history": history,
        "columns": list(COLUMNS), "absent_channels": list(absent), "channels": channels,
        "ohlcv_invalid_fraction_before_repair": float(_invalid_rows(decoded_raw).mean()),
        "ohlcv_invalid_fraction_after_repair": float(_invalid_rows(repaired).mean()),
        "token_usage": usage, "supplied_values_hash": supplied_hash,
        "consumed_values_hash": _array_hash(consumed),
        "context_timestamps": [[stamp.isoformat() for stamp in clock] for clock in clocks],
        "checkpoint_identity": {"model": predictor._checkpoint_identity(predictor.model),
                                "tokenizer": predictor._checkpoint_identity(predictor.tokenizer)}, "batch_size": batch_size,
        "normalization": {"kind": "per_window_historical", "dtype": "float32", "ddof": 0,
                          "epsilon": 1e-5, "clip": predictor.clip}, "declared_provenance": declared,
        "limitations": ["Reconstruction quality does not establish forecasting skill.",
                        "Overlapping window rows are counted repeatedly; no independence claim.",
                        "Metrics on absent channels describe sentinels, not observed market data."],
    }
    # No NaN/Infinity may escape as a supposedly reproducible JSON artifact.
    json.dumps(payload, allow_nan=False)
    return {**payload, "audit_hash": hash_mapping(payload)}
