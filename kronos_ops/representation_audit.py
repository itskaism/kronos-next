"""Frozen Kronos representations, train-only linear probes and descriptive E1 gates."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from model.forecast import COLUMNS
from model.kronos import KronosPredictor, calc_time_stamps, enforce_ohlc_invariants
from .checkpoint_pairing import require_pair
from .data_contract import parse_research_timestamps
from .paired_evidence import make_block_bootstrap_plan, paired_bootstrap_compare


def _matrix(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected a finite nonempty [samples, features] matrix")
    return x


def effective_rank(matrix):
    """Entropy rank of the centered covariance spectrum, excluding numerical zeros."""
    x = _matrix(matrix)
    n, d = x.shape
    # Subtract an observed row first so even a repeated decimal has exactly zero variance.
    centered = x - x[0]
    centered -= centered.mean(axis=0)
    gram = centered @ centered.T if d > n else centered.T @ centered
    eigenvalues = np.linalg.eigvalsh(gram / n)
    positive = eigenvalues[eigenvalues > 1e-12 * eigenvalues[-1]]
    rank = pc1 = 0.0
    if positive.size:
        p = positive / positive.sum()
        rank, pc1 = float(np.exp(-p @ np.log(p))), float(p[-1])
    return {"effective_rank": rank, "pc1_share": pc1, "dim": d, "samples": n}


def _usage(tokens):
    _, counts = np.unique(tokens, return_counts=True)
    p = counts / tokens.size
    entropy = float(-p @ np.log(p))
    return {"observed_tokens": tokens.size, "unique_tokens": len(counts), "entropy_nats": entropy,
            "perplexity": float(np.exp(entropy)), "top_10_mass": float(np.sort(counts)[-10:].sum() / tokens.size)}


def _invalid_ohlc(x):
    invalid = (x[..., 1] < np.maximum(x[..., 0], x[..., 3])) | (x[..., 2] > np.minimum(x[..., 0], x[..., 3]))
    return float(invalid.mean())


def _stamps(timestamps, length, history, mode):
    clocks = []
    for values in timestamps:
        clock = parse_research_timestamps(values)
        if len(clock) != length or not clock.is_unique or not clock.is_monotonic_increasing:
            raise ValueError("timestamps must increase strictly and match each window")
        clocks.append(clock[-history:])
    if mode == "none":
        return None
    # The calendar transform is row-wise. Flatten once instead of building a DataFrame per origin.
    clock = clocks[0].append(clocks[1:])
    if mode == "shifted_13w":
        clock = clock + pd.Timedelta(weeks=13)
    return calc_time_stamps(clock).to_numpy(dtype=np.float32).reshape(len(clocks), history, 5)


@torch.no_grad()
def extract_kronos_representations(predictor, windows, timestamps, *, absent_channels=(), batch_size=16,
                                   stamp_mode="real"):
    """Return last-position features and full token/reconstruction paths for the consumed history."""
    if not isinstance(predictor, KronosPredictor):
        raise ValueError("expected a KronosPredictor")
    model, tokenizer = predictor.model, predictor.tokenizer
    require_pair(model, tokenizer)
    raw = np.asarray(windows, dtype=float)
    if raw.ndim != 3 or raw.shape[-1] != 6 or not raw.size or not np.isfinite(raw).all():
        raise ValueError("windows require finite nonempty [B,L,6]")
    if stamp_mode not in ("real", "none", "shifted_13w"):
        raise ValueError("invalid stamp_mode")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if len(timestamps) != len(raw):
        raise ValueError("expected one timestamp sequence per window")
    absent = tuple(absent_channels)
    if len(set(absent)) != len(absent) or any(name not in ("volume", "amount") for name in absent):
        raise ValueError("absent_channels may declare volume and/or amount once")
    if any(np.any(raw[..., COLUMNS.index(name)] != 0) for name in absent):
        raise ValueError("absent channels require zero sentinels")
    n, length, _ = raw.shape
    history = min(length, predictor.max_context)
    stamps = _stamps(timestamps, length, history, stamp_mode)
    stages = {}
    s1, s2 = (np.empty((n, history), dtype=np.int64) for _ in range(2))
    decoded = np.empty((n, history, 6))
    clipped_count = 0
    modes = [(module, module.training) for root in (tokenizer, model) for module in root.modules()]
    try:
        model.eval()
        tokenizer.eval()
        for start in range(0, n, batch_size):
            rows = slice(start, start + batch_size)
            histories = [predictor._normalize_history(np.asfortranarray(w)) for w in raw[rows]]
            _, means, stds, normalized, clipped = zip(*histories)
            clipped_count += sum(np.count_nonzero(np.abs(w) > predictor.clip) for w in normalized)
            x = torch.from_numpy(np.stack(clipped)).to(predictor.device)
            enc = tokenizer.embed(x)
            for layer in tokenizer.encoder:
                enc = layer(enc)
            z = tokenizer.quant_embed(enc)
            _, bits, ids = tokenizer.tokenizer(z, half=True, collect_metrics=False)
            stamp = None if stamps is None else torch.from_numpy(stamps[rows]).to(predictor.device)
            initial = model.embedding(ids)
            if stamp is not None:
                initial = initial + model.time_emb(stamp)
            _, context, layers = model.decode_s1(*ids, stamp, output_hidden_states=True)
            vectors = {"continuous_ohlc": x, "quant_embed_raw": z,
                       "pre_sign_l2": F.normalize(z, dim=-1) if tokenizer.tokenizer.bsq.l2_norm else z,
                       "post_sign_bits": bits, "initial_embedding": initial,
                       **{f"block_{i}": layer for i, layer in enumerate(layers)}, "final_context": context}
            for name, vector in vectors.items():
                if start == 0:
                    stages[name] = np.empty((n, vector.shape[-1]))
                stages[name][rows] = vector[:, -1].cpu().numpy()
            s1[rows], s2[rows] = (token.cpu().numpy() for token in ids)
            decoded[rows] = tokenizer.decode(ids, half=True).cpu().numpy()
            decoded[rows] *= np.asarray(stds, dtype=float)[:, None] + 1e-5
            decoded[rows] += np.asarray(means)[:, None]
    finally:
        for module, training in modes:
            module.training = training
    if not np.isfinite(decoded).all() or not all(np.isfinite(x).all() for x in stages.values()):
        raise ValueError("nonfinite frozen representation or reconstruction")
    repaired = enforce_ohlc_invariants(decoded)
    joint = s1 | (s2 << tokenizer.s1_bits)
    stats = {"s1": _usage(s1), "s2": _usage(s2), "joint": _usage(joint),
             "bit_positive_rate": [float(((joint >> i) & 1).mean()) for i in range(tokenizer.codebook_dim)],
             "clipped_count": int(clipped_count), "clipped_share": float(clipped_count / decoded.size),
             "invalid_ohlc_share_before_repair": _invalid_ohlc(decoded),
             "invalid_ohlc_share_after_repair": _invalid_ohlc(repaired)}
    return {"stages": stages, "s1_ids": s1, "s2_ids": s2, "codebook": stats,
            "decoded_windows": decoded, "repaired_windows": repaired, "raw_last_ohlc": raw[:, -1, :4],
            "decoded_last_ohlc": decoded[:, -1, :4], "repaired_last_ohlc": repaired[:, -1, :4]}


def _ranks(x):
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts + 1) / 2)[inverse]


def reconstruction_diagnostics(raw_windows, decoded_windows, train_mask):
    """Compare one closing move per origin. Undefined ratios or correlations are JSON null."""
    raw, decoded = (np.asarray(a, dtype=float) for a in (raw_windows, decoded_windows))
    train = np.asarray(train_mask)
    if (raw.ndim != 3 or raw.shape != decoded.shape or raw.shape[1] < 2 or raw.shape[2] < 4
            or train.dtype.kind != "b" or train.shape != (len(raw),) or not train.any()):
        raise ValueError("expected matching [B,L>=2,C>=4] windows and a boolean mask with training rows")
    raw, decoded = raw[:, -2:, :4], decoded[:, -2:, :4]
    if not np.isfinite(raw).all() or not np.isfinite(decoded).all() or (raw <= 0).any():
        raise ValueError("expected finite prices and strictly positive raw OHLC")
    actual = np.log(raw[:, 1, 3] / raw[:, 0, 3])
    threshold = np.quantile(np.abs(actual[train]), .90)
    tail = np.abs(actual) >= threshold
    valid = (decoded[:, 1] > 0).all(axis=1) & (decoded[:, 0, 3] > 0)
    x = actual[valid]
    y = np.log(decoded[valid, 1, 3] / decoded[valid, 0, 3])
    actual_range = np.log(raw[valid, 1, 1] / raw[valid, 1, 2])
    decoded_range = np.log(decoded[valid, 1, 1] / decoded[valid, 1, 2])
    rho = None
    if x.size > 1 and np.ptp(x) > 0 and np.ptp(y) > 0:
        rho = float(np.corrcoef(_ranks(x), _ranks(y))[0, 1])
    return {"origins": len(raw), "nonpositive_decoded_rows": int((~valid).sum()),
            "log_range_mae": float(np.abs(decoded_range - actual_range).mean()) if x.size else None,
            "squared_return_energy_ratio": float((y @ y) / (x @ x)) if x @ x else None,
            "return_spearman": rho, "train_q90": float(threshold), "tail_count": int(tail.sum()),
            "top_decile_abs_move_recall": float(np.count_nonzero(tail[valid] & (np.abs(y) >= threshold)) / tail.sum())}


def _standardize(train, val, test):
    matrices = tuple(_matrix(x) for x in (train, val, test))
    if len({x.shape[1] for x in matrices}) != 1:
        raise ValueError("feature widths differ across partitions")
    mean, std = matrices[0].mean(axis=0), matrices[0].std(axis=0).clip(min=1e-6)
    return tuple((x - mean) / std for x in matrices)


def _sigmoid(z):
    return np.exp(-np.logaddexp(0., -z))


def _logistic(x, y, penalty):
    if y.min() == y.max():
        raise ValueError("logistic regression requires both classes in training")
    w = np.zeros(x.shape[1])
    for iteration in range(1, 51):
        p = _sigmoid(x @ w)
        gradient = x.T @ (p - y) + penalty * w
        hessian = (x.T * (p * (1. - p))) @ x
        hessian.flat[::len(w) + 1] += penalty
        step = np.linalg.solve(hessian, gradient)
        w -= step
        if np.max(np.abs(step)) < 1e-9:
            return w, iteration
    raise ValueError("logistic probe did not converge in 50 iterations")


def _score(y, predicted, kind):
    if kind == "downside_event":
        predicted = _sigmoid(predicted)
        p = predicted.clip(1e-6, 1. - 1e-6)
        losses = {"brier": (y - predicted) ** 2, "log_loss": -y * np.log(p) - (1 - y) * np.log1p(-p)}
    elif kind == "log_variance":
        predicted = predicted.clip(-30., 30.)
        error = y - predicted
        losses = {"qlike": np.expm1(error) - error, "log_mse": error ** 2}
    else:
        error = y - predicted
        losses = {"mae": np.abs(error), "mse": error ** 2}
    if not all(np.isfinite(v).all() for v in losses.values()):
        raise ValueError("probe loss exceeds finite range")
    return {"predictions": predicted, "losses": losses,
            "mean_losses": {name: float(v.mean()) for name, v in losses.items()}}


class ProbeDesign:
    """Reuse one training-only standardization and PCA across all four target fits."""

    def __init__(self, X_train, X_val, X_test, *, base_train, base_val, base_test, max_pca_dim=16):
        if isinstance(max_pca_dim, bool) or not isinstance(max_pca_dim, int) or max_pca_dim < 1:
            raise ValueError("max_pca_dim must be a positive integer")
        features = _standardize(base_train, base_val, base_test)
        self.pca_ratio = None
        if X_train is None:
            if X_val is not None or X_test is not None:
                raise ValueError("omit all three representations for a baseline probe")
        else:
            stage = _standardize(X_train, X_val, X_test)
            if stage[0].shape[1] > max_pca_dim:
                _, singular, vt = np.linalg.svd(stage[0], full_matrices=False)
                energy = singular ** 2
                self.pca_ratio = float(energy[:max_pca_dim].sum() / energy.sum()) if energy.sum() else 0.
                stage = tuple(x @ vt[:max_pca_dim].T for x in stage)
            features = tuple(np.column_stack((b, x)) for b, x in zip(features, stage))
        self.design = tuple(np.column_stack((np.ones(len(x)), x)) for x in features)

    def fit_eval(self, y_train, y_val, y_test, *, target_kind, ridge_lambda=10.0):
        if target_kind not in ("log_variance", "log_range", "log_return", "downside_event"):
            raise ValueError("invalid target_kind")
        if not np.isfinite(ridge_lambda) or ridge_lambda <= 0:
            raise ValueError("ridge_lambda must be finite and positive")
        labels = tuple(np.asarray(y, dtype=float) for y in (y_train, y_val, y_test))
        for x, y in zip(self.design, labels):
            if y.shape != (len(x),) or not np.isfinite(y).all():
                raise ValueError("target vectors must be finite and match features")
            if target_kind == "downside_event" and not np.isin(y, [0, 1]).all():
                raise ValueError("downside_event requires binary labels")
        x, val, test = self.design
        penalty = np.full(x.shape[1], ridge_lambda, dtype=float)
        penalty[0] = 0.
        if target_kind == "downside_event":
            weights, iterations = _logistic(x, labels[0], penalty)
        else:
            gram = x.T @ x
            gram.flat[::len(gram) + 1] += penalty
            weights, iterations = np.linalg.solve(gram, x.T @ labels[0]), 1
        return {"weights": weights, "iterations": iterations, "pca_explained_variance_ratio": self.pca_ratio,
                "val": _score(labels[1], val @ weights, target_kind),
                "test": _score(labels[2], test @ weights, target_kind)}


def fit_eval_linear_probe(X_train, y_train, X_val, y_val, X_test, y_test, *, base_train, base_val, base_test,
                          target_kind, max_pca_dim=16, ridge_lambda=10.0):
    """Fit one ridge or logistic probe. Pass three None representations for HAR alone."""
    design = ProbeDesign(X_train, X_val, X_test, base_train=base_train, base_val=base_val,
                         base_test=base_test, max_pca_dim=max_pca_dim)
    return design.fit_eval(y_train, y_val, y_test, target_kind=target_kind, ridge_lambda=ridge_lambda)


def evaluate_mechanism_gates(stage_results, *, origins, label_ends, block_length=8, resamples=2000, seed=651):
    """Compare two domains on common within-domain draws. Only block outputs enter selection.

    Each domain has ``har`` and ``pairs[pair][stage]`` records with ``val`` and ``audit``
    QLIKE vectors, plus ``effective_rank`` for blocks. Clocks are indexed by domain and split.
    """
    order = ("mini", "small", "base")
    domains = tuple(stage_results)
    if len(domains) != 2:
        raise ValueError("mechanism gates require two domains")
    pairs = set(stage_results[domains[0]]["pairs"])
    if not pairs or not pairs <= set(order) or pairs != set(stage_results[domains[1]]["pairs"]):
        raise ValueError("both domains must have the same released pairs")
    plans, har = {}, {}
    for domain, result in stage_results.items():
        plans[domain] = {split: make_block_bootstrap_plan(origins[domain][split], label_ends[domain][split],
                         block_length=block_length, resamples=resamples, seed=seed) for split in ("val", "audit")}
        values = np.asarray(result["har"]["val"], dtype=float)
        if (values.shape != (plans[domain]["val"]["rows"],) or not np.isfinite(values).all()
                or (values < 0).any() or values.mean() <= 0):
            raise ValueError("validation HAR QLIKE must have a positive finite mean and aligned origins")
        har[domain] = values.mean()
    reports, candidates = {}, []
    for pair in sorted(pairs, key=order.index):
        stages = {d: stage_results[d]["pairs"][pair] for d in domains}
        blocks = [k for k in stages[domains[0]] if k.startswith("block_")]
        blocks = [f"block_{i}" for i in range(len(blocks))]
        if not blocks or any(set(blocks) != {k for k in s if k.startswith("block_")} for s in stages.values()):
            raise ValueError("domains must have identical consecutive transformer blocks")
        bsq, layer_stats = {}, {}
        for domain, stage in stages.items():
            bsq[domain] = {}
            for split, plan in plans[domain].items():
                losses = {name: stage[name][split] for name in ("pre_sign_l2", "post_sign_bits")}
                compared = paired_bootstrap_compare(losses, plan, baseline="post_sign_bits")
                pre, post = (compared["reports"][name] for name in losses)
                passed = (pre["mean_loss"] <= .98 * post["mean_loss"] and pre["difference_interval"][1] < 0)
                bsq[domain][split] = {"passed": passed, "comparison": compared}
            means, ranks = {}, {}
            for block in blocks:
                loss = np.asarray(stage[block]["val"], dtype=float)
                rank = float(stage[block]["effective_rank"])
                if (loss.shape != (plans[domain]["val"]["rows"],) or not np.isfinite(loss).all()
                        or (loss < 0).any() or not np.isfinite(rank) or rank < 0):
                    raise ValueError("invalid validation block loss or training rank")
                means[block], ranks[block] = float(loss.mean()), rank
            peak = max((ranks[b] for b in blocks[:-1]), default=0.)
            last = blocks[-1]
            layer_stats[domain] = {"peak_earlier_rank": peak, "last_rank": ranks[last],
                                   "rank_drop": 1. - ranks[last] / peak if peak else None,
                                   "val_qlike": means, "better_earlier_blocks": [b for b in blocks[:-1]
                                   if means[last] > 0 and means[b] <= .98 * means[last]]}
        common = [b for b in blocks[:-1] if all(b in s["better_earlier_blocks"] for s in layer_stats.values())]
        collapse = bool(common) and all(s["rank_drop"] is not None and s["rank_drop"] >= .5
                                        for s in layer_stats.values())
        reports[pair] = {"bsq_bottleneck": all(s["passed"] for d in bsq.values() for s in d.values()),
                         "bsq": bsq, "layer_collapse": collapse, "layers": layer_stats,
                         "common_better_earlier_blocks": common}
        for index, block in enumerate(blocks):
            relative = np.mean([layer_stats[d]["val_qlike"][block] / har[d] for d in domains])
            candidates.append((float(relative), order.index(pair), index))
    score, pair_index, layer_index = min(candidates)
    return {"pairs": reports, "winner": {"pair_name": order[pair_index], "layer_name": f"block_{layer_index}",
            "mean_val_qlike_relative_to_har": score}, "selection_claim": False, "promotion_authorized": False}
