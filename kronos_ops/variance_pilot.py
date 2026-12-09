"""Fixed-budget, retrospective residual-variance pilot; no model promotion."""
from __future__ import annotations

import numpy as np
import torch

from .residual_volatility import ResidualVolatilityModel, qlike_loss
from .variance_windows import build_variance_windows, chronological_masks, log_har_forecast


def _positive(array, shape):
    values = np.asarray(array, dtype=np.float64)
    if values.shape != shape or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("variance arrays must be aligned, finite and positive")
    return values


def score_variance_candidates(origins, label_ends, actual, candidates):
    """Model-neutral exact-origin comparison, retaining every paired loss.

    Candidate records provide origin, label_end and forecast arrays in that
    order. Missing or reordered forecasts fail rather than narrowing a cohort.
    Scores are descriptive; use paired_evidence per horizon for intervals.
    """
    origins, ends = np.asarray(origins), np.asarray(label_ends)
    if (origins.ndim != 1 or origins.dtype.kind != "i" or not len(origins)
            or np.any(origins[1:] <= origins[:-1]) or ends.ndim != 2
            or ends.dtype.kind != "i" or ends.shape[0] != len(origins)
            or ends.shape[1] == 0 or (ends <= origins[:, None]).any()
            or (np.diff(ends, axis=1) <= 0).any()):
        raise ValueError("invalid ordered origins and horizon label ends")
    actual = _positive(actual, ends.shape)
    if not isinstance(candidates, dict) or not 2 <= len(candidates) <= 32:
        raise ValueError("supply 2..32 named candidate forecasts")
    report = {}
    for name, row in candidates.items():
        if (not isinstance(name, str) or not name or not isinstance(row, dict)
                or set(row) != {"origin", "label_end", "forecast"}):
            raise ValueError("invalid candidate record")
        if (np.asarray(row["origin"]).dtype.kind != "i" or np.asarray(row["label_end"]).dtype.kind != "i"
                or not np.array_equal(origins, row["origin"]) or not np.array_equal(ends, row["label_end"])):
            raise ValueError("candidate cohort mismatch")
        f = _positive(row["forecast"], actual.shape)
        with np.errstate(over="ignore", invalid="ignore"):
            delta = np.log(actual) - np.log(f)
            qlike = np.expm1(delta) - delta
            squared = np.square(actual - f)
        qmean, mse = qlike.mean(axis=0), squared.mean(axis=0)
        if not np.isfinite(qmean).all() or not np.isfinite(mse).all():
            raise ValueError("nonfinite variance loss")
        report[name] = {"forecast": f.tolist(), "qlike": qlike.tolist(),
                        "mean_qlike": qmean.tolist(), "mse": mse.tolist()}
    return report


def _neural(train, target, anchor_train, test, anchor_test, *, seed, steps, kind, device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = ResidualVolatilityModel(1, 22, target.shape[1], patch=2, width=16, heads=2, layers=1)
    if kind == "random_frozen":
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.head.parameters():
            parameter.requires_grad_(True)
    model = model.to(device)
    x = torch.as_tensor(train[:, :, None], dtype=torch.float32, device=device)
    z = torch.as_tensor(test[:, :, None], dtype=torch.float32, device=device)
    a = torch.as_tensor(anchor_train, dtype=torch.float64, device=device)
    b = torch.as_tensor(anchor_test, dtype=torch.float64, device=device)
    rng = np.random.default_rng(seed)
    if kind == "shuffled":
        # Shuffle log residuals, not absolute variances, to retain the anchor.
        residual = np.log(target) - np.log(anchor_train)
        target = anchor_train * np.exp(residual[np.random.default_rng(seed + 1).permutation(len(train))])
    y = torch.as_tensor(target, dtype=torch.float64, device=device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.001)
    for _ in range(steps):
        ix = torch.as_tensor(rng.integers(0, len(train), size=min(32, len(train))), device=device)
        optimizer.zero_grad(set_to_none=True)
        result = model(x[ix], torch.ones_like(x[ix], dtype=torch.bool), a[ix])
        qlike_loss(y[ix], result).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        prediction = torch.cat([model(z[i:i + 64], torch.ones_like(z[i:i + 64], dtype=torch.bool), b[i:i + 64])
                                for i in range(0, len(z), 64)])
    return prediction.cpu().numpy(), sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_variance_pilot(data, *, baseline_end, train_end, test_end, score_as_of,
                       horizons=(1, 5, 22), seed=651, steps=100, device="cpu"):
    """Compare frozen-anchor residual models with strong refitted controls.

    Fit anchor HAR on early delivered labels only. Fit residual arms on later
    delivered labels, then test after train_end. Also refit plain HAR/WLS on
    all available training rows. No tuning or selection on the test outcomes.
    This is a single-instrument complete-case diagnostic, not pooled training
    or an independent prospective test. The user supplies a registered cohort.
    """
    if any(type(t) is not int for t in (baseline_end, train_end, test_end, score_as_of)) or not baseline_end < train_end < test_end <= score_as_of:
        raise ValueError("require ordered integer baseline/train/test/scoring cutoffs")
    if type(seed) is not int or not 0 <= seed < 2**32 - 1 or type(steps) is not int or not 1 <= steps <= 2000:
        raise ValueError("seed or fixed update budget outside bounds")
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("device must be cpu or available cuda; no fallback")
    w = build_variance_windows(data["close_at"], data["available_at"], data["decision_at"],
                               data["variance"], horizons=horizons)
    h, actual = w["history"], w["actual"]
    all_train, test = chronological_masks(w, train_end=train_end, test_end=test_end, score_as_of=score_as_of)
    early, _ = chronological_masks(w, train_end=baseline_end, test_end=train_end, score_as_of=train_end)
    residual = all_train & (w["origin"] > baseline_end)
    if min(early.sum(), residual.sum(), test.sum()) < 32:
        raise ValueError("require at least 32 early, residual-training and test origins")
    anchor_train = log_har_forecast(h[early], actual[early], h[residual])
    anchor_test = log_har_forecast(h[early], actual[early], h[test])
    # Scale only with the residual training partition. Each session's log RV
    # is a continuous feature; no synthetic candles or checkpoint are used.
    raw = np.log(h[residual])
    mean, scale = float(raw.mean()), max(float(raw.std()), 1e-6)
    x, z = (raw - mean) / scale, (np.log(h[test]) - mean) / scale
    # Fixed ridge on trailing log-RV features, with unpenalized intercept.
    def design(v):
        return np.column_stack([np.ones(len(v)), v[:, -1], v[:, -5:].mean(axis=1), v.mean(axis=1)])
    d = design(x)
    coef = np.linalg.solve(d.T @ d + np.diag([0., 1., 1., 1.]),
                           d.T @ (np.log(actual[residual]) - np.log(anchor_train)))
    trailing = h[all_train].mean(axis=1)
    weights = trailing.min() / trailing  # fixed inverse trailing variance WLS rule
    pred = {"persistence_rv": np.repeat(h[test, -1, None], len(horizons), axis=1),
            "har_anchor": anchor_test,
            "har_refit_ols": log_har_forecast(h[all_train], actual[all_train], h[test]),
            "har_refit_wls": log_har_forecast(h[all_train], actual[all_train], h[test], weights=weights),
            "technical_residual": anchor_test * np.exp(np.clip(design(z) @ coef, -2., 2.))}
    parameters = {}
    for kind in ("random_frozen", "continuous", "shuffled"):
        pred[kind], parameters[kind] = _neural(x, actual[residual], anchor_train, z, anchor_test,
                                               seed=seed, steps=steps, kind=kind, device=device)
    origins, ends = w["origin"][test], w["label_end"][test]
    report = score_variance_candidates(origins, ends, actual[test], {
        name: {"origin": origins, "label_end": ends, "forecast": value} for name, value in pred.items()})
    longest = horizons[-1]
    close, decision = np.asarray(data["close_at"]), np.asarray(data["decision_at"])
    planned = decision[21:len(close) - longest]
    planned = planned[(planned > train_end) & (close[21 + longest:] <= test_end)]
    return {"schema_version": 1, "manifest": data["manifest"], "target_unit": data["target_unit"],
            "horizons": list(horizons), "cutoffs": [baseline_end, train_end, test_end, score_as_of],
            "seed": seed, "steps_per_neural_arm": steps, "trainable_parameters": parameters,
            "model_config": {"patch": 2, "width": 16, "heads": 2, "layers": 1, "max_log_ratio": 2.,
                             "optimizer": "AdamW", "lr": .001, "batch_cap": 32, "gradient_clip": 1.},
            "partition_origins": {"anchor": w["origin"][early].tolist(), "residual": w["origin"][residual].tolist(),
                                  "refit": w["origin"][all_train].tolist()},
            "planned_test_origins": planned.tolist(),
            "unscored_test_origins": np.setdiff1d(planned, origins).tolist(),
            "runtime": {"torch": str(torch.__version__), "numpy": np.__version__, "device": device},
            "counts": {"anchor": int(early.sum()), "residual": int(residual.sum()), "refit": int(all_train.sum()),
                       "test": int(test.sum()), **w["excluded"]},
            "origin": origins.tolist(), "label_end": ends.tolist(), "actual": actual[test].tolist(),
            "scores": report, "selection_claim": False, "promotion_authorized": False}
