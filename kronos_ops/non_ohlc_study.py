"""Joint E4 inference and audit ledger for next-session risk and perpetual returns."""
from __future__ import annotations

from hashlib import sha256
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .fx_evidence import _integer, holm_bonferroni
from .non_ohlc_alpha import evaluate_alpha_gate, run_e4_alpha
from .non_ohlc_panel import (
    ALPHA_FEATURE_NAMES, CRYPTO_MICRO_FEATURES, GOLD_MICRO_FEATURES, validate_no_future_leakage,
)
from .non_ohlc_risk import evaluate_risk_gate, run_e4_risk


def _code_hashes():
    root = Path(__file__).resolve().parent
    modules = ("non_ohlc_study", "non_ohlc_panel", "non_ohlc_risk", "non_ohlc_alpha", "intraday_rv_panel",
               "intraday_rv_baselines", "intraday_rv_evidence", "fx_evidence", "residual_volatility",
               "paired_evidence", "data_contract", "asset_metadata", "config_hash", "local_io")
    return {f"kronos_ops/{m}.py": sha256((root / f"{m}.py").read_bytes()).hexdigest() for m in modules}


def _json_safe(value):
    if isinstance(value, dict):
        return {"|".join(k) if isinstance(k, tuple) else str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite E4 statistic")
    return value


def _joint_evidence(risk, alpha):
    risk_p, alpha_p = risk["primary_raw_pvalues"], alpha["primary_raw_pvalues"]
    if risk_p.keys() & alpha_p.keys():
        raise ValueError("duplicate E4 primary contrast")
    raw = {**risk_p, **alpha_p}
    holm = holm_bonferroni(raw, alpha=0.05) if raw else {}
    risk_final = evaluate_risk_gate(risk, adjusted_pvalues=holm)
    risk_final["standalone_decision"] = risk["decision"]
    alpha_final = evaluate_alpha_gate(alpha, adjusted_pvalues=holm)
    alpha["standalone_decision"] = alpha.pop("gate")["decision"]
    alpha.update(alpha_final)
    return {"global_raw_pvalues": raw, "global_holm": holm, "risk": risk_final, "alpha": alpha}


def _ledger(panel, risk, alpha):
    arrays = {}
    for domain, data in risk["domains"].items():
        forecasts = data.pop("forecasts", {})
        if forecasts:
            prefix = f"risk/{domain}/"
            rows = panel["risk"][domain]["splits"]["audit"]
            fields = ("instrument", "origin_date", "origin_close", "label_end", "target_rv", "a22", "target_jump_ratio")
            arrays.update({prefix + k: rows[k] for k in fields})
            arrays.update({prefix + "forecasts/" + k: v for k, v in forecasts.items()})
    returns = alpha.pop("daily_returns")
    if returns:
        cohort = panel["alpha"]
        audit = cohort["split_indices"]["audit"]
        arrays["alpha/instruments"] = np.asarray(cohort["instruments"])
        for key in ("dates", "decision_at", "fill_at", "next_fill_at"):
            arrays["alpha/" + key] = cohort[key][audit]
        arrays.update({"alpha/returns/" + k: v for k, v in returns.items()})
        arrays.update({"alpha/weights/" + k: v for k, v in alpha.pop("target_weights").items()})
    return arrays


class _BudgetExpired(Exception):
    pass


def run_non_ohlc_study(panel, *, device="cpu", steps=192, batch_size=256, max_seconds=600.0,
                       bootstrap_resamples=10000, mcs_resamples=5000, shuffle_permutations=999, seed=651):
    """Return a joint receipt and audit arrays, withholding both tracks' scores on timeout."""
    start = perf_counter()
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("requested device unavailable")
    steps = _integer(steps, 1, "steps")
    batch_size = _integer(batch_size, 1, "batch_size")
    if steps > 2000 or batch_size > 256:
        raise ValueError("E4 supports at most 2000 steps and 256 samples per batch")
    if type(max_seconds) not in (int, float) or not math.isfinite(max_seconds) or max_seconds < 0:
        raise ValueError("max_seconds must be finite and nonnegative")
    bootstrap_resamples = _integer(bootstrap_resamples, 2, "bootstrap_resamples")
    mcs_resamples = _integer(mcs_resamples, 2, "mcs_resamples")
    shuffle_permutations = _integer(shuffle_permutations, 1, "shuffle_permutations")
    seed = _integer(seed, 0, "seed")
    deadline = start + max_seconds
    settings = {"device": device, "steps": steps, "batch_size": batch_size,
                "bootstrap_resamples": bootstrap_resamples, "seed": seed}
    protocol = {"id": "E4", **settings, "max_seconds": max_seconds, "mcs_resamples": mcs_resamples,
                "shuffle_permutations": shuffle_permutations, "global_holm_alpha": 0.05,
                "risk_splits": {d: c["split_bounds"] for d, c in panel["risk"].items()},
                "alpha_splits": panel["alpha"]["split_bounds"], "instruments": panel["alpha"]["instruments"],
                "gold_micro": GOLD_MICRO_FEATURES, "crypto_micro": CRYPTO_MICRO_FEATURES,
                "alpha_features": ALPHA_FEATURE_NAMES}
    timings = {}
    report = {"protocol": protocol, "selection_claim": False, "promotion_authorized": False,
              "code_sha256": _code_hashes(), "manifest_sha256": panel.get("manifest_sha256"),
              "sources": panel.get("sources", {}), "timings": timings}
    mark = perf_counter()

    def checkpoint(stage):
        nonlocal mark
        now = perf_counter()
        timings[stage] = now - mark
        mark = now
        if now >= deadline:
            raise _BudgetExpired

    try:
        leakage_ok = validate_no_future_leakage(panel)
    except ValueError as error:
        leakage_ok = False
        report["leakage_error"] = str(error)
    report["leakage_checks_passed"] = leakage_ok
    try:
        checkpoint("leakage_checks")
        risk = run_e4_risk(panel["risk"], **settings, mcs_resamples=mcs_resamples, leakage_checks_passed=leakage_ok)
        checkpoint("risk")
        alpha = run_e4_alpha(panel["alpha"], **settings, shuffle_permutations=shuffle_permutations,
                             leakage_checks_passed=leakage_ok)
        checkpoint("alpha")
        alpha["coverage"] = panel["alpha"]["coverage"]
        arrays = _ledger(panel, risk, alpha)
        evidence = _joint_evidence(risk, alpha)
        checkpoint("joint_evidence")
    except _BudgetExpired:
        return _json_safe({**report, "status": "INCOMPLETE", "reason": "time budget exceeded",
                           "elapsed_seconds": mark - start}), {}
    return _json_safe({**report, **evidence, "status": "COMPLETE", "elapsed_seconds": mark - start}), arrays
