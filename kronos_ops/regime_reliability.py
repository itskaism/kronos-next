"""Causal volatility-regime interval calibration, fallback, and paired scoring.

Combines train-only two-state volatility filtering (`regime_filter`), separate
chronological quantile-interval expansion (`quantile_reliability`), and paired
moving-block bootstrap evidence (`paired_evidence`). Outputs are descriptive
research diagnostics, not finite-sample coverage guarantees, model-selection
claims, or trading promotion authority.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import re
from types import MappingProxyType

import numpy as np
import pandas as pd

from .paired_evidence import make_block_bootstrap_plan, paired_bootstrap_compare
from .quantile_reliability import (
    IntervalExpansion,
    apply_interval_expansion,
    fit_interval_expansion,
    interval_scores,
    select_research_interval,
)
from .regime_filter import (
    VolatilityRegime,
    filter_volatility_regime,
    fit_volatility_regime,
)


def _check_identity(scope: str, model_sha: str) -> None:
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError("scope must identify the fixed target and horizon")
    if not isinstance(model_sha, str) or re.fullmatch(r"[0-9a-f]{64}", model_sha) is None:
        raise ValueError("model_sha must bind the predictor and preprocessing identity")


def _check_unit_open(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0.0 < float(value) < 1.0
    ):
        raise ValueError(f"{name} must be finite and in (0, 1)")
    return float(value)


def _check_positive_int(value: int, name: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}")
    return value


def _validate_session_grid(
    session_close_at,
    session_available_at,
    session_variance,
    session_decision_at=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    close = np.asarray(session_close_at)
    available = np.asarray(session_available_at)
    variance = np.asarray(session_variance, dtype=np.float64)
    if (
        close.ndim != 1
        or not 1 <= len(close) <= 100_000
        or close.shape != available.shape
        or close.shape != variance.shape
        or close.dtype.kind != "i"
        or available.dtype.kind != "i"
        or (close[1:] <= close[:-1]).any()
    ):
        raise ValueError("require ordered signed integer session clocks and aligned variance")
    seen = ~np.isnan(variance)
    if not np.isfinite(variance[seen]).all() or (variance[seen] <= 0).any() or (available[seen] < close[seen]).any():
        raise ValueError("observed variance must be positive, finite and delivered after close")
    if session_decision_at is None:
        decision = close.copy()
    else:
        decision = np.asarray(session_decision_at)
        if (
            decision.shape != close.shape
            or decision.dtype.kind != "i"
            or (decision < close).any()
            or (decision[:-1] >= close[1:]).any()
        ):
            raise ValueError("session_decision_at must be signed integers between session close and next close")
    return close, available, decision, variance


def _validate_intervals(lower, upper, name: str = "interval") -> tuple[np.ndarray, np.ndarray]:
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if (
        lo.ndim != 1
        or not 1 <= len(lo) <= 100_000
        or lo.shape != hi.shape
        or not np.isfinite(lo).all()
        or not np.isfinite(hi).all()
        or (lo > hi).any()
    ):
        raise ValueError(f"{name} endpoints must be 1D, aligned, finite and ordered")
    return lo, hi


def _validate_bool_flag(values, expected_len: int, name: str) -> np.ndarray:
    if values is None:
        return np.ones(expected_len, dtype=bool)
    arr = np.asarray(values)
    if arr.ndim != 1 or len(arr) != expected_len or arr.dtype != np.bool_:
        raise ValueError(f"{name} must be a 1D boolean array aligned with test origins")
    return arr


def _map_causal_sessions(filtered_decisions: np.ndarray, origins: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(filtered_decisions, origins, side="right") - 1
    if (idx < 0).any():
        raise ValueError("origin precedes the first causal post-train session")
    return idx


def _summarize_group(covered: np.ndarray, width: np.ndarray, score: np.ndarray) -> dict:
    rows = int(len(score))
    if rows == 0:
        return {"rows": 0, "coverage": None, "mean_width": None, "interval_score": None}
    return {
        "rows": rows,
        "coverage": float(covered.mean()),
        "mean_width": float(width.mean()),
        "interval_score": float(score.mean()),
    }


def _summarize_arm(scores: dict[str, np.ndarray], regimes: np.ndarray) -> dict:
    low = regimes == 0
    high = regimes == 1
    return {
        "overall": _summarize_group(scores["covered"], scores["width"], scores["score"]),
        "by_regime": {
            "low": _summarize_group(scores["covered"][low], scores["width"][low], scores["score"][low]),
            "high": _summarize_group(scores["covered"][high], scores["width"][high], scores["score"][high]),
        },
    }


@dataclass(frozen=True)
class RegimeCalibration:
    scope: str
    model_sha: str
    train_cutoff: int
    calibration_cutoff: int
    alpha: float
    high_prob_threshold: float
    min_regime_rows: int
    regime_model: VolatilityRegime
    global_expansion: IntervalExpansion
    regime_expansions: Mapping[int, IntervalExpansion]
    regime_fallback_to_global: tuple[bool, bool]
    calibration_regime_counts: tuple[int, int]

    def __post_init__(self) -> None:
        _check_identity(self.scope, self.model_sha)
        _check_unit_open(self.alpha, "alpha")
        _check_unit_open(self.high_prob_threshold, "high_prob_threshold")
        _check_positive_int(self.min_regime_rows, "min_regime_rows", minimum=1)
        if type(self.train_cutoff) is not int or type(self.calibration_cutoff) is not int:
            raise ValueError("train_cutoff and calibration_cutoff must be UTC epoch seconds")
        if self.train_cutoff >= self.calibration_cutoff:
            raise ValueError("train_cutoff must precede calibration_cutoff")
        if not isinstance(self.regime_model, VolatilityRegime) or self.regime_model.cutoff != self.train_cutoff:
            raise ValueError("regime_model must be a VolatilityRegime fitted at train_cutoff")
        expected = (self.scope, self.model_sha, self.calibration_cutoff, self.alpha)
        if not isinstance(self.global_expansion, IntervalExpansion):
            raise ValueError("global_expansion must be an IntervalExpansion")
        if (
            self.global_expansion.scope,
            self.global_expansion.model_sha,
            self.global_expansion.cutoff,
            self.global_expansion.alpha,
        ) != expected:
            raise ValueError("global_expansion identity or level mismatch")
        if not isinstance(self.regime_expansions, Mapping) or set(self.regime_expansions.keys()) != {0, 1}:
            raise ValueError("regime_expansions must map regimes 0 and 1 to IntervalExpansion")
        for key in (0, 1):
            exp = self.regime_expansions[key]
            if not isinstance(exp, IntervalExpansion):
                raise ValueError("regime_expansions values must be IntervalExpansion instances")
            if (exp.scope, exp.model_sha, exp.cutoff, exp.alpha) != expected:
                raise ValueError(f"regime {key} expansion identity or level mismatch")
        if (
            not isinstance(self.regime_fallback_to_global, tuple)
            or len(self.regime_fallback_to_global) != 2
            or not all(type(flag) is bool for flag in self.regime_fallback_to_global)
        ):
            raise ValueError("regime_fallback_to_global must be a pair of booleans")
        if (
            not isinstance(self.calibration_regime_counts, tuple)
            or len(self.calibration_regime_counts) != 2
            or not all(type(count) is int and count >= 0 for count in self.calibration_regime_counts)
            or sum(self.calibration_regime_counts) != self.global_expansion.rows
        ):
            raise ValueError("calibration_regime_counts must be nonnegative ints summing to global rows")


def paired_block_difference(
    origin,
    label_end,
    candidate_loss,
    baseline_loss,
    *,
    block_length: int | None = 8,
    bootstrap_draws: int = 1000,
    seed: int = 0,
    interval_level: float = 0.95,
) -> dict:
    """Paired moving-block bootstrap difference (candidate - baseline) on UTC epoch clocks."""
    o = np.asarray(origin)
    e = np.asarray(label_end)
    if o.ndim != 1 or o.shape != e.shape or o.dtype.kind != "i" or e.dtype.kind != "i":
        raise ValueError("origin and label_end must be aligned 1D signed integer epoch seconds")
    origins_ts = pd.to_datetime(o, unit="s", utc=True)
    ends_ts = pd.to_datetime(e, unit="s", utc=True)
    plan = make_block_bootstrap_plan(
        origins_ts,
        ends_ts,
        resamples=bootstrap_draws,
        seed=seed,
        block_length=block_length,
    )
    compared = paired_bootstrap_compare(
        {"baseline": baseline_loss, "candidate": candidate_loss},
        plan,
        baseline="baseline",
        interval_level=interval_level,
    )
    report = compared["reports"]["candidate"]
    return {
        "plan_hash": plan["plan_hash"],
        "comparison_hash": compared["comparison_hash"],
        "block_length": plan["block_length"],
        "resamples": plan["resamples"],
        "seed": plan["seed"],
        "interval_level": compared["interval_level"],
        "candidate_mean_loss": report["mean_loss"],
        "baseline_mean_loss": compared["reports"]["baseline"]["mean_loss"],
        "difference_vs_baseline": report["difference_vs_baseline"],
        "difference_interval": report["difference_interval"],
        "draw_means_hash": report["draw_means_hash"],
        "multiplicity_adjusted": False,
        "selection_claim": False,
    }


def fit_regime_interval_calibration(
    session_close_at,
    session_available_at,
    session_variance,
    lower,
    upper,
    actual,
    origin,
    label_end,
    label_ready,
    *,
    train_cutoff: int,
    calibration_cutoff: int,
    scope: str,
    model_sha: str,
    alpha: float = 0.1,
    high_prob_threshold: float = 0.5,
    min_regime_rows: int = 10,
    session_decision_at=None,
) -> RegimeCalibration:
    """Fit train-only volatility regime and causal per-regime conformal interval expansions.

    Step 1 fits `VolatilityRegime` strictly on delivered sessions at or before `train_cutoff`.
    Step 2 filters forward causally on post-train sessions whose decision clock is at or before
    `calibration_cutoff`. Late sessions (`available_at > decision_at`) advance transitions only.
    Step 3 maps each delivered calibration origin to the latest causal session `decision_at <= origin`.
    Step 4 fits a global expansion and regime-specific expansions where sample count and conformal
    rank permit; sparse regimes explicitly fall back to `global_expansion`.
    """
    _check_identity(scope, model_sha)
    alpha = _check_unit_open(alpha, "alpha")
    high_prob_threshold = _check_unit_open(high_prob_threshold, "high_prob_threshold")
    min_regime_rows = _check_positive_int(min_regime_rows, "min_regime_rows", minimum=1)
    if type(train_cutoff) is not int or type(calibration_cutoff) is not int:
        raise ValueError("train_cutoff and calibration_cutoff must be UTC epoch seconds")
    if train_cutoff >= calibration_cutoff:
        raise ValueError("train_cutoff must precede calibration_cutoff")

    sc, sa, sd, sv = _validate_session_grid(
        session_close_at,
        session_available_at,
        session_variance,
        session_decision_at=session_decision_at,
    )
    train_mask = sc <= train_cutoff
    if not train_mask.any():
        raise ValueError("no training sessions at or before train_cutoff")
    regime_model = fit_volatility_regime(
        sc[train_mask],
        sa[train_mask],
        sv[train_mask],
        cutoff=train_cutoff,
    )

    cal_session_mask = (sc > train_cutoff) & (sd <= calibration_cutoff)
    if not cal_session_mask.any():
        raise ValueError("no post-train causal sessions available up to calibration_cutoff")
    filtered = filter_volatility_regime(
        regime_model,
        sc[cal_session_mask],
        sa[cal_session_mask],
        sd[cal_session_mask],
        sv[cal_session_mask],
    )

    lo, hi = _validate_intervals(lower, upper, name="calibration interval")
    y = np.asarray(actual, dtype=np.float64)
    o = np.asarray(origin)
    e = np.asarray(label_end)
    r = np.asarray(label_ready)

    global_expansion = fit_interval_expansion(
        lo,
        hi,
        y,
        o,
        e,
        r,
        train_cutoff=train_cutoff,
        calibration_cutoff=calibration_cutoff,
        scope=scope,
        model_sha=model_sha,
        alpha=alpha,
    )

    session_idx = _map_causal_sessions(filtered["origin"], o)
    p_high = filtered["probabilities"][session_idx, 1]
    cal_regimes = (p_high >= high_prob_threshold).astype(np.int64)

    expansions: dict[int, IntervalExpansion] = {}
    fallbacks: list[bool] = []
    counts: list[int] = []
    for regime in (0, 1):
        mask = cal_regimes == regime
        n_rows = int(mask.sum())
        counts.append(n_rows)
        rank = math.ceil((n_rows + 1) * (1.0 - alpha))
        if n_rows >= min_regime_rows and rank <= n_rows:
            expansions[regime] = fit_interval_expansion(
                lo[mask],
                hi[mask],
                y[mask],
                o[mask],
                e[mask],
                r[mask],
                train_cutoff=train_cutoff,
                calibration_cutoff=calibration_cutoff,
                scope=scope,
                model_sha=model_sha,
                alpha=alpha,
            )
            fallbacks.append(False)
        else:
            expansions[regime] = global_expansion
            fallbacks.append(True)

    return RegimeCalibration(
        scope=scope,
        model_sha=model_sha,
        train_cutoff=train_cutoff,
        calibration_cutoff=calibration_cutoff,
        alpha=alpha,
        high_prob_threshold=high_prob_threshold,
        min_regime_rows=min_regime_rows,
        regime_model=regime_model,
        global_expansion=global_expansion,
        regime_expansions=MappingProxyType(expansions),
        regime_fallback_to_global=(fallbacks[0], fallbacks[1]),
        calibration_regime_counts=(counts[0], counts[1]),
    )


def evaluate_regime_calibrated_intervals(
    calibration: RegimeCalibration,
    session_close_at,
    session_available_at,
    session_decision_at,
    session_variance,
    lower,
    upper,
    actual,
    origin,
    label_end,
    label_ready,
    *,
    scope: str,
    model_sha: str,
    score_as_of: int,
    baseline_lower=None,
    baseline_upper=None,
    data_ready=None,
    candidate_eligible=None,
    max_width: float | None = None,
    block_length: int | None = 8,
    bootstrap_draws: int = 1000,
    seed: int = 0,
) -> dict:
    """Evaluate uncalibrated, global, regime-calibrated, and fallback arms causally.

    Runs `filter_volatility_regime` forward once from the start of the post-train
    session grid through test so Markov state carries across calibration into test
    without lookahead. Only delivered test rows (`label_ready <= score_as_of` and
    finite `actual`) are scored; late and missing rows are explicitly counted.
    """
    if not isinstance(calibration, RegimeCalibration):
        raise ValueError("require a fitted RegimeCalibration")
    if (scope, model_sha) != (calibration.scope, calibration.model_sha):
        raise ValueError("calibration model/scope mismatch")
    if type(score_as_of) is not int:
        raise ValueError("score_as_of must be UTC epoch seconds")
    if block_length is not None:
        _check_positive_int(block_length, "block_length", minimum=1)
    _check_positive_int(bootstrap_draws, "bootstrap_draws", minimum=20)
    _check_positive_int(seed, "seed", minimum=0)
    if max_width is not None and (
        isinstance(max_width, bool)
        or not isinstance(max_width, (int, float))
        or not math.isfinite(max_width)
        or max_width <= 0
    ):
        raise ValueError("max_width must be a finite positive number")

    sc, sa, sd, sv = _validate_session_grid(
        session_close_at,
        session_available_at,
        session_variance,
        session_decision_at=session_decision_at,
    )
    filtered = filter_volatility_regime(calibration.regime_model, sc, sa, sd, sv)

    lo, hi = _validate_intervals(lower, upper, name="test interval")
    y = np.asarray(actual, dtype=np.float64)
    o = np.asarray(origin)
    e = np.asarray(label_end)
    r = np.asarray(label_ready)
    if (
        y.shape != lo.shape
        or any(arr.shape != lo.shape or arr.dtype.kind != "i" for arr in (o, e, r))
        or np.isinf(y).any()
    ):
        raise ValueError("test clocks must be aligned signed integers and actual must not be infinite")
    if (o[1:] <= o[:-1]).any():
        raise ValueError("test origins must be strictly increasing")
    if (o <= calibration.calibration_cutoff).any():
        raise ValueError("test origins must strictly follow calibration_cutoff")
    if (e <= o).any() or (r < e).any():
        raise ValueError("label_end must follow origin and label_ready must not precede label_end")

    if (baseline_lower is None) != (baseline_upper is None):
        raise ValueError("baseline_lower and baseline_upper must both be provided or both omitted")
    if baseline_lower is not None:
        b_lo, b_hi = _validate_intervals(baseline_lower, baseline_upper, name="baseline interval")
        if b_lo.shape != lo.shape:
            raise ValueError("baseline intervals must align with test origins")
        baseline_source = "provided"
    else:
        b_lo, b_hi = None, None
        baseline_source = "global_calibrated"

    dr = _validate_bool_flag(data_ready, len(lo), "data_ready")
    ce = _validate_bool_flag(candidate_eligible, len(lo), "candidate_eligible")

    late_mask = r > score_as_of
    missing_actual_mask = (~late_mask) & np.isnan(y)
    eligible_mask = (~late_mask) & np.isfinite(y)
    n_elig = int(eligible_mask.sum())
    if n_elig == 0:
        raise ValueError("no eligible delivered test origins to score")

    lo_e = lo[eligible_mask]
    hi_e = hi[eligible_mask]
    y_e = y[eligible_mask]
    o_e = o[eligible_mask]
    e_e = e[eligible_mask]
    dr_e = dr[eligible_mask]
    ce_e = ce[eligible_mask]

    session_idx = _map_causal_sessions(filtered["origin"], o_e)
    p_high = filtered["probabilities"][session_idx, 1]
    session_obs = filtered["observed"][session_idx]
    regimes = (p_high >= calibration.high_prob_threshold).astype(np.int64)

    # Arm 1: uncalibrated
    scores_uncal = interval_scores(lo_e, hi_e, y_e, alpha=calibration.alpha)

    # Arm 2: global_calibrated
    lo_glob, hi_glob = apply_interval_expansion(
        lo_e,
        hi_e,
        o_e,
        calibration.global_expansion,
        scope=scope,
        model_sha=model_sha,
    )
    scores_glob = interval_scores(lo_glob, hi_glob, y_e, alpha=calibration.alpha)

    # Arm 3: regime_calibrated
    lo_reg = np.empty_like(lo_e)
    hi_reg = np.empty_like(hi_e)
    for regime in (0, 1):
        rmask = regimes == regime
        if rmask.any():
            r_lo, r_hi = apply_interval_expansion(
                lo_e[rmask],
                hi_e[rmask],
                o_e[rmask],
                calibration.regime_expansions[regime],
                scope=scope,
                model_sha=model_sha,
            )
            lo_reg[rmask] = r_lo
            hi_reg[rmask] = r_hi
    scores_reg = interval_scores(lo_reg, hi_reg, y_e, alpha=calibration.alpha)

    # Arm 4: regime_with_fallback
    if b_lo is not None and b_hi is not None:
        base_lo_e = b_lo[eligible_mask]
        base_hi_e = b_hi[eligible_mask]
    else:
        base_lo_e = lo_glob
        base_hi_e = hi_glob

    fb_sources: list[str] = []
    fb_reasons: list[str] = []
    fb_intervals: list[tuple[float, float] | None] = []
    active_indices: list[int] = []
    active_lo: list[float] = []
    active_hi: list[float] = []

    for j in range(n_elig):
        if max_width is None:
            origin_max_width = max(
                1.0,
                2.0 * max(float(hi_reg[j] - lo_reg[j]), float(base_hi_e[j] - base_lo_e[j])) + 1.0,
            )
        else:
            origin_max_width = float(max_width)
        decision = select_research_interval(
            (float(lo_reg[j]), float(hi_reg[j])),
            (float(base_lo_e[j]), float(base_hi_e[j])),
            data_ready=bool(dr_e[j]),
            candidate_eligible=bool(ce_e[j]),
            max_width=origin_max_width,
        )
        fb_sources.append(decision["source"])
        fb_reasons.append(decision["reason"])
        fb_intervals.append(decision["interval"])
        if decision["interval"] is not None:
            active_indices.append(j)
            active_lo.append(decision["interval"][0])
            active_hi.append(decision["interval"][1])

    candidate_count = sum(src == "candidate" for src in fb_sources)
    baseline_count = sum(src == "baseline" for src in fb_sources)
    abstain_count = sum(src == "abstain" for src in fb_sources)
    active_count = len(active_indices)

    if active_count > 0:
        act_idx = np.asarray(active_indices, dtype=np.int64)
        fb_scores = interval_scores(
            np.asarray(active_lo, dtype=np.float64),
            np.asarray(active_hi, dtype=np.float64),
            y_e[act_idx],
            alpha=calibration.alpha,
        )
        fb_summary = _summarize_arm(fb_scores, regimes[act_idx])
    else:
        empty = {
            "rows": 0,
            "coverage": None,
            "mean_width": None,
            "interval_score": None,
        }
        fb_summary = {"overall": dict(empty), "by_regime": {"low": dict(empty), "high": dict(empty)}}

    # Paired moving-block bootstrap differences on identical eligible test origins.
    origins_ts = pd.to_datetime(o_e, unit="s", utc=True)
    ends_ts = pd.to_datetime(e_e, unit="s", utc=True)
    if n_elig >= 2:
        overlap = int(np.max(np.searchsorted(origins_ts.asi8, ends_ts.asi8, side="right") - np.arange(n_elig)))
    else:
        overlap = 1
    eff_block = max(overlap, math.ceil(n_elig ** (1 / 3))) if block_length is None else block_length
    if block_length is not None and n_elig >= 2 and block_length < overlap:
        raise ValueError("block_length is shorter than the observed label-overlap span")

    if n_elig >= 2 * eff_block and n_elig >= 2:
        plan = make_block_bootstrap_plan(
            origins_ts,
            ends_ts,
            resamples=bootstrap_draws,
            seed=seed,
            block_length=block_length,
        )
        cmp_vs_uncal = paired_bootstrap_compare(
            {
                "uncalibrated": scores_uncal["score"],
                "global_calibrated": scores_glob["score"],
                "regime_calibrated": scores_reg["score"],
            },
            plan,
            baseline="uncalibrated",
        )
        cmp_vs_global = paired_bootstrap_compare(
            {
                "global_calibrated": scores_glob["score"],
                "regime_calibrated": scores_reg["score"],
            },
            plan,
            baseline="global_calibrated",
        )
        paired_differences: dict = {
            "available": True,
            "plan_hash": plan["plan_hash"],
            "block_length": plan["block_length"],
            "resamples": plan["resamples"],
            "seed": plan["seed"],
            "multiplicity_adjusted": False,
            "selection_claim": False,
            "global_calibrated_minus_uncalibrated": cmp_vs_uncal["reports"]["global_calibrated"],
            "regime_calibrated_minus_uncalibrated": cmp_vs_uncal["reports"]["regime_calibrated"],
            "regime_calibrated_minus_global_calibrated": cmp_vs_global["reports"]["regime_calibrated"],
            "comparisons": {
                "vs_uncalibrated": cmp_vs_uncal,
                "vs_global_calibrated": cmp_vs_global,
            },
        }
    else:
        paired_differences = {
            "available": False,
            "reason": "insufficient_eligible_origins_for_two_blocks",
            "eligible_rows": n_elig,
            "required_min_rows": 2 * eff_block,
            "multiplicity_adjusted": False,
            "selection_claim": False,
        }

    per_origin = [
        {
            "origin": int(o_e[j]),
            "label_end": int(e_e[j]),
            "p_high": float(p_high[j]),
            "regime": int(regimes[j]),
            "session_observed": bool(session_obs[j]),
            "uncalibrated": [float(lo_e[j]), float(hi_e[j])],
            "global_calibrated": [float(lo_glob[j]), float(hi_glob[j])],
            "regime_calibrated": [float(lo_reg[j]), float(hi_reg[j])],
            "fallback_source": fb_sources[j],
            "fallback_reason": fb_reasons[j],
            "fallback_interval": None if fb_intervals[j] is None else [fb_intervals[j][0], fb_intervals[j][1]],
        }
        for j in range(n_elig)
    ]

    return {
        "scope": calibration.scope,
        "model_sha": calibration.model_sha,
        "train_cutoff": calibration.train_cutoff,
        "calibration_cutoff": calibration.calibration_cutoff,
        "score_as_of": score_as_of,
        "alpha": calibration.alpha,
        "target_coverage": float(1.0 - calibration.alpha),
        "high_prob_threshold": calibration.high_prob_threshold,
        "calibration_regime_counts": {
            "low": calibration.calibration_regime_counts[0],
            "high": calibration.calibration_regime_counts[1],
        },
        "regime_fallback_to_global": {
            "low": calibration.regime_fallback_to_global[0],
            "high": calibration.regime_fallback_to_global[1],
        },
        "expansions": {
            "global": calibration.global_expansion.expansion,
            "low": calibration.regime_expansions[0].expansion,
            "high": calibration.regime_expansions[1].expansion,
        },
        "cohort": {
            "planned": int(len(o)),
            "eligible": n_elig,
            "late": int(late_mask.sum()),
            "missing_actual": int(missing_actual_mask.sum()),
            "regime_counts": {
                "low": int((regimes == 0).sum()),
                "high": int((regimes == 1).sum()),
            },
        },
        "arms": {
            "uncalibrated": _summarize_arm(scores_uncal, regimes),
            "global_calibrated": _summarize_arm(scores_glob, regimes),
            "regime_calibrated": _summarize_arm(scores_reg, regimes),
            "regime_with_fallback": {
                "baseline_source": baseline_source,
                "max_width": None if max_width is None else float(max_width),
                "planned_eligible": n_elig,
                "active_count": active_count,
                "candidate_count": candidate_count,
                "baseline_count": baseline_count,
                "abstain_count": abstain_count,
                "abstention_rate": float(abstain_count / n_elig),
                "fallback_rate": float(baseline_count / n_elig),
                **fb_summary,
            },
        },
        "paired_differences": paired_differences,
        "per_origin": per_origin,
        "selection_claim": False,
        "promotion_authorized": False,
    }
