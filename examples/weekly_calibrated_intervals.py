"""R1: expanding weekly causal regime-calibrated 90% intervals on the pinned P1/D1 archives.

Reuses the exact P1/D1 daily reference-price archives (SHA-256 verified) and
trailing 32-week empirical return quantiles (alpha=0.10). Compares uncalibrated
D1 intervals, global chronological conformal expansion, and causal volatility-
regime-conditioned conformal expansion across 2023, 2024, and 2025.

These are daily reference marks without real-time delivery timestamps; outputs
are retrospective diagnostics and do not authorize model promotion or trading.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from examples.frozen_pilot import SEED, SOURCES, WINDOW, load_marks, windows
from examples.weekly_distribution import distributions
from kronos_ops.paired_evidence import make_block_bootstrap_plan, paired_bootstrap_compare
from kronos_ops.quantile_reliability import interval_scores
from kronos_ops.regime_reliability import (
    evaluate_regime_calibrated_intervals,
    fit_regime_interval_calibration,
)


MODEL_SPEC = f"trailing-{WINDOW}w-empirical-q05-q95-v1"
MODEL_SHA = hashlib.sha256(MODEL_SPEC.encode("ascii")).hexdigest()
REALIZED_VARIANCE_WEEKS = 4
DEFAULT_YEARS = (2023, 2024, 2025)


def _epoch_seconds(index: pd.DatetimeIndex) -> np.ndarray:
    return index.to_numpy(dtype="datetime64[s]").astype(np.int64)


def _year_start_epoch(year: int) -> int:
    return int(pd.Timestamp(f"{year}-01-01").to_numpy().astype("datetime64[s]").astype(np.int64))


def _trailing_realized_variance(closes: np.ndarray, window: int = REALIZED_VARIANCE_WEEKS) -> np.ndarray:
    """Trailing sum of squared weekly simple returns; NaN if incomplete or non-positive."""
    ret = np.full(len(closes), np.nan, dtype=np.float64)
    if len(closes) > 1:
        ret[1:] = closes[1:] / closes[:-1] - 1.0
    rv = np.full(len(closes), np.nan, dtype=np.float64)
    if len(closes) < window:
        return rv
    views = np.lib.stride_tricks.sliding_window_view(ret, window)
    valid = np.isfinite(views).all(axis=1)
    safe = np.where(valid[:, None], views, 0.0)
    sums = np.where(valid, np.sum(safe * safe, axis=1), np.nan)
    rv[window - 1 :] = np.where(sums > 0.0, sums, np.nan)
    return rv


def _summarize_pooled(covered: np.ndarray, width: np.ndarray, score: np.ndarray) -> dict:
    rows = int(len(score))
    if rows == 0:
        return {"rows": 0, "coverage": None, "mean_width": None, "interval_score": None}
    return {
        "rows": rows,
        "coverage": float(covered.mean()),
        "mean_width": float(width.mean()),
        "interval_score": float(score.mean()),
    }


def study_marks(
    marks: pd.Series,
    name: str,
    *,
    years: tuple[int, ...] = DEFAULT_YEARS,
    alpha: float = 0.10,
    high_prob_threshold: float = 0.5,
    min_regime_rows: int = 10,
    block_length: int = 8,
    bootstrap_draws: int = 1000,
    seed: int = SEED,
) -> dict:
    """Run expanding chronological regime-calibrated interval evaluation on daily reference marks."""
    times, prices, _, ends = windows(marks)
    closes = prices[:, 3]
    session_close = _epoch_seconds(times)
    # Reference-mark timing: declared Friday mark date, no real-time delivery evidence.
    session_available = session_close.copy()
    session_decision = session_close.copy()
    session_variance = _trailing_realized_variance(closes, window=REALIZED_VARIANCE_WEEKS)

    trailing = distributions(closes, ends)["trailing"]
    raw_lower, raw_upper = np.quantile(trailing, [alpha / 2.0, 1.0 - alpha / 2.0], axis=1)
    origins = session_close[ends]
    label_ends = session_close[ends + 1]
    label_ready = label_ends.copy()
    actual = closes[ends + 1] / closes[ends] - 1.0
    scope = f"{name}:W-FRI:1w_return:{int(round((1.0 - alpha) * 100))}pct"

    folds: dict[str, dict] = {}
    pooled_origins: list[np.ndarray] = []
    pooled_ends: list[np.ndarray] = []
    pooled_actual: list[np.ndarray] = []
    pooled_regimes: list[np.ndarray] = []
    pooled_arms: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {
        "uncalibrated": ([], []),
        "global_calibrated": ([], []),
        "regime_calibrated": ([], []),
    }

    target_years = times[ends + 1].year
    for year in years:
        test_mask = target_years == year
        if not test_mask.any():
            raise ValueError(f"{name}: no eligible targets in {year}")
        train_cutoff = _year_start_epoch(year - 2)
        calibration_cutoff = int(origins[test_mask].min()) - 1

        cal_mask = (origins > train_cutoff) & (label_ready <= calibration_cutoff)
        boundary_mask = (origins > train_cutoff) & (origins <= calibration_cutoff) & (label_ready > calibration_cutoff)

        if not cal_mask.any():
            raise ValueError(f"{name}: no delivered calibration rows for {year}")

        fitted = fit_regime_interval_calibration(
            session_close,
            session_available,
            session_variance,
            raw_lower[cal_mask],
            raw_upper[cal_mask],
            actual[cal_mask],
            origins[cal_mask],
            label_ends[cal_mask],
            label_ready[cal_mask],
            train_cutoff=train_cutoff,
            calibration_cutoff=calibration_cutoff,
            scope=scope,
            model_sha=MODEL_SHA,
            alpha=alpha,
            high_prob_threshold=high_prob_threshold,
            min_regime_rows=min_regime_rows,
            session_decision_at=session_decision,
        )

        post_train_mask = session_close > train_cutoff
        score_as_of = int(label_ready[test_mask].max())
        evaluated = evaluate_regime_calibrated_intervals(
            fitted,
            session_close[post_train_mask],
            session_available[post_train_mask],
            session_decision[post_train_mask],
            session_variance[post_train_mask],
            raw_lower[test_mask],
            raw_upper[test_mask],
            actual[test_mask],
            origins[test_mask],
            label_ends[test_mask],
            label_ready[test_mask],
            scope=scope,
            model_sha=MODEL_SHA,
            score_as_of=score_as_of,
            block_length=block_length,
            bootstrap_draws=bootstrap_draws,
            seed=seed,
        )
        folds[str(year)] = {
            "year": year,
            "train_cutoff_date": f"{year - 2}-01-01",
            "calibration_cutoff_epoch": calibration_cutoff,
            "calibration_rows": int(cal_mask.sum()),
            "calibration_boundary_excluded": int(boundary_mask.sum()),
            "evaluation": evaluated,
        }

        per_origin = evaluated["per_origin"]
        pooled_origins.append(np.asarray([row["origin"] for row in per_origin], dtype=np.int64))
        pooled_ends.append(np.asarray([row["label_end"] for row in per_origin], dtype=np.int64))
        pooled_actual.append(actual[test_mask])
        pooled_regimes.append(np.asarray([row["regime"] for row in per_origin], dtype=np.int64))
        for arm in ("uncalibrated", "global_calibrated", "regime_calibrated"):
            pooled_arms[arm][0].append(np.asarray([row[arm][0] for row in per_origin], dtype=np.float64))
            pooled_arms[arm][1].append(np.asarray([row[arm][1] for row in per_origin], dtype=np.float64))

    all_o = np.concatenate(pooled_origins)
    all_e = np.concatenate(pooled_ends)
    all_y = np.concatenate(pooled_actual)
    all_reg = np.concatenate(pooled_regimes)
    low_m = all_reg == 0
    high_m = all_reg == 1

    pooled_arm_summaries: dict[str, dict] = {}
    pooled_losses: dict[str, np.ndarray] = {}
    for arm in ("uncalibrated", "global_calibrated", "regime_calibrated"):
        lo_a = np.concatenate(pooled_arms[arm][0])
        hi_a = np.concatenate(pooled_arms[arm][1])
        sc = interval_scores(lo_a, hi_a, all_y, alpha=alpha)
        pooled_losses[arm] = sc["score"]
        pooled_arm_summaries[arm] = {
            "overall": _summarize_pooled(sc["covered"], sc["width"], sc["score"]),
            "by_regime": {
                "low": _summarize_pooled(sc["covered"][low_m], sc["width"][low_m], sc["score"][low_m]),
                "high": _summarize_pooled(sc["covered"][high_m], sc["width"][high_m], sc["score"][high_m]),
            },
        }

    plan = make_block_bootstrap_plan(
        pd.to_datetime(all_o, unit="s", utc=True),
        pd.to_datetime(all_e, unit="s", utc=True),
        resamples=bootstrap_draws,
        seed=seed,
        block_length=block_length,
    )
    cmp_uncal = paired_bootstrap_compare(pooled_losses, plan, baseline="uncalibrated")
    cmp_global = paired_bootstrap_compare(
        {
            "global_calibrated": pooled_losses["global_calibrated"],
            "regime_calibrated": pooled_losses["regime_calibrated"],
        },
        plan,
        baseline="global_calibrated",
    )

    return {
        "scope": scope,
        "model_spec": MODEL_SPEC,
        "model_sha": MODEL_SHA,
        "alpha": alpha,
        "target_coverage": float(1.0 - alpha),
        "realized_variance_weeks": REALIZED_VARIANCE_WEEKS,
        "years": folds,
        "pooled": {
            "rows": int(len(all_o)),
            "regime_counts": {"low": int(low_m.sum()), "high": int(high_m.sum())},
            "arms": pooled_arm_summaries,
            "paired_differences": {
                "plan_hash": plan["plan_hash"],
                "block_length": plan["block_length"],
                "resamples": plan["resamples"],
                "seed": plan["seed"],
                "multiplicity_adjusted": False,
                "selection_claim": False,
                "global_calibrated_minus_uncalibrated": cmp_uncal["reports"]["global_calibrated"],
                "regime_calibrated_minus_uncalibrated": cmp_uncal["reports"]["regime_calibrated"],
                "regime_calibrated_minus_global_calibrated": cmp_global["reports"]["regime_calibrated"],
                "comparisons": {
                    "vs_uncalibrated": cmp_uncal,
                    "vs_global_calibrated": cmp_global,
                },
            },
        },
        "selection_claim": False,
        "promotion_authorized": False,
    }


def study(path: Path, name: str, **kwargs) -> dict:
    marks = load_marks(path, name)
    result = study_marks(marks, name, **kwargs)
    return {"source_sha256": SOURCES[name][0], **result}


def run(eurusd: Path, brent: Path, **kwargs) -> dict:
    return {
        "protocol": "R1-regime-calibrated-weekly-intervals",
        "model_spec": MODEL_SPEC,
        "model_sha": MODEL_SHA,
        "timing": "reference date model; no evidence of real-time delivery",
        "domains": {
            "eurusd": study(eurusd, "eurusd", **kwargs),
            "brent": study(brent, "brent", **kwargs),
        },
        "selection_claim": False,
        "promotion_authorized": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eurusd", type=Path, required=True)
    parser.add_argument("--brent", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.out is not None and args.out.exists():
        parser.error("output already exists")
    payload = run(args.eurusd, args.brent)
    rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        with args.out.open("x", encoding="utf-8") as handle:
            handle.write(rendered)
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
