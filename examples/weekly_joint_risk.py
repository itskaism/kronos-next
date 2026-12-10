"""J1: paired weekly EUR/USD and Brent reference-return scenarios, not tradable prices."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from examples.frozen_pilot import SOURCES, load_marks
from kronos_ops.joint_scenarios import (
    draw_joint_returns,
    fit_residual_correlation,
    joint_scores,
)


def weekly_returns(series):
    closes = {}
    for name, marks in series.items():
        bins = marks.resample("W-FRI")
        closes[name] = bins.last().where(bins.count() >= 2)
    frame = pd.DataFrame(closes).sort_index().asfreq("W-FRI")
    return np.log(frame).diff()


def assess(returns, dates):
    if list(returns.columns) != ["eurusd", "brent"] or not returns.index.equals(
        pd.date_range(returns.index[0], returns.index[-1], freq="W-FRI")
    ):
        raise ValueError(
            "expected an unbroken Friday calendar and fixed EUR/USD, Brent column order"
        )
    scale = returns.rolling(32).std(ddof=0).shift(1).clip(lower=1e-6).to_numpy()
    actual = returns.to_numpy()
    rows = []
    missing = []
    # Epoch days refer to the declared mark date; they are not observed vendor delivery timestamps.
    days = returns.index.to_numpy(dtype="datetime64[D]").astype("int64")
    for date in dates:
        i = returns.index.get_indexer([date])[0]
        if (
            i < 104
            or not np.isfinite(scale[i - 104 : i + 1]).all()
            or not np.isfinite(actual[i - 104 : i + 1]).all()
        ):
            missing.append(str(date.date()))
            continue
        prev = slice(i - 104, i)
        y = actual[prev]
        end = np.broadcast_to(days[prev, None], y.shape)
        corr = fit_residual_correlation(
            y,
            np.zeros_like(y),
            scale[prev],
            days[prev] - 7,
            end,
            end,
            cutoff=int(days[i] - 7),
            shrinkage=0.2,
        )
        seed = int(76000 + days[i])
        scores = {}
        for arm, matrix in [("independent", np.eye(2)), ("shrunk", corr)]:
            paths = draw_joint_returns(
                np.zeros(2), scale[i], matrix, draws=128, seed=seed
            )
            scores[arm] = joint_scores(paths, actual[i])
        rows.append(
            {
                "target": str(date.date()),
                "scale": scale[i].tolist(),
                "correlation": float(corr[0, 1]),
                "seed": seed,
                "scores": scores,
            }
        )
    return rows, missing


def summarize(rows, dates):
    if not rows:
        raise ValueError("no scored targets")

    def means(group):
        return {
            a: {
                m: float(np.mean([r["scores"][a][m] for r in group]))
                for m in ("energy", "variogram")
            }
            for a in ("independent", "shrunk")
        }

    by_year = {
        year: means(group)
        for year in sorted({r["target"][:4] for r in rows})
        if (group := [r for r in rows if r["target"].startswith(year)])
    }
    # Only complete consecutive target weeks form a block. Never connect either side of a gap.
    delta = (
        pd.Series(
            {
                pd.Timestamp(r["target"]): r["scores"]["shrunk"]["energy"]
                - r["scores"]["independent"]["energy"]
                for r in rows
            }
        )
        .reindex(dates)
        .to_numpy()
    )
    blocks = np.lib.stride_tricks.sliding_window_view(delta, 8)
    blocks = blocks[np.isfinite(blocks).all(axis=1)]
    if not len(blocks):
        raise ValueError("no consecutive eight-week loss block")
    rng = np.random.default_rng(7601)
    n = len(rows)
    choices = rng.integers(len(blocks), size=(2000, (n + 7) // 8))
    boot = blocks[choices].reshape(2000, -1)[:, :n].mean(axis=1)
    ci = np.quantile(boot, [0.025, 0.975]).tolist()
    return {
        "overall": means(rows),
        "by_year": by_year,
        "energy_delta": float(np.nanmean(delta)),
        "paired_energy_95": ci,
        "passes_historical_screen": ci[1] < 0
        and all(
            g["shrunk"]["energy"] <= g["independent"]["energy"]
            for g in by_year.values()
        )
        and len(by_year) == 3,
    }


def run(fx, brent):
    dates = pd.date_range("2023-01-01", "2025-12-31", freq="W-FRI")
    returns = weekly_returns(
        {"eurusd": load_marks(fx, "eurusd"), "brent": load_marks(brent, "brent")}
    )
    rows, missing = assess(returns, dates)
    return {
        "protocol": "J1-20279159",
        "source_sha256": {k: v[0] for k, v in SOURCES.items()},
        "planned": len(dates),
        "scored": len(rows),
        "unscored": missing,
        "rows": rows,
        **summarize(rows, dates),
        "timing": "reference date model; no evidence of real-time delivery",
        "promotion_authorized": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("eurusd", "brent"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.eurusd, args.brent), sort_keys=True, allow_nan=False))
