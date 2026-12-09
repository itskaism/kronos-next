"""D1: retrospective weekly distribution baselines on the two pinned P1 archives."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from examples.frozen_pilot import SOURCES, WINDOW, load_marks, windows
from kronos_ops.evaluation import compute_ensemble_metrics


def distributions(closes, ends):
    history = np.lib.stride_tricks.sliding_window_view(closes, WINDOW)[ends - WINDOW + 1]
    return {"zero": np.zeros((len(ends), 1)), "trailing": history[:, 1:] / history[:, :-1] - 1}


def study(path, name):
    times, prices, _, ends = windows(load_marks(path, name))
    closes = prices[:, 3]
    years = times[ends + 1].year
    folds = {}
    for year in (2023, 2024, 2025):
        ix = ends[years == year]
        if not len(ix):
            raise ValueError(f"{name}: no eligible targets in {year}")
        keys = pd.DataFrame({"origin_timestamp": times[ix], "timestamps": times[ix + 1]})
        actual = keys.assign(close=closes[ix + 1] / closes[ix] - 1)
        folds[year] = {arm: compute_ensemble_metrics(members, keys, actual)
                       for arm, members in distributions(closes, ix).items()}
    return {"source_sha256": SOURCES[name][0], "years": folds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in SOURCES:
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({"protocol": "D1-7552290581", "domains": {
        name: study(getattr(args, name), name) for name in SOURCES}}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
