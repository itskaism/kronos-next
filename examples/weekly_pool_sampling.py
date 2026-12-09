"""S1: equal vs availability-proportional pooled ridge fits at fixed window budget."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from examples.frozen_pilot import SOURCES, WINDOW, load_marks, ridge, technical, windows
from finetune_csv.pooled_dataset import quota_window_index


def cohort(path, name):
    times, prices, _, ix = windows(load_marks(path, name))
    return (times[ix], times[ix+1], times[ix-WINDOW+1],
            technical(prices[ix[:, None] + np.arange(1-WINDOW, 1)]), prices[ix+1, 3] / prices[ix, 3] - 1)


def run(fx, oil):
    data = {k: cohort(path, k) for k, path in [('eurusd', fx), ('brent', oil)]}
    result = {}
    for year in (2023, 2024, 2025):
        test = {k: np.flatnonzero(d[1].year == year) for k, d in data.items()}
        cutoff = min(d[0][test[k][0]] for k, d in data.items())
        eligible = {k: np.flatnonzero((d[1] <= cutoff) & (d[2] >= pd.Timestamp('2018-01-01' if k == 'eurusd' else '2010-01-01')))
                    for k, d in data.items()}
        proportional = round(256 * len(eligible['eurusd']) / sum(map(len, eligible.values())))
        fold = {'cutoff': cutoff.isoformat(), 'eligible': {k: len(j) for k,j in eligible.items()}, 'arms': {}}
        for arm, fx_n in [('equal', 128), ('proportional', proportional)]:
            xs, ys, used = [], [], []
            quota = {'eurusd': fx_n, 'brent': 256-fx_n}
            for k, q in quota.items():
                j = eligible[k]; d = data[k]
                if not 0 < q <= len(j):
                    raise ValueError('registered quota cannot be met without replay')
                selected = j[[quota_window_index(i, len(j), q, 0) for i in range(q)]]
                used.extend((k, d[0][a].isoformat(), d[1][a].isoformat()) for a in selected)
                xs.append(d[3][selected]); ys.append(d[4][selected])
            if len(set(used)) != 256:
                raise ValueError('cohort contains repeated training windows')
            x, y = np.concatenate(xs), np.concatenate(ys)
            metrics = {}
            for k, j in test.items():
                d = data[k]; truth = d[4][j]; pred = ridge(x, y, d[3][j]); ids = [(d[0][i].isoformat(), d[1][i].isoformat()) for i in j]
                metrics[k] = {'rows': len(j), 'mae': float(np.abs(truth-pred).mean()), 'zero_mae': float(np.abs(truth).mean()),
                              'cohort_sha256': hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
            fold['arms'][arm] = {'draws': quota, 'selection_sha256': hashlib.sha256(json.dumps(used).encode()).hexdigest(), 'test': metrics}
        result[year] = fold
    return {'protocol': 'S1-20262740', 'source_sha256': {k:v[0] for k,v in SOURCES.items()}, 'folds': result}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eurusd', type=Path, required=True)
    parser.add_argument('--brent', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.eurusd, args.brent), indent=2, allow_nan=False))
