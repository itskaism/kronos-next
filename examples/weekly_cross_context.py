"""X1: fixed-budget diagnostic of delayed related-market context on pinned weekly marks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from examples.frozen_pilot import SEED, SOURCES, WINDOW, load_marks, ridge, technical, windows
from kronos_ops.paired_evidence import make_block_bootstrap_plan, paired_bootstrap_compare

WEEK = pd.Timedelta(weeks=1)


def history_features(marks):
    times, prices, _, _ = windows(marks)
    # A source feature needs only the trailing history, never a valid subsequent quote.
    complete = np.lib.stride_tricks.sliding_window_view(np.isfinite(prices).all(axis=1), WINDOW).all(axis=1)
    ends = np.flatnonzero(complete) + WINDOW - 1
    return pd.DataFrame(technical(prices[ends[:, None] + np.arange(1-WINDOW, 1)]), index=times[ends]), pd.Series(prices[:, 3], index=times)


def diagnostic(pred, actual, origins):
    position = np.sign(pred)
    gaps = np.asarray(origins[1:]-origins[:-1] != WEEK)
    # Fixed notional, no cross-gap carry; each yearly call starts and ends flat.
    change = np.where(gaps, abs(position[1:]) + abs(position[:-1]), abs(np.diff(position)))
    turnover = float(abs(position[0]) + change.sum() + abs(position[-1]))
    gross = float(position @ actual)
    return {'gross': gross, 'turnover': turnover, 'net_10bp': gross - .001*turnover,
            'net_25bp': gross - .0025*turnover}


def study(own, related):
    own_x, close = history_features(own)
    other_x, _ = history_features(related)
    origins = own_x.index
    y = close.reindex(origins + WEEK).to_numpy() / close.reindex(origins).to_numpy() - 1
    lag1, lag5 = (other_x.reindex(origins - lag*WEEK).to_numpy() for lag in (1, 5))
    keep = np.isfinite(y) & np.isfinite(lag1).all(axis=1) & np.isfinite(lag5).all(axis=1)
    x = own_x.to_numpy()[keep]; origins = origins[keep]; ends = origins + WEEK; y = y[keep]
    inputs = {'own': x, 'cross': np.column_stack((x, lag1[keep])), 'delayed': np.column_stack((x, lag5[keep]))}
    years, used = {}, []
    losses = {name: [] for name in ['zero', *inputs]}
    for year in (2023, 2024, 2025):
        test = np.flatnonzero(ends.year == year)
        if not test.size:
            raise ValueError(f'no eligible targets in {year}')
        train = ends <= origins[test[0]]
        if train.sum() < WINDOW:
            raise ValueError(f'insufficient completed training windows for {year}')
        preds = {'zero': np.zeros(len(test)), **{k: ridge(v[train], y[train], v[test]) for k, v in inputs.items()}}
        errors = {k: np.abs(y[test]-p) for k,p in preds.items()}
        for k,e in errors.items():
            losses[k].extend(e)
        years[year] = {'train': int(train.sum()), 'test': len(test), 'fit_through': ends[train][-1].isoformat(),
                       'first_origin': origins[test[0]].isoformat(), 'mae': {k: float(e.mean()) for k,e in errors.items()},
                       'fixed_notional_diagnostic': {k: diagnostic(p,y[test],origins[test]) for k,p in preds.items()}}
        used.extend(test)
    plan = make_block_bootstrap_plan(origins[used], ends[used], block_length=8, resamples=2000, seed=SEED)
    return {'years': years, 'paired': paired_bootstrap_compare(losses,plan,baseline='own')}


def run(fx, oil):
    a, b = load_marks(fx, 'eurusd'), load_marks(oil, 'brent')
    domains = {'eurusd': study(a,b), 'brent': study(b,a)}
    return {'protocol': 'X1-20263588', 'sha256': {k:v[0] for k,v in SOURCES.items()}, 'domains': domains,
            'passes_registered_gate': all(d['paired']['reports']['cross']['difference_interval'][1] < 0 and
                                          d['paired']['reports']['cross']['difference_vs_baseline'] < 0 for d in domains.values())}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in SOURCES:
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.eurusd,args.brent), indent=2, allow_nan=False))
