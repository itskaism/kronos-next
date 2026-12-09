"""M1: test announced US policy rates on the historical P1 weekly cohorts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from examples.frozen_pilot import ROOT, SEED, SOURCES, WINDOW, digest, load_marks, ridge, technical, windows
from kronos_ops.paired_evidence import make_block_bootstrap_plan, paired_bootstrap_compare
from kronos_ops.research_data import _attach_factors

SNAPSHOT = ROOT / 'evidence/benchmarks/fomc-statements-2021-25.json'


def features(origins, records, *, delay=8):
    dates = pd.to_datetime([r['date'] for r in records], utc=True)
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError('statement dates must be unique and increasing')
    midpoint = np.asarray([(r['low_pct'] + r['high_pct']) / 2 for r in records])
    obs = pd.DataFrame({'event_time': dates[1:], 'available_at': dates[1:] + pd.Timedelta(days=delay)})
    frame = pd.DataFrame({'timestamps': origins.tz_localize('UTC')})
    _attach_factors(frame, [(name, 'numeric', obs.assign(value=values), np.inf)
                            for name, values in [('rate', midpoint[1:]), ('change', np.diff(midpoint))]],
                    [], pd.Timedelta(0), pd.Timedelta(0))
    return frame[['factor_rate', 'factor_change']].to_numpy()


def study(name, path, records):
    times, prices, _, ix = windows(load_marks(path, name))
    macro = features(times[ix], records)
    keep = np.isfinite(macro).all(axis=1)
    macro, ix = macro[keep], ix[keep]
    origins, targets = times[ix], times[ix + 1]
    y = prices[ix + 1, 3] / prices[ix, 3] - 1
    price = technical(prices[ix[:, None] + np.arange(1 - WINDOW, 1)])
    design = {'technical': price, 'factors': macro, 'combined': np.column_stack([price, macro])}
    by_year, losses, tested = {}, {name: [] for name in (*design, 'zero')}, []
    for year in (2023, 2024, 2025):
        test = np.flatnonzero(targets.year == year)
        train = np.flatnonzero(targets <= origins[test[0]])
        if len(train) < WINDOW:
            raise ValueError('insufficient completed training targets')
        preds = {a: ridge(x[train], y[train], x[test]) for a, x in design.items()}
        preds['zero'] = np.zeros(len(test))
        errors = {a: np.abs(v - y[test]) for a, v in preds.items()}
        by_year[year] = {'train': len(train), 'test': len(test), 'mae': {a: float(v.mean()) for a, v in errors.items()}}
        for arm, error in errors.items():
            losses[arm].extend(error)
        tested.extend(test)
    pivot = len(records) // 2
    cutoff = pd.Timestamp(records[pivot]['date']) + pd.Timedelta(days=8)
    altered = [dict(r, low_pct=r['low_pct'] + 2, high_pct=r['high_pct'] + 2) if i >= pivot else r
               for i, r in enumerate(records)]
    changed = features(origins, altered)
    delayed = features(origins, records, delay=15)
    controls = {'unchanged_before_release': np.array_equal(changed[origins < cutoff], macro[origins < cutoff]),
                'changes_after_release': bool(np.any(changed[origins >= cutoff] != macro[origins >= cutoff])),
                'delayed_delivery_changes_features': bool(np.any(delayed[np.isfinite(delayed).all(1)] != macro[np.isfinite(delayed).all(1)]))}
    if not all(controls.values()):
        raise ValueError('release-timing control failed')
    plan = make_block_bootstrap_plan(origins[tested], targets[tested], block_length=8, resamples=1000, seed=SEED)
    return {'source_sha256': SOURCES[name][0], 'years': by_year, 'controls': controls, 'cohort_hash': plan['plan_hash'],
            'paired': paired_bootstrap_compare(losses, plan, baseline='technical')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in SOURCES:
        parser.add_argument('--' + key, required=True, type=Path)
    args = parser.parse_args()
    releases = json.loads(SNAPSHOT.read_text())['records']
    print(json.dumps({'protocol': 'M1-7552367987', 'statement_snapshot_sha256': digest(SNAPSHOT),
                      'domains': {k: study(k, getattr(args, k), releases) for k in SOURCES}}, indent=2, allow_nan=False))
