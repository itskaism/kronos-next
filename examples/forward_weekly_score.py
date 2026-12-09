"""Score the two frozen F1 forecasts against immutable target-week CSVs. No fitting or network."""
import argparse
import csv
import hashlib
import io
import json
import math
from datetime import date
from pathlib import Path

FREEZE = Path(__file__).resolve().parents[1] / 'evidence/benchmarks/weekly-f1-freeze.json'
FREEZE_SHA = 'f6f1656b0a246007335d5ddddb4b5cd92f84d5a7f7b82372ffa43396fcf0823d'
START, END = date(2026, 12, 12), date(2026, 12, 18)


def target_mark(payload, symbol):
    rows = csv.DictReader(io.StringIO(payload.decode('utf-8-sig')))
    if rows.fieldnames != ['observation_date', symbol]:
        raise ValueError(f'{symbol}: unexpected target archive columns')
    marks, seen = {}, set()
    for row in rows:
        day = date.fromisoformat(row['observation_date'])
        if not START <= day <= END:
            continue
        if day in seen:
            raise ValueError(f'{symbol}: duplicate observation date')
        seen.add(day)
        if row[symbol] in ('', '.'):
            continue
        value = float(row[symbol])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{symbol}: invalid reference mark')
        marks[day] = value
    return (max(marks), marks[max(marks)]) if len(marks) >= 2 else None


def metrics(members, actual):
    values = sorted(members)
    def quantile(q):
        pos = q * (len(values)-1)
        i = math.floor(pos)
        return values[i] + (pos-i) * (values[math.ceil(pos)]-values[i])
    lo, hi = quantile(.1), quantile(.9)
    n = len(values)
    crps = sum(abs(x-actual) for x in values)/n - sum((2*i-n+1)*x for i,x in enumerate(values))/(n*n)
    return {'members': n, 'crps': crps, 'covered80': lo <= actual <= hi, 'width80': hi-lo}


def score(folder):
    raw = FREEZE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FREEZE_SHA:
        raise ValueError('forecast freeze changed')
    domains = {}
    for symbol, spec in json.loads(raw).items():
        payload = (folder / f'{symbol}.csv').read_bytes()
        mark = target_mark(payload, symbol)
        result = {'target_sha256': hashlib.sha256(payload).hexdigest(), 'status': 'missing' if mark is None else 'scored'}
        if mark is not None:
            day, price = mark
            closes = spec['context_closes']
            actual = price / spec['origin_reference_close'] - 1
            result.update(last_mark=day.isoformat(), realized=actual, zero=metrics([0.], actual),
                          empirical=metrics([b/a-1 for a,b in zip(closes, closes[3:])], actual))
        domains[symbol] = result
    return {'protocol': 'F1-20262836', 'freeze_sha256': FREEZE_SHA, 'target_week': END.isoformat(), 'domains': domains}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot_dir', type=Path)
    print(json.dumps(score(parser.parse_args().snapshot_dir), indent=2, allow_nan=False))
