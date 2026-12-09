"""Run registered pilot P1 (#65) on two pinned public daily reference-price archives."""
import argparse
import hashlib
import json
from pathlib import Path
from platform import python_version

import numpy as np
import pandas as pd
import torch

from kronos_ops.paired_evidence import make_block_bootstrap_plan, paired_bootstrap_compare
from model import Kronos, KronosPredictor, KronosTokenizer
from model.kronos import calc_time_stamps

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 32
SEED = 651
SOURCES = {
    'eurusd': ('10f6d1b9d665b282876858c76999517c7a130547b1eccb0f9be81a4f21731738', 'Exchange rate'),
    'brent': ('a13b168a800c567c96ba0b671f22199b4d9a537631435271973608c135d86a2e', 'Price'),
}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_marks(path, name):
    expected, field = SOURCES[name]
    if digest(path) != expected:
        raise ValueError(f'{name}: archive SHA-256 mismatch')
    frame = pd.read_csv(path)
    if name == 'eurusd':
        frame = frame.loc[frame.Country == 'Euro']
    marks = pd.Series(pd.to_numeric(frame[field]).to_numpy(), index=pd.to_datetime(frame.Date)).sort_index()
    marks = marks.loc['2010-01-01':'2025-12-31'].dropna()
    if marks.index.has_duplicates or not np.isfinite(marks).all() or (marks <= 0).any():
        raise ValueError(f'{name}: expected unique dates and positive finite reference marks')
    return marks


def windows(marks):
    groups = marks.resample('W-FRI')
    bars = groups.ohlc().where(groups.count() >= 2, axis=0)
    prices = bars.to_numpy()
    values = np.zeros((len(bars), 6), dtype=np.float32)
    values[:, :4] = prices
    valid = np.isfinite(prices).all(axis=1)
    complete = np.lib.stride_tricks.sliding_window_view(valid, WINDOW + 1).all(axis=1)
    ends = np.flatnonzero(complete) + WINDOW - 1
    return bars.index, prices, values, ends


def technical(prices):
    close = prices[:, :, 3]
    returns = close[:, 1:] / close[:, :-1] - 1
    return np.column_stack([*(close[:, -1] / close[:, -1-k] - 1 for k in (1, 4, 16)),
                            returns[:, -8:].std(axis=1), prices[:, -1, 1] / prices[:, -1, 2] - 1])


@torch.inference_mode()
def representations(predictor, values, times, ends):
    stamps = calc_time_stamps(times).to_numpy(dtype=np.float32)
    offsets = np.arange(1 - WINDOW, 1)
    result = np.empty((len(ends), predictor.model.d_model), dtype=np.float32)
    for i in range(0, len(ends), 32):
        ix = ends[i:i + 32, None] + offsets
        x = np.stack([predictor._normalize_history(values[rows])[-1] for rows in ix])
        ids = predictor.tokenizer.encode(torch.from_numpy(x).to(predictor.device), half=True)
        _, _, layers = predictor.model.decode_s1(*ids, torch.from_numpy(stamps[ix]).to(predictor.device),
                                                  output_hidden_states=True)
        result[i:i + len(ix)] = layers[-1][:, -1].cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError('nonfinite frozen representation')
    return result


def ridge(train, labels, test):
    mean, scale = train.mean(0), train.std(0)
    scale = np.where(scale > 1e-12, scale, 1.)
    x = (train - mean) / scale
    gram = x.T @ x
    gram.flat[::len(gram) + 1] += 10.
    w = np.linalg.solve(gram, x.T @ (labels - labels.mean()))
    return labels.mean() + ((test - mean) / scale) @ w


def predict_folds(origins, ends, y, tech, frozen):
    features = {'technical': tech, 'frozen': frozen.astype(np.float64),
                'combined': np.column_stack((tech, frozen))}
    outputs = []
    for year in (2023, 2024, 2025):
        test = np.flatnonzero(ends.year == year)
        if not len(test):
            raise ValueError(f'no target in {year}')
        train = np.flatnonzero(ends <= origins[test[0]])
        if len(train) < WINDOW:
            raise ValueError(f'insufficient training history for {year}')
        pred = {'persistence': np.zeros(len(test)), 'momentum': tech[test, 0], 'reversal': -tech[test, 0]}
        for name, x in features.items():
            pred[name] = ridge(x[train], y[train], x[test])
        shuffled = np.random.default_rng(SEED).permutation(y[train])
        pred['shuffled_combined'] = ridge(features['combined'][train], shuffled, features['combined'][test])
        outputs.append((year, train, test, pred))
    return outputs


def controls(marks, predict, origin):
    def one(series):
        times, prices, values, ends = windows(series)
        end = times.get_loc(origin)
        if end not in ends:
            raise ValueError('control window no longer eligible')
        ix = np.array([end]); price = prices[end-WINDOW+1:end+1][None]
        return technical(price), representations(predict, values, times, ix)
    before = one(marks)
    future = marks.copy(); future.loc[future.index > origin] *= 3.
    after = one(future)
    past = marks.copy(); i = past.index.get_indexer([origin], method='pad')[0]; past.iloc[i] *= 1.5
    changed = one(past)
    missing = marks.loc[~((marks.index > origin - pd.Timedelta(days=7)) & (marks.index <= origin))]
    times, _, _, ends = windows(missing)
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(320, 5)); y = x[:, 0] - 2 * x[:, 2]
    err = np.abs(ridge(x[:240], y[:240], x[240:]) - y[240:]).mean()
    shuffled = np.abs(ridge(x[:240], rng.permutation(y[:240]), x[240:]) - y[240:]).mean()
    checks = {'future_mutation_unchanged': all(np.array_equal(a,b) for a,b in zip(before, after)),
              'past_mutation_detected': all(not np.array_equal(a,b) for a,b in zip(before, changed)),
              'missing_week_excluded': origin not in times[ends], 'planted_vs_shuffled': bool(err < .2 * shuffled)}
    if not all(checks.values()):
        raise ValueError(f'failed controls: {checks}')
    return checks


def study(name, path, predictor):
    marks = load_marks(path, name)
    times, prices, values, ix = windows(marks)
    origins, ends = times[ix], times[ix + 1]
    y = prices[ix + 1, 3] / prices[ix, 3] - 1
    tech = technical(prices[ix[:, None] + np.arange(1-WINDOW, 1)])
    checks = controls(marks, predictor, origins[ends.year == 2023][0])
    frozen = representations(predictor, values, times, ix)
    folds, losses, tested, records = [], {}, [], []
    for year, train, test, predictions in predict_folds(origins, ends, y, tech, frozen):
        tested.extend(test)
        metrics = {}
        for arm, p in predictions.items():
            error = np.abs(p - y[test]); losses.setdefault(arm, []).extend(error)
            metrics[arm] = {'mean_absolute_return_error': float(error.mean()),
                            'sign_agreement': float((np.sign(p) == np.sign(y[test])).mean())}
        folds.append({'year': year, 'train': len(train), 'test': len(test), 'last_train_target': str(ends[train[-1]].date()),
                      'first_test_origin': str(origins[test[0]].date()), 'metrics': metrics})
        records.extend({'origin': str(origins[j].date()), 'target_date': str(ends[j].date()), 'target_return': float(y[j]),
                        'predictions': {a: float(v[k]) for a,v in predictions.items()}} for k,j in enumerate(test))
    plan = make_block_bootstrap_plan(origins[tested], ends[tested], block_length=8, resamples=1000, seed=SEED)
    compared = {b: paired_bootstrap_compare(losses, plan, baseline=b) for b in ('technical', 'persistence')}
    passed = all(r['reports']['combined']['mean_loss'] <= .98 * r['reports'][b]['mean_loss'] and
                 r['reports']['combined']['difference_interval'][1] < 0 for b,r in compared.items())
    return {'source_sha256': SOURCES[name][0], 'available_windows': len(ix), 'held_out': len(tested),
            'controls': checks, 'features_sha256': hashlib.sha256(frozen.astype('<f4', copy=False).tobytes()).hexdigest(),
            'cohort_hash': plan['plan_hash'], 'folds': folds, 'comparisons': compared, 'passes_pilot_bar': bool(passed),
            'rows': records}


def main():
    from huggingface_hub import snapshot_download
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('eurusd','brent','out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    a = parser.parse_args()
    if a.out.exists():
        parser.error('output already exists')
    manifest = ROOT / 'evidence/checkpoint-manifest.json'
    modules = []
    for art, cls in zip(json.loads(manifest.read_text())['artifacts'], (Kronos, KronosTokenizer), strict=True):
        folder = Path(snapshot_download(art['repo_id'], revision=art['revision'], local_files_only=True))
        for f in art['files']:
            if f['path'] in ('config.json','model.safetensors') and digest(folder / f['path']) != f['sha256']:
                raise ValueError(f"mismatched checkpoint bytes: {art['repo_id']}/{f['path']}")
        modules.append(cls.from_pretrained(str(folder), strict=True).eval())
    predictor = KronosPredictor(*modules, device=a.device, max_context=WINDOW)
    files = ('examples/frozen_pilot.py','model/kronos.py','model/module.py','kronos_ops/paired_evidence.py','evidence/checkpoint-manifest.json')
    domains = {name: study(name, path, predictor) for name,path in [('eurusd',a.eurusd),('brent',a.brent)]}
    result = {'protocol': 'P1-7550852852', 'seed': SEED, 'device': a.device, 'hardware': torch.cuda.get_device_name() if a.device=='cuda' else 'cpu',
              'python': python_version(), 'torch': str(torch.__version__), 'numpy': np.__version__, 'pandas': pd.__version__,
              'code_and_manifest_sha256': {f: digest(ROOT/f) for f in files}, 'domains': domains,
              'passes_pilot_bar': all(d['passes_pilot_bar'] for d in domains.values()), 'promotion_authorized': False}
    with a.out.open('x') as f:
        json.dump(result, f, allow_nan=False, indent=2); f.write('\n')
    for name,d in domains.items():
        print(name, d['held_out'], 'pass' if d['passes_pilot_bar'] else 'did not pass')


if __name__ == '__main__':
    main()
