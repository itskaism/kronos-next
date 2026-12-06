"""Predeclare paired training trials and retain every result in a hash-chained ledger.

This module plans experiments and records supplied evidence. It does not train,
select a winner, verify caller-declared data rights or claim predictive skill.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import re

from .adapters import resolve_adapter_filters
from .exact_resume import file_digest, json_digest
from .predictor_options import resolve_predictor_precision, resolve_s1_conditioning
from .token_cache import resolve_token_cache

_HASH = re.compile(r'[0-9a-f]{64}')
_NAME = re.compile(r'[a-z][a-z0-9_]{0,47}')
_OPTIONS = {
    's1_conditioning', 'predictor_precision', 'adapter_rank', 'adapter_alpha',
    'adapter_targets', 'adapter_layers', 'token_cache_max_bytes',
    'token_cache_max_entries', 'predictor_learning_rate',
}
_REQUIRED_IDENTITIES = {
    'data_sha256', 'split_sha256', 'evaluation_cohort_sha256',
    'tokenizer_state_sha256', 'predictor_state_sha256',
}
_BASELINES = {'price': 'persistence', 'direction': 'train_up_rate',
              'volatility': 'log_har', 'quantiles': 'historical_quantiles'}


def _finite_metrics(value, name):
    if not isinstance(value, dict) or any(
            type(key) is not str or not key or type(number) not in (int, float)
            or not math.isfinite(number) for key, number in value.items()):
        raise ValueError(f'{name} must map metric names to finite numbers')


def _resolved_training(values):
    result = copy.deepcopy(values)
    result['s1_conditioning'] = resolve_s1_conditioning(result)
    result['predictor_precision'] = resolve_predictor_precision(result)
    result['adapter_targets'], result['adapter_layers'] = resolve_adapter_filters(result)
    result['token_cache_max_bytes'], result['token_cache_max_entries'] = resolve_token_cache(result)
    rank, alpha = result.get('adapter_rank', 0), result.get('adapter_alpha', 1.)
    if type(rank) is not int or rank < 0 or type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('adapter_rank and adapter_alpha must be valid nonnegative-rank/positive-alpha settings')
    if not rank and (result['adapter_targets'] is not None or result['adapter_layers'] is not None):
        raise ValueError('Adapter filters require positive adapter_rank')
    result.update(adapter_rank=rank, adapter_alpha=alpha)
    if 'predictor_learning_rate' in result:
        rate = result['predictor_learning_rate']
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
            raise ValueError('predictor_learning_rate must be finite and positive')
    return result


def build_training_ablation(*, base_config, arms, seeds, identities, evaluation, max_optimizer_steps):
    """Build a finite, paired arm×seed plan; all provenance hashes are explicit."""
    if not isinstance(base_config, dict) or not isinstance(base_config.get('training', {}), dict):
        raise ValueError('base_config must contain a training object')
    if not isinstance(arms, dict) or not 2 <= len(arms) <= 32:
        raise ValueError('Declare between two and 32 named arms')
    if (not isinstance(seeds, list) or not seeds or len(seeds) > 32
            or any(type(seed) is not int or not 0 <= seed < 2 ** 63 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('seeds must be a nonempty distinct list of up to 32 nonnegative integers')
    if type(max_optimizer_steps) is not int or max_optimizer_steps <= 0:
        raise ValueError('max_optimizer_steps must be a positive integer')
    if not isinstance(identities, dict) or not _REQUIRED_IDENTITIES <= identities.keys():
        raise ValueError('Declare exact data, split, cohort, tokenizer and predictor identities')
    if any(type(identities[key]) is not str or not _HASH.fullmatch(identities[key]) for key in _REQUIRED_IDENTITIES):
        raise ValueError('Provenance SHA-256 values must be 64 lowercase hex digits')
    revision = identities.get('code_revision')
    if type(revision) is not str or not re.fullmatch(r'[0-9a-f]{40,64}', revision):
        raise ValueError('Declare a full code_revision, not a moving branch name')
    if not isinstance(evaluation, dict) or evaluation.get('target') not in _BASELINES:
        raise ValueError('evaluation.target must be price, direction, volatility or quantiles')
    baseline_names = evaluation.get('baseline_names')
    if (not isinstance(baseline_names, list) or not baseline_names
            or any(type(name) is not str or not name for name in baseline_names)
            or len(set(baseline_names)) != len(baseline_names)
            or _BASELINES[evaluation['target']] not in baseline_names):
        raise ValueError('Declare distinct baseline_names including the target-required simple baseline')
    if type(evaluation.get('primary_metric')) is not str or not evaluation['primary_metric']:
        raise ValueError('Declare one primary_metric before running trials')
    if evaluation.get('selection_region') != 'development':
        raise ValueError('Ablation selection must use development, never final holdout results')
    base = copy.deepcopy(base_config)
    if base.get('experiment', {}).get('train_tokenizer', False):
        raise ValueError('This ablation requires one fixed frozen tokenizer across arms')
    baseline_training = base.get('training', {})
    if baseline_training.get('resume_from'):
        raise ValueError('Each trial starts from the declared base, not another trial resume')
    trials, distinct = [], set()
    for name, overrides in sorted(arms.items()):
        if type(name) is not str or not _NAME.fullmatch(name):
            raise ValueError('Arm names must be short lowercase identifiers')
        if not isinstance(overrides, dict) or not set(overrides) <= _OPTIONS:
            raise ValueError('Arms may change only declared predictor training options')
        training = _resolved_training({**baseline_training, **overrides})
        # Seeds and the optimizer budget are paired across arms, not tuned axes.
        training.pop('seed', None)
        training['stop_after_step'] = max_optimizer_steps
        signature = json_digest(training)
        if signature in distinct:
            raise ValueError('Two arms resolve to identical training settings')
        distinct.add(signature)
        for seed in seeds:
            config = copy.deepcopy(base)
            config['training'] = {**training, 'seed': seed}
            config.setdefault('experiment', {})['train_tokenizer'] = False
            payload = {'arm': name, 'seed': seed, 'config': config, 'identities': identities,
                       'evaluation': evaluation, 'max_optimizer_steps': max_optimizer_steps}
            trial_hash = json_digest(payload)
            trials.append({'trial_id': trial_hash[:24], 'trial_sha256': trial_hash,
                           'arm': name, 'seed': seed, 'config': config, 'status': 'planned'})
    manifest = {
        'schema_version': 1, 'kind': 'paired_predictor_training_ablation',
        'identity_status': 'caller_declared_hashes', 'execution_status': 'not_run',
        'identities': copy.deepcopy(identities), 'evaluation': copy.deepcopy(evaluation),
        'max_optimizer_steps': max_optimizer_steps, 'seeds': list(seeds),
        'arms': sorted(arms), 'trial_count': len(trials), 'trials': trials,
        'selection_policy': 'retain_all_declared_seeds_and_failures; no automatic winner',
    }
    manifest['study_sha256'] = json_digest(manifest)
    return manifest


def _verify_manifest(manifest):
    if (not isinstance(manifest, dict) or manifest.get('schema_version') != 1
            or manifest.get('kind') != 'paired_predictor_training_ablation'):
        raise ValueError('Unsupported ablation manifest')
    payload = {key: value for key, value in manifest.items() if key != 'study_sha256'}
    if manifest.get('study_sha256') != json_digest(payload):
        raise ValueError('Ablation manifest hash mismatch')


def _read_ledger(stream, manifest):
    stream.seek(0)
    records, seen, previous = [], set(), None
    known = {trial['trial_id'] for trial in manifest['trials']}
    for line in stream:
        record = json.loads(line)
        digest = record.get('record_sha256')
        body = {key: value for key, value in record.items() if key != 'record_sha256'}
        if (digest != json_digest(body) or record.get('previous_record_sha256') != previous
                or record.get('study_sha256') != manifest['study_sha256']
                or record.get('trial_id') not in known or record['trial_id'] in seen):
            raise ValueError('Trial ledger integrity, study or duplicate-trial mismatch')
        seen.add(record['trial_id'])
        records.append(record)
        previous = digest
    return records


def record_trial_result(ledger_path, manifest, *, trial_id, status, metrics=None,
                        baseline_metrics=None, artifacts=(), reason=None,
                        resources=None, evidence_kind='synthetic'):
    """Append one terminal outcome under a file lock, retaining failed trials."""
    import fcntl
    _verify_manifest(manifest)
    trial = next((item for item in manifest['trials'] if item['trial_id'] == trial_id), None)
    if trial is None or status not in ('completed', 'failed', 'skipped'):
        raise ValueError('Declare a known trial and completed, failed or skipped status')
    if evidence_kind not in ('synthetic', 'market'):
        raise ValueError('evidence_kind must explicitly distinguish synthetic and market results')
    metrics, baseline_metrics = metrics or {}, baseline_metrics or {}
    _finite_metrics(metrics, 'metrics')
    if not isinstance(baseline_metrics, dict):
        raise ValueError('baseline_metrics must be an object')
    for name, values in baseline_metrics.items():
        _finite_metrics(values, f'baseline_metrics.{name}')
    if status == 'completed':
        primary = manifest['evaluation']['primary_metric']
        if (primary not in metrics
                or set(baseline_metrics) != set(manifest['evaluation']['baseline_names'])
                or any(primary not in values for values in baseline_metrics.values())):
            raise ValueError('Completed results require the primary metric and every declared baseline')
        if not artifacts:
            raise ValueError('Completed results require at least one real local evidence artifact')
    elif metrics or baseline_metrics or type(reason) is not str or not reason.strip():
        raise ValueError('Failed/skipped trials require a reason and no invented performance metrics')
    inventory = []
    for artifact in artifacts:
        path = Path(artifact).resolve(strict=True)
        if not path.is_file():
            raise ValueError('Evidence artifacts must be regular local files')
        inventory.append({'path': str(path), 'sha256': file_digest(path), 'bytes': path.stat().st_size})
    outcome = {'study_sha256': manifest['study_sha256'], 'trial_id': trial_id,
               'trial_sha256': trial['trial_sha256'], 'arm': trial['arm'], 'seed': trial['seed'],
               'status': status, 'metrics': metrics, 'baseline_metrics': baseline_metrics,
               'artifacts': inventory, 'reason': reason, 'resources': resources or {},
               'evidence_kind': evidence_kind, 'measurement_status': 'caller_reported_with_artifact_hashes'}
    json_digest(outcome)  # Reject non-JSON/nonfinite resource metadata before opening the ledger.
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+', encoding='utf-8') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        records = _read_ledger(stream, manifest)
        if any(record['trial_id'] == trial_id for record in records):
            raise ValueError('Trial already recorded; a terminal outcome cannot be overwritten')
        outcome['previous_record_sha256'] = records[-1]['record_sha256'] if records else None
        outcome['record_sha256'] = json_digest(outcome)
        stream.seek(0, os.SEEK_END)
        stream.write(json.dumps(outcome, sort_keys=True, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    return outcome


def summarize_trials(ledger_path, manifest):
    """List missing/failed seeds without ranking a partially observed grid."""
    import fcntl
    _verify_manifest(manifest)
    path = Path(ledger_path)
    records = []
    if path.exists():
        with path.open(encoding='utf-8') as stream:
            fcntl.flock(stream, fcntl.LOCK_SH)
            records = _read_ledger(stream, manifest)
    by_id = {record['trial_id']: record for record in records}
    rows = [{**{key: trial[key] for key in ('trial_id', 'arm', 'seed')},
             'status': by_id.get(trial['trial_id'], {}).get('status', 'unrecorded')}
            for trial in manifest['trials']]
    return {'study_sha256': manifest['study_sha256'], 'trial_count': len(rows), 'trials': rows,
            'counts': {status: sum(row['status'] == status for row in rows)
                       for status in ('completed', 'failed', 'skipped', 'unrecorded')},
            'all_declared_trials_completed': all(row['status'] == 'completed' for row in rows),
            'quality_claim': 'none; use paired held-out evidence and selection-aware inference'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    plan = commands.add_parser('plan', help='Write a declared study; does not launch training')
    plan.add_argument('--spec', required=True)
    plan.add_argument('--output', required=True)
    for name in ('record', 'summary'):
        command = commands.add_parser(name)
        command.add_argument('--manifest', required=True)
        command.add_argument('--ledger', required=True)
        if name == 'record':
            command.add_argument('--result', required=True)
    args = parser.parse_args()
    if args.command == 'plan':
        manifest = build_training_ablation(**json.loads(Path(args.spec).read_text()))
        output = Path(args.output)
        with output.open('x', encoding='utf-8') as stream:
            stream.write(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + '\n')
        print(json.dumps({'study_sha256': manifest['study_sha256'], 'trial_count': manifest['trial_count'],
                          'execution_status': 'not_run'}))
    else:
        manifest = json.loads(Path(args.manifest).read_text())
        if args.command == 'record':
            result = record_trial_result(args.ledger, manifest, **json.loads(Path(args.result).read_text()))
        else:
            result = summarize_trials(args.ledger, manifest)
        print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
