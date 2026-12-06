"""Finite study plans and append-only evidence retention, using synthetic files."""
import copy
import json
import sys

import pytest

from finetune.utils.ablation import build_training_ablation, main, record_trial_result, summarize_trials
from finetune.utils.exact_resume import file_digest


def spec():
    return {
        'base_config': {'data': {'lookback_window': 128, 'predict_window': 6},
                        'training': {'batch_size': 32, 'predictor_learning_rate': 1e-5},
                        'experiment': {'train_tokenizer': False}},
        'arms': {'sampled': {'s1_conditioning': 'sampled'},
                 'teacher': {'s1_conditioning': 'teacher_forced'}},
        'seeds': [17, 18], 'max_optimizer_steps': 72,
        'identities': {**{key: 'a' * 64 for key in ('data_sha256', 'split_sha256',
                        'evaluation_cohort_sha256', 'tokenizer_state_sha256', 'predictor_state_sha256')},
                       'code_revision': 'b' * 40},
        'evaluation': {'target': 'price', 'primary_metric': 'mae',
                       'baseline_names': ['persistence'], 'selection_region': 'development'},
    }


def test_plan_is_stable_complete_paired_and_does_not_mutate_input():
    settings = spec()
    original = copy.deepcopy(settings)
    plan = build_training_ablation(**settings)
    assert settings == original
    assert build_training_ablation(**settings) == plan
    assert plan['trial_count'] == 4 and plan['execution_status'] == 'not_run'
    assert plan['identity_status'] == 'caller_declared_hashes'
    for arm in plan['arms']:
        trials = [trial for trial in plan['trials'] if trial['arm'] == arm]
        assert [trial['seed'] for trial in trials] == [17, 18]
        assert all(trial['config']['training']['stop_after_step'] == 72 for trial in trials)
        assert all(trial['config']['training']['batch_size'] == 32 for trial in trials)
    assert len({trial['trial_id'] for trial in plan['trials']}) == 4
    settings['identities']['evaluation_cohort_sha256'] = 'c' * 64
    changed = build_training_ablation(**settings)
    assert changed['study_sha256'] != plan['study_sha256']
    assert changed['trials'][0]['trial_sha256'] != plan['trials'][0]['trial_sha256']


@pytest.mark.parametrize('change,match', [
    ({'seeds': [17, 17]}, 'seeds'), ({'seeds': [True]}, 'seeds'),
    ({'max_optimizer_steps': 0}, 'max_optimizer_steps'),
    ({'arms': {'a': {}, 'b': {'s1_conditioning': 'sampled'}}}, 'identical'),
    ({'arms': {'a': {}, 'b': {'seed': 19}}}, 'options'),
    ({'arms': {'a': {}, 'b': {'predictor_precision': 'fp16'}}}, 'predictor_precision'),
    ({'identities': {}}, 'identities'),
    ({'evaluation': {'target': 'price', 'primary_metric': 'mae', 'baseline_names': ['pretrained'],
                     'selection_region': 'development'}}, 'baseline'),
    ({'evaluation': {'target': 'price', 'primary_metric': 'mae', 'baseline_names': ['persistence'],
                     'selection_region': 'holdout'}}, 'development'),
])
def test_invalid_or_unpaired_plans_are_rejected(change, match):
    settings = {**spec(), **change}
    with pytest.raises(ValueError, match=match):
        build_training_ablation(**settings)


def test_ledger_retains_failures_missing_seeds_and_actual_artifact_hashes(tmp_path):
    plan = build_training_ablation(**spec())
    ledger = tmp_path / 'trials.jsonl'
    artifact = tmp_path / 'synthetic_result.json'
    artifact.write_text(json.dumps({'mae': .9, 'persistence_mae': 1., 'kind': 'synthetic'}))
    first = plan['trials'][0]
    recorded = record_trial_result(ledger, plan, trial_id=first['trial_id'], status='completed',
                                  metrics={'mae': .9}, baseline_metrics={'persistence': {'mae': 1.}},
                                  artifacts=[artifact], evidence_kind='synthetic')
    assert recorded['artifacts'][0]['sha256'] == file_digest(artifact)
    assert recorded['previous_record_sha256'] is None
    assert recorded['measurement_status'] == 'caller_reported_with_artifact_hashes'
    failed = record_trial_result(ledger, plan, trial_id=plan['trials'][1]['trial_id'], status='failed',
                                 reason='Synthetic CUDA unavailable fixture')
    assert failed['previous_record_sha256'] == recorded['record_sha256']
    summary = summarize_trials(ledger, plan)
    assert summary['counts'] == {'completed': 1, 'failed': 1, 'skipped': 0, 'unrecorded': 2}
    assert not summary['all_declared_trials_completed']
    assert len(summary['trials']) == plan['trial_count']
    before = ledger.read_bytes()
    with pytest.raises(ValueError, match='already recorded'):
        record_trial_result(ledger, plan, trial_id=first['trial_id'], status='skipped', reason='Try to hide failure')
    assert ledger.read_bytes() == before


@pytest.mark.parametrize('kwargs', [
    {'status': 'completed', 'metrics': {'mae': 1.}, 'baseline_metrics': {}},
    {'status': 'completed', 'metrics': {'mae': float('nan')}, 'baseline_metrics': {}},
    {'status': 'completed', 'metrics': {'mae': 1.}, 'baseline_metrics': {'persistence': {'mae': 1.}}},
    {'status': 'failed', 'metrics': {'mae': 0.}, 'reason': 'Cannot invent a successful metric'},
    {'status': 'skipped'},
])
def test_bad_results_do_not_create_ledger(tmp_path, kwargs):
    plan = build_training_ablation(**spec())
    ledger = tmp_path / 'trials.jsonl'
    with pytest.raises(ValueError):
        record_trial_result(ledger, plan, trial_id=plan['trials'][0]['trial_id'], **kwargs)
    assert not ledger.exists()


def test_manifest_and_ledger_tampering_are_detected(tmp_path):
    plan = build_training_ablation(**spec())
    changed = copy.deepcopy(plan)
    changed['max_optimizer_steps'] += 1
    with pytest.raises(ValueError, match='manifest hash mismatch'):
        summarize_trials(tmp_path / 'absent', changed)
    ledger = tmp_path / 'trials.jsonl'
    record_trial_result(ledger, plan, trial_id=plan['trials'][0]['trial_id'], status='failed', reason='fixture')
    row = json.loads(ledger.read_text())
    row['status'] = 'completed'
    ledger.write_text(json.dumps(row) + '\n')
    with pytest.raises(ValueError, match='ledger integrity'):
        summarize_trials(ledger, plan)


def test_plan_cli_never_overwrites_a_predeclared_manifest(tmp_path, monkeypatch, capsys):
    source, output = tmp_path / 'spec.json', tmp_path / 'study.json'
    source.write_text(json.dumps(spec()))
    monkeypatch.setattr(sys, 'argv', ['ablation', 'plan', '--spec', str(source), '--output', str(output)])
    main()
    assert json.loads(capsys.readouterr().out)['execution_status'] == 'not_run'
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        main()
    assert output.read_bytes() == original
