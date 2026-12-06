"""Real tiny-model schema3 validation; no downloads or held-out labels."""
import copy
import json
import logging
import math

import pytest
import torch

from finetune.utils.exact_resume import read_checkpoint_manifest, rng_state, state_digest
from finetune_csv.finetune_base_model import create_dataloaders, train_model
from finetune_csv.forecast_validation import ForecastSelection, deterministic_ce, isolated_validation, score_candidate
from model.timeframes import TIMEFRAME_NAMES
from tests.test_core_numerics import tiny_pair
from tests.test_training_multitimeframe import unified
from tests.test_training_resume import assert_equal, seed


def settings(base):
    config = copy.deepcopy(base)
    config.batch_size = 32
    config.basemodel_epochs = 3
    config.predictor_learning_rate = 0.001
    config.adam_beta1, config.adam_beta2 = 0.9, 0.95
    config.adam_weight_decay = 0.01
    config.adapter_rank = 0
    config.log_interval = 10000
    config.checkpoint_interval = 0
    config.stop_after_step = 0
    config.resume_from = None
    config.max_validation_regression = 0.05
    config.early_stopping_patience = 1
    # A selected normalized score is >=0 and <1, so a second accepted
    # improvement cannot exceed this bound. Stop after at most two epochs.
    config.early_stopping_min_delta = 1.0
    return config


def pair(config, device='cpu'):
    seed()
    model, tokenizer = tiny_pair(dropout=0.1, device=device)
    model.configure_timeframes(config.multitimeframe_manifest['timeframes'])
    return model, tokenizer


def evidence(errors, actual=100.0, identity='same', blocks=None):
    errors = [float(value) for value in errors]
    # Default: one block per origin, so synthetic draws behave like an IID bootstrap.
    blocks = list(blocks) if blocks is not None else [f'b{index}' for index in range(len(errors))]
    return dict(mae=sum(errors) / len(errors), origin_count=len(errors), errors=errors, blocks=blocks,
                error_sum=sum(errors), mean_abs_actual_terminal_close=actual, input_identity=identity)


def scored(baseline, persistence, candidate, max_regression=0.05):
    return score_candidate(baseline, persistence, candidate, max_regression=max_regression,
                           macro_min_origins=32, resamples=400, seed=17)


def cohort(evidenced=(10.0,) * 40, sparse=(10.0,) * 2, shared_blocks=False):
    # As measured on XAUUSD, last-close persistence beats the untouched pretrained reference.
    def blocks(name, count):
        return [f'w{index}' if shared_blocks else f'{name}-w{index}' for index in range(count)]
    baseline = {name: evidence(sparse if name in ('W1', 'MN1') else evidenced,
                               blocks=blocks(name, 2 if name in ('W1', 'MN1') else len(evidenced)))
                for name in TIMEFRAME_NAMES}
    persistence = {name: evidence([9.0] * item['origin_count'], blocks=item['blocks']) for name, item in baseline.items()}
    return baseline, persistence


def test_shared_week_blocks_keep_cross_timeframe_covariance_in_the_macro_interval():
    noisy = [1.0] * 20 + [17.0] * 20
    # Independent blocks: seven identical timeframes average their noise away.
    baseline, persistence = cohort()
    candidate = {name: evidence(noisy if item['origin_count'] == 40 else [9.5, 9.5], blocks=item['blocks'])
                 for name, item in baseline.items()}
    independent = scored(baseline, persistence, candidate)
    # Shared blocks: every timeframe moves together, so the macro interval is as wide as one timeframe.
    baseline, persistence = cohort(shared_blocks=True)
    candidate = {name: evidence(noisy if item['origin_count'] == 40 else [9.5, 9.5], blocks=item['blocks'])
                 for name, item in baseline.items()}
    joint = scored(baseline, persistence, candidate)
    assert independent['score'] == joint['score'] == pytest.approx(0.9)
    width = lambda report: report['score_ci95'][1] - report['score_ci95'][0]
    assert width(joint) > 2 * width(independent)
    assert joint['score_ci95'][1] >= 1.0 and not joint['eligible']
    assert joint['bootstrap'] == {'kind': 'paired ISO-week block bootstrap', 'blocks': 40, 'resamples': 400}
    single = joint['per_timeframe']['M1']['score_ci95']
    assert joint['score_ci95'] == pytest.approx(single)


def test_only_evidenced_timeframes_gate_and_exploratory_regressions_only_warn():
    baseline, persistence = cohort()
    candidate = {name: evidence([1.0] * item['origin_count'], blocks=item['blocks']) for name, item in baseline.items()}
    candidate['MN1'] = evidence([11.0, 11.0], blocks=baseline['MN1']['blocks'])
    report = scored(baseline, persistence, candidate)
    assert report['scored_timeframes'] == [name for name in TIMEFRAME_NAMES if name not in ('W1', 'MN1')]
    assert report['exploratory_timeframes'] == ['W1', 'MN1']
    assert report['score'] == pytest.approx(0.1) and report['score_ci95'] == pytest.approx([0.1, 0.1])
    assert report['eligible'] and not report['rejections']
    assert any(reason.startswith('MN1') for reason in report['warnings'])
    assert report['per_timeframe']['MN1']['score'] == pytest.approx(1.1) and not report['per_timeframe']['MN1']['scored']
    assert report['beats_persistence'] and report['persistence_score'] == pytest.approx(1 / 9)
    assert report['per_timeframe']['M1']['wins_vs_pretrained'] == 40


def test_significant_regression_vetoes_but_noisy_regression_only_warns():
    baseline, persistence = cohort()
    candidate = {name: evidence([9.0] * item['origin_count'], blocks=item['blocks']) for name, item in baseline.items()}
    candidate['H4'] = evidence([11.0] * 40, blocks=baseline['H4']['blocks'])
    report = scored(baseline, persistence, candidate)
    assert not report['eligible']
    assert report['rejections'] == ['H4: significant relative MAE regression exceeds 0.05']
    # The same mean regression spread across a noisy vector no longer has a CI95 above the limit.
    noisy = [1.0] * 20 + [21.0] * 20
    candidate['H4'] = evidence(noisy, blocks=baseline['H4']['blocks'])
    report = scored(baseline, persistence, candidate)
    assert report['per_timeframe']['H4']['score'] == pytest.approx(1.1)
    assert report['per_timeframe']['H4']['score_ci95'][0] < 1.05 < report['per_timeframe']['H4']['score_ci95'][1]
    assert report['eligible'] and any(reason.startswith('H4') for reason in report['warnings'])


def test_macro_improvement_must_be_significant_not_just_below_one():
    baseline, persistence = cohort()
    # Identical model: every ratio is exactly one, so nothing can be accepted.
    report = scored(baseline, persistence, copy.deepcopy(baseline))
    assert report['score'] == 1.0 and not report['eligible']
    assert report['rejections'] == ['Macro relative MAE does not improve untouched pretrained baseline']
    # Mean improvement below one whose bootstrap interval still reaches one is rejected as noise.
    candidate = {name: evidence([2.0] * 20 + [17.0] * 20, blocks=item['blocks']) for name, item in baseline.items()}
    candidate.update({name: evidence([9.5, 9.5], blocks=baseline[name]['blocks']) for name in ('W1', 'MN1')})
    report = scored(baseline, persistence, candidate)
    assert report['score'] == pytest.approx(0.95) and report['score_ci95'][1] >= 1.0
    assert not report['eligible'] and report['rejections'] == ['Macro improvement is not significant: CI95 upper bound reaches 1']
    assert not report['beats_persistence']


def test_zero_error_references_use_a_disclosed_positive_floor():
    baseline = {name: evidence([0.0] * 40, actual=0.0 if name == 'MN1' else 100.0) for name in TIMEFRAME_NAMES}
    persistence = copy.deepcopy(baseline)
    report = scored(baseline, persistence, copy.deepcopy(baseline))
    assert report['score'] == 1.0 and not report['eligible']
    candidate = copy.deepcopy(baseline)
    candidate['M1'] = evidence([1.0] * 40)
    assert not scored(baseline, persistence, candidate)['eligible']


@pytest.mark.parametrize('change', ['missing', 'nonfinite', 'identity', 'count', 'vector', 'persistence'])
def test_missing_or_incomparable_forecast_evidence_is_not_a_fallback(change):
    baseline, persistence = cohort()
    candidate = {name: evidence([3.0] * item['origin_count'], blocks=item['blocks']) for name, item in baseline.items()}
    if change == 'missing':
        del candidate['MN1']
    elif change == 'nonfinite':
        candidate['M1']['errors'][0] = float('nan')
    elif change == 'identity':
        candidate['M1']['input_identity'] = 'different'
    elif change == 'count':
        candidate['M1']['origin_count'] = 1
    elif change == 'vector':
        candidate['M1']['errors'] = candidate['M1']['errors'][:-1]
    else:
        persistence['M1']['input_identity'] = 'different'
    with pytest.raises(ValueError):
        scored(baseline, persistence, candidate)


def test_no_evidenced_timeframe_fails_instead_of_scoring_sparse_cohorts():
    baseline = {name: evidence([10.0, 10.0]) for name in TIMEFRAME_NAMES}
    persistence = copy.deepcopy(baseline)
    with pytest.raises(ValueError, match='32 validation origins'):
        scored(baseline, persistence, copy.deepcopy(baseline))


def test_live_baseline_initial_rejection_rng_modes_and_full_context(unified, tmp_path):
    *_, config = unified
    config = settings(config)
    _, _, _, _, _, _ = create_dataloaders(config)
    model, tokenizer = pair(config)
    model.train()
    model.head.eval()  # Mixed module modes must also survive diagnostics.
    modes = [module.training for module in model.modules()]
    before = rng_state()
    digest = state_digest(model)
    seen_lengths = []
    def context_hook(module, args):
        seen_lengths.append(args[0][0].shape[1])
    hook = model.embedding.register_forward_pre_hook(context_hook)
    try:
        selection = ForecastSelection(config, model, tokenizer, torch.device('cpu'), tmp_path / 'report')
        assert not selection.evaluate(model, tokenizer, epoch=0, step=0)
    finally:
        hook.remove()
    assert_equal(before, rng_state())
    assert state_digest(model) == digest
    assert [module.training for module in model.modules()] == modes
    report = selection.report
    assert report['status'] == 'rejected' and report['best_score'] is None
    assert report['policy'] == 'validation-price-v2' and report['history'][0]['score'] == 1.0
    assert report['history'][0]['persistence_score'] > 0
    assert set(report['baseline']['per_timeframe']) == set(TIMEFRAME_NAMES) == set(report['persistence'])
    assert max(seen_lengths) == config.lookback_window + config.predict_window - 1
    for name, metrics in report['baseline']['per_timeframe'].items():
        count = len(config.multitimeframe_manifest['validation_cohort']['frames'][name]['forecast_origins'])
        assert metrics['origin_count'] == count == len(metrics['errors'])
        assert metrics['error_sum'] == pytest.approx(metrics['mae'] * count)
        assert report['persistence'][name]['input_identity'] == metrics['input_identity']
        assert report['history'][0]['per_timeframe'][name]['scored'] == (count >= 32)
    assert report['history'][0]['scored_timeframes']
    selection.evaluate(model, tokenizer, epoch=1, step=9)
    assert selection.report['stopped_early']
    assert selection.report['epochs_without_improvement'] == 1
    assert not (tmp_path / 'report' / 'best_model').exists()
    assert json.loads((tmp_path / 'report' / 'selection.json').read_text()) == selection.report
    restored = ForecastSelection(config, model, tokenizer, torch.device('cpu'), tmp_path / 'restored')
    restored.restore(selection.report)
    assert restored.report == selection.report


def test_teacher_forced_ce_matches_real_logits_and_preserves_rng(unified):
    *_, config = unified
    config = settings(config)
    _, loader, _, _, _, _ = create_dataloaders(config)
    model, tokenizer = pair(config)
    model.train()
    before = rng_state()
    actual = deterministic_ce(model, tokenizer, loader, 'cpu')
    assert_equal(before, rng_state())
    assert model.training
    assert actual == deterministic_ce(model, tokenizer, loader, 'cpu')
    total, count = 0.0, 0
    with isolated_validation(model, tokenizer):
        for x, stamps, excluded in loader:
            first, second = tokenizer.encode(x, half=True)
            logits = model(first[:, :-1], second[:, :-1], stamps[:, :-1],
                           use_teacher_forcing=True, s1_targets=first[:, 1:])
            owned = int((~excluded[:, 1:]).sum())
            loss = model.head.compute_loss(*logits, first[:, 1:], second[:, 1:], padding_mask=excluded[:, 1:])[0]
            total += loss.item() * owned
            count += owned
    assert actual[0] == total and actual[1] == count
    assert set(actual[2]) == set(TIMEFRAME_NAMES)
    assert sum(item[1] for item in actual[2].values()) == count


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='Requires real CUDA'))])
def test_full_training_mid_epoch_resume_and_earlystop_are_exact(unified, tmp_path, device):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    *_, config = unified
    config = settings(config)

    def run(name, resume=None, stop=0):
        cfg = copy.deepcopy(config)
        cfg.resume_from = str(resume) if resume is not None else None
        cfg.stop_after_step = stop
        model, tokenizer = pair(cfg, device)
        tokenizer_before = state_digest(tokenizer)
        initial_model = state_digest(model)
        output = tmp_path / name
        with sdpa_kernel(SDPBackend.MATH):
            best = train_model(model, tokenizer, torch.device(device), cfg, str(output), logging.getLogger(name))
        assert all(parameter.requires_grad for parameter in model.parameters())
        assert not any(parameter.requires_grad for parameter in tokenizer.parameters())
        assert tokenizer_before == state_digest(tokenizer)
        assert initial_model != state_digest(model)
        directory, manifest = read_checkpoint_manifest(output / 'resume')
        state = torch.load(directory / 'rank-0.pt', map_location='cpu', weights_only=True)
        assert_equal(state['rng'], rng_state())
        assert state['scheduler']['total_steps'] == 27  # Original three-epoch horizon, never shortened.
        report = json.loads((output / 'selection.json').read_text())
        assert report == state['metrics']['forecast_selection']
        if report['best_score'] is None:
            assert math.isinf(best) and not manifest['best_artifacts']
            assert not (output / 'best_model').exists()
        else:
            assert best == report['best_score'] and manifest['best_artifacts']
            selected = next(entry for entry in report['history'] if entry['epoch'] == report['selected_epoch'])
            assert selected['accepted'] and selected['step'] == report['selected_step']
        return directory, manifest, state, report

    full = run('full')
    paused = run('paused', stop=4)
    resumed = run('resumed', resume=paused[0])
    for key in ('model', 'optimizer', 'scheduler', 'rng', 'cursor', 'best', 'metrics', 'identity_sha256'):
        assert_equal(full[2][key], resumed[2][key])
    assert full[1]['best_artifacts'] == resumed[1]['best_artifacts']
    assert full[3]['stopped_early'] and full[3]['epochs_completed'] <= 2
    # Resuming a committed stopped epoch must not run another optimizer update.
    completed = run('stopped-resume', resume=full[0])
    assert_equal(full[2], completed[2])
    assert full[1]['best_artifacts'] == completed[1]['best_artifacts']


def test_selected_weights_survive_later_updates_and_resume(unified, tmp_path, monkeypatch):
    from safetensors.torch import load_file

    *_, config = unified
    config = settings(config)
    config.basemodel_epochs = 2
    config.early_stopping_patience = 0
    config.early_stopping_min_delta = 0.0
    evaluate = ForecastSelection.evaluate

    # A controlled price oracle isolates artifact retention from model quality.
    # Optimizer updates, selection, snapshots, export and resume remain real.
    def measure(self, model, tokenizer):
        epoch = getattr(self, '_test_epoch', 0)
        error = 8.0 if epoch == 1 else 9.0 if epoch == 2 else 10.0
        return {name: evidence([error] * control['origin_count'], actual=control['mean_abs_actual_terminal_close'],
                               identity=control['input_identity'], blocks=control['blocks'])
                for name, control in self.persistence.items()}

    def evaluate_epoch(self, model, tokenizer, *, epoch, step, **kwargs):
        self._test_epoch = epoch
        return evaluate(self, model, tokenizer, epoch=epoch, step=step, **kwargs)

    monkeypatch.setattr(ForecastSelection, '_forecast', measure)
    monkeypatch.setattr(ForecastSelection, 'evaluate', evaluate_epoch)

    def run(name, resume=None, stop=0):
        cfg = copy.deepcopy(config)
        cfg.resume_from = str(resume) if resume else None
        cfg.stop_after_step = stop
        model, tokenizer = pair(cfg)
        selected = {}

        def progress(value):
            if value['epoch_end'] and value['epoch'] == 1:
                selected.update({key: tensor.detach().clone() for key, tensor in model.state_dict().items()})

        output = tmp_path / name
        train_model(model, tokenizer, torch.device('cpu'), cfg, str(output), logging.getLogger(name),
                    progress_callback=progress)
        directory, manifest = read_checkpoint_manifest(output / 'resume')
        report = json.loads((output / 'selection.json').read_text())
        return model.state_dict(), selected, load_file(output / 'best_model' / 'model.safetensors'), directory, report

    final, selected, exported, _, report = run('continuous')
    assert (report['selected_epoch'], report['selected_step'], report['epochs_completed']) == (1, 9, 2)
    assert_equal(selected, exported)
    assert any(not torch.equal(final[key], selected[key]) for key in selected)
    _, _, paused_export, resume, paused_report = run('paused-after-selection', stop=10)
    assert paused_report['selected_epoch'] == 1
    assert_equal(selected, paused_export)
    resumed_final, _, resumed_export, _, resumed_report = run('resumed-after-selection', resume=resume)
    assert_equal(final, resumed_final)
    assert_equal(selected, resumed_export)
    assert report == resumed_report


def test_constant_schedule_interval_selection_partial_freeze_and_exact_resume(unified, tmp_path, monkeypatch):
    from safetensors.torch import load_file

    *_, config = unified
    config = settings(config)
    config.basemodel_epochs = 2
    config.early_stopping_patience = 0
    config.early_stopping_min_delta = 0.0
    config.lr_schedule = 'constant'
    config.validation_interval_steps = 4
    config.trainable_layers = 1
    evaluate = ForecastSelection.evaluate
    # Oracle keyed by optimizer step: the mid-epoch candidate at step 8 is the best.
    oracle = {0: 10.0, 4: 8.0, 8: 7.0, 9: 9.0, 12: 9.5, 16: 9.5, 18: 9.5}

    def measure(self, model, tokenizer):
        error = oracle[getattr(self, '_test_step', 0)]
        return {name: evidence([error] * control['origin_count'], actual=control['mean_abs_actual_terminal_close'],
                               identity=control['input_identity'], blocks=control['blocks'])
                for name, control in self.persistence.items()}

    def evaluate_step(self, model, tokenizer, *, epoch, step, **kwargs):
        self._test_step = step
        return evaluate(self, model, tokenizer, epoch=epoch, step=step, **kwargs)

    monkeypatch.setattr(ForecastSelection, '_forecast', measure)
    monkeypatch.setattr(ForecastSelection, 'evaluate', evaluate_step)

    def run(name, resume=None, stop=0):
        cfg = copy.deepcopy(config)
        cfg.resume_from = str(resume) if resume else None
        cfg.stop_after_step = stop
        model, tokenizer = pair(cfg)
        frozen_before = {key: tensor.detach().clone() for key, tensor in model.embedding.state_dict().items()}
        captured = {}

        def progress(value):
            if value['optimizer_step'] == 8 and not captured:
                captured.update({key: tensor.detach().clone() for key, tensor in model.state_dict().items()})

        output = tmp_path / name
        train_model(model, tokenizer, torch.device('cpu'), cfg, str(output), logging.getLogger(name),
                    progress_callback=progress)
        directory, _ = read_checkpoint_manifest(output / 'resume')
        state = torch.load(directory / 'rank-0.pt', map_location='cpu', weights_only=True)
        report = json.loads((output / 'selection.json').read_text())
        return model, frozen_before, captured, state, report, output

    model, frozen_before, captured, state, report, output = run('continuous')
    assert (report['selected_epoch'], report['selected_step'], report['epochs_completed']) == (1, 8, 2)
    assert [(entry['step'], entry['partial']) for entry in report['history']] == [
        (0, False), (4, True), (8, True), (9, False), (12, True), (16, True), (18, False)]
    # Epoch 1 improved mid-epoch, so only epoch 2 counts against patience.
    assert report['epochs_without_improvement'] == 1 and not report['stopped_early']
    assert_equal(captured, load_file(output / 'best_model' / 'model.safetensors'))
    assert any(not torch.equal(model.state_dict()[key], captured[key]) for key in captured)
    # Partial freeze: token embeddings never move, the trainable block and heads do.
    assert_equal(frozen_before, {key: tensor for key, tensor in model.embedding.state_dict().items()})
    assert not any(parameter.requires_grad for parameter in model.embedding.parameters())
    assert all(parameter.requires_grad for parameter in model.transformer[-1].parameters())
    assert all(parameter.requires_grad for parameter in model.head.parameters())
    # Constant schedule: exact-resume horizon recorded and the peak held at the end.
    assert state['scheduler']['total_steps'] == 18
    assert state['scheduler']['_last_lr'] == [config.predictor_learning_rate]
    _, _, _, paused_state, paused_report, _ = run('paused', stop=6)
    assert paused_report['selected_step'] == 4 and paused_state['cursor']['step'] == 6
    resumed_model, _, _, resumed_state, resumed_report, resumed_output = run('resumed', resume=(output.parent / 'paused' / 'resume'))
    for key in ('model', 'optimizer', 'scheduler', 'cursor', 'best', 'metrics'):
        assert_equal(state[key], resumed_state[key])
    assert report == resumed_report
    assert_equal(load_file(output / 'best_model' / 'model.safetensors'),
                 load_file(resumed_output / 'best_model' / 'model.safetensors'))


def test_pretrained_baseline_cache_is_reused_only_for_identical_inputs(unified, tmp_path, monkeypatch):
    *_, config = unified
    config = settings(config)
    config.baseline_cache_dir = str(tmp_path / 'cache')
    model, tokenizer = pair(config)
    calls = []
    forecast = ForecastSelection._forecast

    def counted(self, live_model, live_tokenizer):
        calls.append(state_digest(live_model))
        return forecast(self, live_model, live_tokenizer)

    monkeypatch.setattr(ForecastSelection, '_forecast', counted)
    first = ForecastSelection(config, model, tokenizer, torch.device('cpu'), tmp_path / 'first')
    assert len(calls) == 1 and len(list((tmp_path / 'cache').glob('*.json'))) == 1
    second = ForecastSelection(config, model, tokenizer, torch.device('cpu'), tmp_path / 'second')
    assert len(calls) == 1 and second.baseline == first.baseline
    # A damaged cache body recomputes instead of trusting the file.
    path = next((tmp_path / 'cache').glob('*.json'))
    stored = json.loads(path.read_text())
    stored['baseline']['per_timeframe']['M1']['mae'] += 1.0
    path.write_text(json.dumps(stored))
    third = ForecastSelection(config, model, tokenizer, torch.device('cpu'), tmp_path / 'third')
    assert len(calls) == 2 and third.baseline == first.baseline
    # Different weights never hit the same entry.
    with torch.no_grad():
        model.head.proj_s1.weight.add_(0.5)
    ForecastSelection(config, model, tokenizer, torch.device('cpu'), tmp_path / 'fourth')
    assert len(calls) == 3 and len(list((tmp_path / 'cache').glob('*.json'))) == 2


def test_partial_freeze_keeps_only_top_blocks_and_rejects_invalid_depth():
    from finetune_csv.finetune_base_model import freeze_lower_layers
    from model import Kronos

    model = Kronos(s1_bits=2, s2_bits=2, n_layers=3, d_model=16, n_heads=4, ff_dim=32,
                   ffn_dropout_p=0.0, attn_dropout_p=0.0, resid_dropout_p=0.0, token_dropout_p=0.0, learn_te=True)
    model.configure_timeframes(list(TIMEFRAME_NAMES))
    freeze_lower_layers(model, 2, logging.getLogger('freeze'))
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert not any(name.startswith(('embedding.', 'transformer.0.')) for name in trainable)
    assert all(any(name.startswith(prefix) for name in trainable)
               for prefix in ('transformer.1.', 'transformer.2.', 'norm.', 'dep_layer.', 'head.', 'time_emb.', 'timeframe_embedding.'))
    model.requires_grad_(True)
    freeze_lower_layers(model, 0, logging.getLogger('freeze'))
    assert all(parameter.requires_grad for parameter in model.parameters())
    for depth in (4, -1, 1.0, True):
        with pytest.raises(ValueError):
            freeze_lower_layers(model, depth, logging.getLogger('freeze'))


def test_validation_exception_restores_rng_and_mixed_module_modes():
    model, tokenizer = tiny_pair(dropout=0.1)
    model.train()
    model.head.eval()
    modes = [module.training for module in model.modules()]
    before = rng_state()
    with pytest.raises(RuntimeError, match='inference failed'):
        with isolated_validation(model, tokenizer):
            torch.rand(7)
            raise RuntimeError('inference failed')
    assert_equal(before, rng_state())
    assert [module.training for module in model.modules()] == modes
