"""Real tiny-model objective controls; no pretrained weights or training claims."""
import json
from types import SimpleNamespace

import pytest
import torch

from finetune.utils.adapters import export_inference
from finetune.utils.exact_resume import ExactResume, file_digest
from finetune.utils.predictor_options import bind_predictor_options, predictor_forward, resolve_s1_conditioning
from tests.test_core_numerics import tiny_pair


@pytest.mark.parametrize('value', [None, '', 'scheduled', True, 1, ['sampled']])
def test_invalid_policy_fails_before_training(value):
    with pytest.raises(ValueError, match='s1_conditioning'):
        resolve_s1_conditioning({'s1_conditioning': value})


def inputs(model):
    first = torch.randint(0, 2 ** model.s1_bits, (2, 5))
    second = torch.randint(0, 2 ** model.s2_bits, (2, 5))
    return first[:, :-1], second[:, :-1], torch.ones(2, 4, 5), first[:, 1:]


def test_sampled_default_preserves_legacy_forward_and_rng():
    model, _ = tiny_pair(dropout=0.)
    model.eval()
    data = inputs(model)
    config = {}
    policy = bind_predictor_options(model, config)
    assert policy == config['s1_conditioning'] == 'sampled'
    state = torch.get_rng_state()
    expected = model(*data[:3])
    expected_rng = torch.get_rng_state()
    torch.set_rng_state(state)
    actual = predictor_forward(model, *data, policy=policy)
    for left, right in zip(expected, actual):
        assert torch.equal(left, right)
    assert torch.equal(expected_rng, torch.get_rng_state())


def test_teacher_forced_matches_chain_likelihood_without_sampling(monkeypatch):
    model, _ = tiny_pair(dropout=0.)
    model.eval()
    data = inputs(model)
    expected = model(*data[:3], use_teacher_forcing=True, s1_targets=data[3])
    def unexpected_sample(*args, **kwargs):
        raise AssertionError('Teacher-forced objective must not sample S1')
    monkeypatch.setattr(torch, 'multinomial', unexpected_sample)
    state = torch.get_rng_state()
    actual = predictor_forward(model, *data, policy='teacher_forced')
    assert torch.equal(state, torch.get_rng_state())
    for left, right in zip(expected, actual):
        assert torch.equal(left, right)
    loss = model.head.compute_loss(*actual, data[3], torch.zeros_like(data[3]))[0]
    loss.backward()
    assert model.embedding.emb_s1.weight.grad is not None
    assert torch.isfinite(loss)


def make_recovery(tmp_path, options, resume=None, *, bind=True):
    torch.manual_seed(42)
    model, tokenizer = tiny_pair(dropout=0.)
    config = SimpleNamespace(**options, resume_from=str(resume) if resume else None)
    if bind:
        bind_predictor_options(model, config)
    source = tmp_path / 'source.bin'
    source.write_bytes(b'fixed-window-fixture')
    class Dataset:
        data_path = source
        source_digest = file_digest(source)
        cohort_identity = 'owned-fixed-windows'
        def __len__(self):
            return 2
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.001, total_steps=4)
    recovery = ExactResume(model, optimizer, scheduler, config, [Dataset()], tmp_path / 'run',
                           steps_per_epoch=2, tokenizer=tokenizer, training_stage='predictor')
    return model, recovery


def test_run_started_without_the_option_still_resumes(tmp_path):
    _, legacy = make_recovery(tmp_path, {}, bind=False)
    legacy.save()
    _, resumed = make_recovery(tmp_path, {'s1_conditioning': 'sampled'}, legacy.root)
    assert resumed.identity_hash == legacy.identity_hash
    with pytest.raises(ValueError, match='identity mismatch'):
        make_recovery(tmp_path, {'s1_conditioning': 'teacher_forced'}, legacy.root)


def test_objective_is_bound_to_resume_and_export(tmp_path):
    model, recovery = make_recovery(tmp_path, {'s1_conditioning': 'teacher_forced'})
    recovery.save()
    assert recovery.identity['config']['s1_conditioning'] == 'teacher_forced'
    _, same = make_recovery(tmp_path, {'s1_conditioning': 'teacher_forced'}, recovery.root)
    assert same.identity_hash == recovery.identity_hash
    with pytest.raises(ValueError, match='identity mismatch'):
        make_recovery(tmp_path, {'s1_conditioning': 'sampled'}, recovery.root)
    export_inference(model, tmp_path / 'export')
    options = json.loads((tmp_path / 'export' / 'training_options.json').read_text())
    assert options == model._predictor_training_options
    assert options['s1_conditioning'] == 'teacher_forced'
