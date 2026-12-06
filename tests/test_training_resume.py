"""Behavioral recovery/adapters tests; optimizer execution requires real CUDA."""
import copy
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from finetune.utils.exact_resume import ExactResume, file_digest, rng_state, state_digest
from finetune.utils.adapters import inject_adapters, export_inference


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason='Training requires real CUDA')


def seed():
    random.seed(19)
    np.random.seed(19)
    torch.manual_seed(19)
    torch.cuda.manual_seed_all(19)


def make_session(tmp_path, *, resume=None, changed=None, world_size=1):
    seed()
    model = nn.Sequential(nn.Linear(3, 6), nn.Dropout(.2), nn.Linear(6, 2)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.001, total_steps=6)
    source = tmp_path / 'data.bin'
    if not source.exists():
        source.write_bytes(b'original training data')
    class Dataset:
        data_path = source
        source_digest = file_digest(source)
        cohort_identity = 'fixed-cohort'
        def __len__(self):
            return 6
    config = {'batch_size': 1, 'epochs': 2, 'seed': 19, 'resume_from': str(resume) if resume else None,
              'checkpoint_interval': 1, 'stop_after_step': 0, **(changed or {})}
    recovery = ExactResume(model, optimizer, scheduler, config, [Dataset()], tmp_path / 'run',
                           steps_per_epoch=3, world_size=world_size)
    return model, optimizer, scheduler, recovery


def step(model, optimizer, scheduler):
    # Exercise all four RNG domains, not only dropout.
    value = random.random() + np.random.random() + torch.rand(()).item()
    x = torch.rand(2, 3, device='cuda') + value
    optimizer.zero_grad()
    model(x).square().mean().backward()
    optimizer.step()
    scheduler.step()


def latest(recovery):
    return recovery.root / json.loads((recovery.root / 'latest.json').read_text())['checkpoint']


def assert_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_equal(x, y)
    else:
        assert a == b


@CUDA
def test_resume_restores_optimizer_scheduler_all_rng_and_cursor(tmp_path):
    model, optimizer, scheduler, recovery = make_session(tmp_path)
    step(model, optimizer, scheduler)
    recovery.boundary(0, 1, 1, float('inf'))
    checkpoint = latest(recovery)
    for _ in range(5):
        step(model, optimizer, scheduler)
    expected = copy.deepcopy((model.state_dict(), optimizer.state_dict(), scheduler.state_dict(), rng_state()))
    model, optimizer, scheduler, recovery = make_session(tmp_path, resume=checkpoint)
    assert (recovery.epoch, recovery.batch, recovery.step) == (0, 1, 1)
    for _ in range(5):
        step(model, optimizer, scheduler)
    assert_equal(expected, (model.state_dict(), optimizer.state_dict(), scheduler.state_dict(), rng_state()))


@CUDA
@pytest.mark.parametrize('change', ['content', 'config', 'world', 'tamper', 'cursor'])
def test_resume_fails_closed_before_forward(tmp_path, change):
    model, optimizer, scheduler, recovery = make_session(tmp_path)
    step(model, optimizer, scheduler)
    recovery.boundary(0, 1, 1, 1.)
    checkpoint = latest(recovery)
    kwargs = {}
    if change == 'content':
        (tmp_path / 'data.bin').write_bytes(b'changed content same path')
    elif change == 'config':
        kwargs['changed'] = {'seed': 20}
    elif change == 'world':
        kwargs['world_size'] = 2
    elif change == 'tamper':
        with (checkpoint / 'rank-0.pt').open('ab') as stream:
            stream.write(b'tamper')
    else:
        state = torch.load(checkpoint / 'rank-0.pt', weights_only=True)
        state['cursor']['batch'] = 2
        torch.save(state, checkpoint / 'rank-0.pt')
        manifest = json.loads((checkpoint / 'manifest.json').read_text())
        manifest['ranks'][0] = file_digest(checkpoint / 'rank-0.pt')
        (checkpoint / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='mismatch'):
        make_session(tmp_path, resume=checkpoint, **kwargs)


class UnsafePayload:
    def __reduce__(self):
        return (eval, ('1 + 1',))


@CUDA
def test_resume_never_falls_back_to_unsafe_pickle(tmp_path):
    _, _, _, recovery = make_session(tmp_path)
    recovery.save()
    checkpoint = latest(recovery)
    torch.save(UnsafePayload(), checkpoint / 'rank-0.pt')
    manifest = json.loads((checkpoint / 'manifest.json').read_text())
    manifest['ranks'][0] = file_digest(checkpoint / 'rank-0.pt')
    (checkpoint / 'manifest.json').write_text(json.dumps(manifest))
    import pickle
    with pytest.raises(pickle.UnpicklingError, match='Weights only load failed'):
        make_session(tmp_path, resume=checkpoint)


@CUDA
def test_actual_predictor_adapter_updates_only_low_rank_weights_and_merges(tmp_path):
    from model import Kronos
    seed()
    model = Kronos(s1_bits=2, s2_bits=2, n_layers=1, d_model=16, n_heads=2, ff_dim=32,
                   ffn_dropout_p=0., attn_dropout_p=0., resid_dropout_p=0., token_dropout_p=0., learn_te=True).cuda()
    original = {name: value.detach().clone() for name, value in model.state_dict().items()}
    original_hash = state_digest(model)
    inject_adapters(model, {'adapter_rank': 2, 'adapter_alpha': 2.})
    assert model._adapter_lineage['base_state_sha256'] == original_hash
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
    pre = torch.randint(0, 4, (2, 5), device='cuda')
    post = torch.randint(0, 4, (2, 5), device='cuda')
    stamps = torch.ones(2, 5, 5, device='cuda')
    for _ in range(2):
        optimizer.zero_grad()
        outputs = model(pre, post, stamps)
        loss = model.head.compute_loss(*outputs, pre, post)[0]
        loss.backward()
        optimizer.step()
    for name, value in model.state_dict().items():
        if not name.endswith(('.a', '.b')):
            assert torch.equal(value, original[name.replace('.base.', '.')]), name
    assert any(p.abs().sum() > 0 for name, p in model.named_parameters() if name.endswith('.b'))
    model.eval()
    with torch.no_grad():
        # Fix the sampled s1 teacher-forcing path for exact comparison of s2.
        torch.manual_seed(22)
        expected = model(pre, post, stamps)
    export_inference(model, tmp_path / 'merged')
    merged = Kronos.from_pretrained(tmp_path / 'merged').cuda().eval()
    with torch.no_grad():
        torch.manual_seed(22)
        actual = merged(pre, post, stamps)
    for left, right in zip(expected, actual):
        torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-6)
    lineage = json.loads((tmp_path / 'merged' / 'adapter_lineage.json').read_text())
    assert lineage['base_state_sha256'] == original_hash
    assert lineage['adapter_file_sha256'] == file_digest(tmp_path / 'merged' / 'adapter.safetensors')
    assert lineage['merged_state_sha256'] == state_digest(merged)


def test_completed_resume_relocates_selected_best_and_allows_stage_selection(tmp_path):
    source = tmp_path / 'source.bin'
    source.write_bytes(b'fixed numerical input')
    class Dataset:
        data_path = source
        source_digest = file_digest(source)
        cohort_identity = 'fixed'
        def __len__(self):
            return 2

    config = {'epochs': 1, 'checkpoint_interval': 1, 'train_tokenizer': True,
              'train_basemodel': True, 'skip_existing': False, 'learning_rate': .01}

    def components(settings, output, stage='predictor'):
        torch.manual_seed(5)
        model = nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.01, total_steps=2)
        recovery = ExactResume(model, optimizer, scheduler, settings, [Dataset()], output,
                               steps_per_epoch=2, best_dir=output / 'best_model', training_stage=stage)
        return model, optimizer, scheduler, recovery

    output = tmp_path / 'original'
    model, optimizer, scheduler, recovery = components(config, output)
    best = output / 'best_model'
    best.mkdir(parents=True)
    # Select a real tensor artifact, then continue updating the current model
    # without improving the selected score.
    torch.save(model.state_dict(), best / 'model.pt')
    selected_digest = file_digest(best / 'model.pt')
    for index in (1, 2):
        optimizer.zero_grad()
        model(torch.ones(2, 2)).square().mean().backward()
        optimizer.step()
        scheduler.step()
        recovery.boundary(0, index, index, 1.)
    recovery.boundary(1, 0, 2, 1., epoch_end=True)
    selected_checkpoint = latest(recovery)
    resumed_config = dict(config, train_tokenizer=False, resume_from=str(selected_checkpoint))
    relocated = tmp_path / 'relocated'
    restored_model, _, restored_scheduler, restored = components(resumed_config, relocated)
    assert (restored.epoch, restored.batch, restored.step) == (1, 0, 2)
    assert restored_scheduler.last_epoch == 2
    assert file_digest(relocated / 'best_model' / 'model.pt') == selected_digest
    assert_equal(restored_model.state_dict(), model.state_dict())
    selected_weights = torch.load(relocated / 'best_model' / 'model.pt', weights_only=True)
    assert any(not torch.equal(selected_weights[name], tensor) for name, tensor in model.state_dict().items())
    with pytest.raises(ValueError, match='identity mismatch'):
        components(resumed_config, tmp_path / 'wrong-stage', stage='tokenizer')
    with pytest.raises(ValueError, match='identity mismatch'):
        components(dict(resumed_config, learning_rate=.02), tmp_path / 'wrong-numerics')
    with (selected_checkpoint / 'best' / 'model.pt').open('ab') as stream:
        stream.write(b'changed best artifact')
    with pytest.raises(ValueError, match='artifact integrity mismatch'):
        components(resumed_config, tmp_path / 'corrupt-best')
