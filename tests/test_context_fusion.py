import numpy as np
import pytest
import torch

from kronos_ops.context_fusion import MultiContextForecaster, pinball_loss, stack_aligned_contexts


def aligned():
    return {'values': np.ones((2, 4, 2)), 'observed': np.ones((2, 4, 2), dtype=bool),
            'close_at': np.array([[1, 2, 3, 4], [5, 6, 7, 8]]), 'origin': np.array([4, 8])}


def test_stack_keeps_clocks_and_missing_masks():
    a, b = aligned(), aligned()
    b['observed'][0] = False
    b['values'][0] = np.nan
    out = stack_aligned_contexts([a, b])
    assert out['values'].shape == (2, 2, 4, 2)
    assert np.array_equal(out['origin'], a['origin'])
    assert not out['observed'][0, 1].any() and not out['values'][0, 1].any()


@pytest.mark.parametrize('kind', ['future', 'reordered', 'origin_mismatch', 'primary_missing', 'mask', 'nan'])
def test_stack_rejects_invalid_records(kind):
    a, b = aligned(), aligned()
    if kind == 'future':
        b['close_at'][0, -1] += 1
    elif kind == 'reordered':
        b['close_at'][0] = b['close_at'][0, ::-1]
    elif kind == 'origin_mismatch':
        b['origin'] += 1
    elif kind == 'primary_missing':
        a['observed'][0] = False
    elif kind == 'mask':
        b['observed'] = b['observed'].astype(int)
    else:
        b['values'][0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        stack_aligned_contexts([a, b])


def model(**kwargs):
    return MultiContextForecaster(2, 8, 2, 3, patch=2, width=8, heads=2, domains=2, **kwargs)


def inputs():
    x = torch.arange(64, dtype=torch.float32).reshape(2, 2, 8, 2) / 64
    return x, torch.ones_like(x, dtype=torch.bool), torch.tensor([-1, 1]), torch.full((2, 3), .02)


@pytest.mark.parametrize('mode', ['primary', 'concat', 'mean', 'attention'])
def test_heads_and_missing_stream_invariance(mode):
    m = model(fusion=mode).eval()
    x, mask, ids, baseline = inputs()
    mask[:, 1] = False
    changed = x.clone()
    changed[:, 1] = float('nan')
    with torch.no_grad():
        a, b = m(x, mask, ids, baseline), m(changed, mask, ids, baseline)
    for key in a:
        assert torch.equal(a[key], b[key])
    assert torch.equal(a['variance'], baseline)
    assert (a['return_quantiles'][..., 1:] >= a['return_quantiles'][..., :-1]).all()
    assert ((a['event_probability'] >= 0) & (a['event_probability'] <= 1)).all()


def test_zero_initialized_adapter_and_shared_unknown_fallback():
    m = model().eval()
    x, mask, ids, _ = inputs()
    shared = torch.full_like(ids, -1)
    with torch.no_grad():
        initial = m.encode(x, mask, shared)
        assert torch.equal(initial, m.encode(x, mask, ids))
        m.up[1].fill_(.3)
        changed = m.encode(x, mask, ids)
        assert torch.equal(initial[0], changed[0])
        assert not torch.equal(initial[1], changed[1])
        assert torch.equal(initial, m.encode(x, mask, shared))


def test_auxiliary_mask_and_bfloat16_risk_arithmetic():
    m = model(aux_channels=2).train()
    x, mask, ids, baseline = inputs()
    aux = torch.tensor([[float('nan'), 3.], [1., 2.]])
    observed = torch.tensor([[False, False], [True, False]])
    with torch.autocast('cpu', dtype=torch.bfloat16):
        a = m(x, mask, ids, baseline, auxiliary=aux, auxiliary_observed=observed)
        b = m(x, mask, ids, baseline, auxiliary=torch.where(observed, aux, 0.), auxiliary_observed=observed)
        assert a['variance'].dtype == torch.float32
        loss = pinball_loss(torch.zeros((2, 3)), a['return_quantiles'], m.quantiles)
    assert torch.equal(a['return_quantiles'], b['return_quantiles'])
    loss.backward()
    assert torch.isfinite(m.returns.weight.grad).all()


@pytest.mark.parametrize('kind', ['unknown_domain', 'missing_primary', 'bad_baseline', 'observed_nan'])
def test_invalid_inputs_fail(kind):
    x, mask, ids, baseline = inputs()
    if kind == 'unknown_domain':
        ids[0] = 2
    elif kind == 'missing_primary':
        mask[0, 0] = False
    elif kind == 'bad_baseline':
        baseline[0, 0] = 0
    else:
        x[0, 0, 0, 0] = float('nan')
    with pytest.raises(ValueError):
        model()(x, mask, ids, baseline)


def test_context_signal_mechanism_and_primary_ablation():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        x = torch.zeros(96, 2, 8, 2)
        signal = torch.linspace(-1., 1., 96)
        x[:, 1, :, 0] = signal[:, None]
        y = signal[:, None].repeat(1, 3)
        mask = torch.ones_like(x, dtype=torch.bool)
        ids = torch.full((96,), -1, dtype=torch.long)
        baseline = torch.ones((96, 3))
        m = model(fusion='attention')
        opt = torch.optim.AdamW(m.parameters(), lr=.01)
        for _ in range(80):
            opt.zero_grad()
            prediction = m(x[::2], mask[::2], ids[::2], baseline[::2])['return_quantiles']
            pinball_loss(y[::2], prediction, m.quantiles).backward()
            opt.step()
        with torch.no_grad():
            prediction = m(x[1::2], mask[1::2], ids[1::2], baseline[1::2])['return_quantiles']
            assert pinball_loss(y[1::2], prediction, m.quantiles) < .15
            primary_only = model(fusion='primary').eval()
            q = primary_only(x, mask, ids, baseline)['return_quantiles']
            torch.testing.assert_close(q, q[0].expand_as(q))


def test_bounds_and_dtype_fail_before_attention():
    with pytest.raises(ValueError, match='budget'):
        MultiContextForecaster(2, 8192, 2, 3)
    m = MultiContextForecaster(2, 2048, 1, 1, patch=1, width=8, heads=2)
    x = torch.ones(1, 2, 2048, 1)
    with pytest.raises(ValueError, match='budget'):
        m.encode(x, torch.ones_like(x, dtype=torch.bool), torch.tensor([-1]))
    x, mask, ids, baseline = inputs()
    with pytest.raises(ValueError, match='dtype'):
        model()(x.double(), mask, ids, baseline)


def test_double_model_keeps_double_task_outputs():
    x, mask, ids, baseline = inputs()
    out = model().double().eval()(x.double(), mask, ids, baseline.double())
    assert all(value.dtype == torch.float64 for value in out.values())


def test_concat_fusion_masking_auxiliary_and_unchanged_other_modes():
    m = model(fusion='concat', aux_channels=2).eval()
    assert m.concat is not None and m.cross is None
    assert m.concat.weight.shape == (8, 3 * 8)
    x, mask, ids, baseline = inputs()
    mask[0, 1] = False
    aux = torch.tensor([[float('nan'), 3.], [1., 2.]])
    aux_obs = torch.tensor([[False, False], [True, False]])
    changed_x = x.clone()
    changed_x[0, 1] = float('nan')
    clean_aux = torch.where(aux_obs, aux, 0.)
    with torch.no_grad():
        a = m(x, mask, ids, baseline, auxiliary=aux, auxiliary_observed=aux_obs)
        b = m(changed_x, mask, ids, baseline, auxiliary=clean_aux, auxiliary_observed=aux_obs)
    for key in a:
        assert torch.isfinite(a[key]).all()
        assert torch.equal(a[key], b[key])
    assert torch.equal(a['variance'], baseline)
    assert (a['return_quantiles'][..., 1:] >= a['return_quantiles'][..., :-1]).all()
    assert ((a['event_probability'] >= 0) & (a['event_probability'] <= 1)).all()

    for other in ('primary', 'mean', 'attention'):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            first = model(fusion=other)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            second = model(fusion=other)
        assert first.concat is None
        assert list(first.state_dict().keys()) == list(second.state_dict().keys())
        assert all(not k.startswith('concat.') for k in first.state_dict())
        for key in first.state_dict():
            assert torch.equal(first.state_dict()[key], second.state_dict()[key])

    with pytest.raises(ValueError, match='fusion'):
        model(fusion='invalid')
