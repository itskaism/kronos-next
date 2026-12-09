import numpy as np
import pytest

from kronos_ops.context_training import context_cohort, run_context_return_pilot


def data():
    rng = np.random.default_rng(18)
    n = 50
    origin = np.tile(np.arange(n, dtype=np.int64)*60, 3)
    end = origin[:, None] + np.array([60, 120])
    x = rng.normal(size=(3*n, 2, 8, 2)).astype(np.float32)
    return {'instrument': ['A']*n+['B']*n+['C']*n, 'domain': ['fx']*n+['crypto']*n+['equity']*n,
            'origin': origin, 'label_end': end, 'label_ready': end+1, 'values': x,
            'observed': np.ones_like(x, dtype=bool), 'return_target': x[:, 1, -1, :]*.01,
            'auxiliary': rng.normal(size=(3*n, 2)), 'auxiliary_observed': np.ones((3*n, 2), dtype=bool),
            'provenance': 'generated fixture; not market data'}


def plan(d, **kw):
    args = dict(train_end=1800, test_end=2940, score_as_of=2941, quotas={'A': 20, 'B': 20}, holdout_domains=('equity',))
    return context_cohort(d['instrument'], d['domain'], d['origin'], d['label_end'], d['label_ready'], **(args | kw))


def pilot(d, **kw):
    args = dict(train_end=1800, test_end=2940, score_as_of=2941, quotas={'A': 20, 'B': 20}, holdout_domains=('equity',), steps=3)
    return run_context_return_pilot(d, **(args | kw))


def test_unique_train_quota_and_unseen_domain():
    d = data(); p = plan(d)
    assert len(np.unique(p['train'])) == 40
    assert p['sampled_counts'] == {'A': 20, 'B': 20}
    assert np.array_equal(p['train'], plan(d)['train'])
    assert set(np.asarray(d['instrument'])[p['train']]) == {'A','B'}
    assert set(np.asarray(d['instrument'])[p['test']]) == {'A','B','C'}
    assert np.all(p['domain_ids'][100:] == -1)
    assert (d['label_ready'][p['train']] <= 1800).all()


def test_late_labels_excluded_and_unscored_visible():
    d = data(); d['label_ready'][0] += 10000; d['label_ready'][43] += 10000
    p = plan(d)
    assert 0 not in p['train'] and 43 not in p['test']
    assert 43 in p['planned_test'] and 43 in p['unscored_test']


@pytest.mark.parametrize('kind',['replay','holdout','duplicate','changed_domain','early_label','noninteger'])
def test_invalid_cohort(kind):
    d = data(); kw = {}
    if kind == 'replay':
        kw['quotas'] = {'A':100,'B':20}
    elif kind == 'holdout':
        kw['holdout_domains'] = ('bad',)
    elif kind == 'duplicate':
        d['origin'][1] = d['origin'][0]
    elif kind == 'changed_domain':
        d['domain'][1] = 'crypto'
    elif kind == 'early_label':
        d['label_ready'][0,0] = 0
    else:
        d['origin'] = d['origin'].astype(float)
    with pytest.raises(ValueError):
        plan(d, **kw)


def test_training_matches_cohort_and_replays_with_unseen_domain():
    d = data(); r = pilot(d)
    assert r == pilot(d)
    assert r['domain_mapping'] == {'crypto':0,'fx':1}
    assert set(r['scores']) == {'zero_return','historical_quantiles','primary','mean','attention','domain_adapted'}
    for row in r['scores'].values():
        assert len(row['quantiles']) == len(r['test_keys'])
        assert set(row['mean_by_domain']) == {'crypto','equity','fx'}
        assert np.isfinite(row['pinball_by_origin']).all()
    assert not r['promotion_authorized']


def test_test_target_changes_do_not_change_training_scaling_or_predictions():
    d = data(); a = pilot(d)
    d['return_target'][d['origin'] > 1800] *= 7
    b = pilot(d)
    assert a['target_scaling'] == b['target_scaling']
    assert a['test_keys'] == b['test_keys']
    for name in a['scores']:
        assert a['scores'][name]['quantiles'] == b['scores'][name]['quantiles']
    assert a['actual'] != b['actual']


def test_masked_numeric_context_and_unseen_channel_do_not_leak():
    d = data(); d['auxiliary_observed'][:, 1] = False
    a = pilot(d)
    d['auxiliary'][:,1] = np.nan
    b = pilot(d)
    assert a == b and a['auxiliary_scaling']['train_seen'][1] == 0


def test_update_schedule_tracks_epoch_tails_and_replays():
    from kronos_ops.context_training import update_schedule
    schedule = update_schedule(np.arange(40), steps=5, seed=1, batch_size=32)
    assert [len(batch) for batch in schedule] == [32, 8, 32, 8, 32]
    assert np.array_equal(np.sort(np.concatenate(schedule[:2])), np.arange(40))
    assert np.array_equal(np.sort(np.concatenate(schedule[2:4])), np.arange(40))
    assert all(np.array_equal(a,b) for a,b in zip(schedule, update_schedule(np.arange(40), steps=5, seed=1)))
    with pytest.raises(ValueError):
        update_schedule([1,1], steps=1, seed=1)


def test_return_only_matches_full_forward_without_baseline():
    import torch
    from kronos_ops.context_fusion import MultiContextForecaster
    model = MultiContextForecaster(1, 8, 2, 1).eval()
    x = torch.ones((2,1,8,2)); observed = torch.ones_like(x, dtype=torch.bool)
    ids = torch.full((2,), -1, dtype=torch.long)
    with torch.no_grad():
        assert torch.equal(model.forecast_returns(x, observed, ids),
                           model(x, observed, ids, torch.ones((2,1)))['return_quantiles'])
