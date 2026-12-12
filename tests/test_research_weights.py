import base64
from hashlib import sha256
import json

import pytest
import torch

from kronos_ops.research_weights import pack_research_weights, restore_research_weights


def model():
    return torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))


def spec():
    return {"family": "synthetic test", "width": 8, "preprocessing": {"mean": [0., 0.]}}


def test_trained_synthetic_state_roundtrip_and_identity():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(51)
        m = model()
        x = torch.randn(64, 2)
        y = x[:, :1] * .4
        optimizer = torch.optim.AdamW(m.parameters(), lr=.01)
        for _ in range(40):
            optimizer.zero_grad()
            (m(x[:48])-y[:48]).square().mean().backward()
            optimizer.step()
        record = pack_research_weights(m, model_spec=spec())
        fresh = model()
        restored = restore_research_weights(fresh, record, expected_sha256=record['bundle_sha256'], expected_spec=spec())
        assert restored == spec()
        with torch.no_grad():
            assert torch.equal(m(x[48:]), fresh(x[48:]))
        assert record['research_use_only'] and not record['promotion_authorized']


def test_spec_is_independent_and_not_inferred_from_shapes():
    declaration = spec()
    record = pack_research_weights(model(), model_spec=declaration)
    declaration['width'] = 1
    assert record['model_spec'] == spec()
    with pytest.raises(ValueError, match='specification'):
        restore_research_weights(model(), record, expected_sha256=record['bundle_sha256'], expected_spec=declaration)


@pytest.mark.parametrize('kind', ['digest', 'bytes', 'weights_digest', 'flag', 'shape', 'nan', 'malformed'])
def test_invalid_or_mismatched_bundle_leaves_destination_unchanged(kind):
    source = model()
    record = pack_research_weights(source, model_spec=spec())
    destination = model() if kind != 'shape' else torch.nn.Linear(2, 1)
    before = {k: v.clone() for k, v in destination.state_dict().items()}
    expected = record['bundle_sha256']
    if kind == 'digest':
        expected = '0'*64
    elif kind == 'bytes':
        record['weights_base64'] = base64.b64encode(b'bad').decode()
    elif kind == 'weights_digest':
        record['weights_sha256'] = '0'*64
        body = {k: v for k, v in record.items() if k != 'bundle_sha256'}
        expected = sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode('ascii')).hexdigest()
        record['bundle_sha256'] = expected
    elif kind == 'flag':
        record['promotion_authorized'] = True
    elif kind == 'nan':
        record['model_spec']['width'] = float('nan')
    elif kind == 'malformed':
        record['weights_base64'] = base64.b64encode(b'bad').decode()
        record['weights_sha256'] = sha256(b'bad').hexdigest()
        body = {k: v for k, v in record.items() if k != 'bundle_sha256'}
        expected = sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode('ascii')).hexdigest()
        record['bundle_sha256'] = expected
    match = 'weights digest' if kind == 'weights_digest' else None
    with pytest.raises(ValueError, match=match):
        restore_research_weights(destination, record, expected_sha256=expected, expected_spec=spec())
    assert all(torch.equal(v, destination.state_dict()[k]) for k, v in before.items())


def test_reject_nonfinite_and_wrong_precision():
    m = model()
    with torch.no_grad():
        m[0].weight[0, 0] = float('nan')
    with pytest.raises(ValueError):
        pack_research_weights(m, model_spec=spec())
    with pytest.raises(ValueError):
        pack_research_weights(model().double(), model_spec=spec())


def test_context_pilot_retains_predeclared_arm_and_replays_quantiles():
    import numpy as np
    from kronos_ops.context_fusion import MultiContextForecaster
    from kronos_ops.context_training import run_context_return_pilot
    from kronos_ops.representation_views import representation_views

    n = 30
    origin = np.tile(np.arange(n, dtype=np.int64)*60, 2)
    end = origin[:, None] + 60
    x = np.random.default_rng(52).normal(size=(2*n, 1, 4, 2)).astype(np.float32)
    data = {"instrument": ["A"]*n+["B"]*n, "domain": ["fx"]*n+["crypto"]*n,
            "origin": origin, "label_end": end, "label_ready": end+1,
            "values": x, "observed": np.ones_like(x, dtype=bool),
            "return_target": x[:, 0, -1, :1]*.01, "provenance": "generated checkpoint fixture"}
    args = dict(train_end=1200, test_end=1740, score_as_of=1741, quotas={"A": 10, "B": 10}, steps=2)
    result = run_context_return_pilot(data, **args, representation_ablation=True, retain_arm="representation_hybrid")
    record = result['research_checkpoint']
    metadata = record['model_spec']
    assert metadata['arm'] == 'representation_hybrid' and metadata['representation'] == 'hybrid'
    fresh = MultiContextForecaster(**metadata['constructor'], quantiles=tuple(metadata['quantile_levels'])).eval()
    restore_research_weights(fresh, record, expected_sha256=record['bundle_sha256'], expected_spec=metadata)
    scale = metadata['feature_scaling']
    standardized = ((x.astype(np.float64) - np.asarray(scale['mean'])) / np.asarray(scale['std'])).astype(np.float32)
    standardized, mask = representation_views(standardized, data['observed'], mode=metadata['representation'])
    lookup = {(symbol, int(t)): i for i, (symbol, t) in enumerate(zip(data['instrument'], origin))}
    ix = [lookup[tuple(k)] for k in result['test_keys']]
    with torch.no_grad():
        prediction = fresh.forecast_returns(torch.from_numpy(standardized[ix]), torch.from_numpy(mask[ix]),
                                             torch.full((len(ix),), -1, dtype=torch.long)).numpy()
    scale = metadata['target_scaling']
    prediction = prediction.astype(np.float64) * np.asarray(scale['std'])[None, :, None] + np.asarray(scale['mean'])[None, :, None]
    np.testing.assert_allclose(prediction, result['scores']['representation_hybrid']['quantiles'], rtol=1e-6, atol=1e-8)
    assert 'research_checkpoint' not in run_context_return_pilot(data, **args)
    with pytest.raises(ValueError, match='retain_arm'):
        run_context_return_pilot(data, **args, retain_arm='zero_return')
