import hashlib
import json

import numpy as np
import pytest

from kronos_ops.context_snapshot import decode_context_protocol, decode_context_snapshot


def snapshot():
    return {"schema_version": 1, "metadata": {"kind": "synthetic", "source": "fixture",
            "rights_reference": "generated", "source_manifest_sha256": "a" * 64,
            "stream_ids": ["primary"], "feature_names": ["return"], "horizon_ids": ["1h"],
            "auxiliary_names": []}, "rows": {"instrument": ["A", "A"], "domain": ["FX", "FX"],
            "origin": [0, 60], "label_end": [[60], [120]], "label_ready": [[61], [121]],
            "return_target": [[.01], [None]], "values": [[[[0.], [1.]]], [[[None], [2.]]]],
            "observed": [[[[True], [True]]], [[[False], [True]]]]}}


def protocol():
    return {"train_end": 60, "test_end": 120, "score_as_of": 121, "quotas": {"A": 1},
            "holdout_domains": [], "holdout_instruments": [], "seed": 651, "steps": 1, "device": "cpu"}


def raw(value):
    return json.dumps(value, allow_nan=False).encode()


def sha(value):
    return hashlib.sha256(value).hexdigest()


def decode(obj):
    content = raw(obj)
    return decode_context_snapshot(content, expected_sha256=sha(content))


def test_exact_snapshot_and_explicit_missing():
    obj = snapshot()
    data, receipt = decode(obj)
    assert data['provenance'] == 'sha256:' + sha(raw(obj))
    assert receipt['metadata'] == obj['metadata'] and not receipt['rights_verified']
    assert data['observed'].dtype == bool and np.isnan(data['values'][1, 0, 0, 0])
    assert np.isnan(data['return_target'][1, 0])


@pytest.mark.parametrize('kind', ['hash', 'duplicate', 'nan'])
def test_refuse_mismatched_or_non_strict_bytes(kind):
    content = raw(snapshot())
    digest = sha(content)
    if kind == 'hash':
        content += b' '
    elif kind == 'duplicate':
        content = b'{"schema_version":1,"schema_version":1}'
        digest = sha(content)
    else:
        content = b'{"schema_version":NaN}'
        digest = sha(content)
    with pytest.raises(ValueError):
        decode_context_snapshot(content, expected_sha256=digest)


@pytest.mark.parametrize('kind', ['clock', 'mask', 'missing_observed', 'rights', 'schema', 'extra', 'aux', 'string'])
def test_invalid_schema_or_array_rejected(kind):
    obj = snapshot(); rows = obj['rows']; meta = obj['metadata']
    if kind == 'clock':
        rows['origin'][0] = False
    elif kind == 'mask':
        rows['observed'][0][0][0][0] = 1
    elif kind == 'missing_observed':
        rows['observed'][1][0][0][0] = True
    elif kind == 'rights':
        meta['rights_reference'] = ''
    elif kind == 'schema':
        meta['feature_names'] = ['return', 'volume']
    elif kind == 'extra':
        rows['extra'] = []
    elif kind == 'aux':
        rows['auxiliary'] = [[1.], [2.]]
    else:
        rows['values'][0][0][0][0] = '1'
    with pytest.raises(ValueError):
        decode(obj)


def test_protocol_explicit_and_pinned():
    content = raw(protocol())
    args, digest = decode_context_protocol(content, expected_sha256=sha(content))
    assert digest == sha(content) and args['holdout_domains'] == ()
    for invalid in ({**protocol(), 'steps': True}, {**protocol(), 'device': 'auto'},
                    {**protocol(), 'quotas': {'A': 0}}, {**protocol(), 'unexpected': 1}):
        content = raw(invalid)
        with pytest.raises(ValueError):
            decode_context_protocol(content, expected_sha256=sha(content))


def test_cli_uses_both_hashes_and_actual_pilot(tmp_path, capsys):
    from examples.v2_context_pilot import main

    obj = snapshot(); rows = obj['rows']
    n = 30
    origins = np.tile(np.arange(n, dtype=np.int64)*60, 2)
    end = origins[:, None] + 60
    x = np.random.default_rng(1).normal(size=(2*n, 1, 2, 1))
    rows.update(instrument=['A']*n+['B']*n, domain=['FX']*n+['crypto']*n,
                origin=origins.tolist(), label_end=end.tolist(), label_ready=(end+1).tolist(),
                values=x.tolist(), observed=np.ones_like(x, dtype=bool).tolist(),
                return_target=(x[:, 0, -1, :]*.01).tolist())
    p = {**protocol(), 'train_end': 1200, 'test_end': 1740, 'score_as_of': 1741, 'quotas': {'A': 10, 'B': 10}}
    s, q = raw(obj), raw(p)
    sp, qp = tmp_path / 'snapshot.json', tmp_path / 'protocol.json'
    sp.write_bytes(s); qp.write_bytes(q)
    args = ['--snapshot', str(sp), '--snapshot-sha256', sha(s), '--protocol', str(qp), '--protocol-sha256', sha(q)]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['input_receipt']['snapshot_sha256'] == sha(s)
    assert result['protocol_sha256'] == sha(q)
    assert len(result['scores']) == 6 and not result['promotion_authorized']
    sp.write_bytes(s + b' ')
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        main(args)
