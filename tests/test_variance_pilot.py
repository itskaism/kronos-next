from hashlib import sha256

import numpy as np
import pytest

from kronos_ops.session_variance import build_session_variance
from kronos_ops.variance_pilot import run_variance_pilot, score_variance_candidates


def fixture(n=220, seed=7):
    rng = np.random.default_rng(seed)
    sessions = ["open_at,close_at,decision_at"]
    bars = ["close_at,available_at,open,high,low,close"]
    for i in range(n):
        start = i * 86400
        sessions.append(f"{start},{start+240},{start+250}")
        p = 100.0
        for j in range(1, 5):
            c = p * np.exp(rng.normal(0., 0.005))
            t = start + 60 * j
            bars.append(f"{t},{t+2},{p:.16g},{max(p,c):.16g},{min(p,c):.16g},{c:.16g}")
            p = c
    return ('\n'.join(sessions)+'\n').encode(), ('\n'.join(bars)+'\n').encode()


def manifest(sessions, bars, **overrides):
    return {"instrument_id": "generated", "asset_class": "synthetic", "calendar_id": "test-grid",
            "source": "generated fixture", "rights_reference": "author-generated", "price_basis": "positive prices",
            "availability_basis": "observed", "data_kind": "synthetic", "interval_seconds": 60,
            "aggregation_delay_seconds": 3, "zero_policy": "reject", "sessions_sha256": sha256(sessions).hexdigest(),
            "bars_sha256": sha256(bars).hexdigest(), **overrides}


def prepare(s, b, **kwargs):
    return build_session_variance(s, b, manifest=manifest(s,b,**kwargs))


def test_session_variance_and_delivery_match_manual_calculation():
    s, b = fixture(2)
    out = prepare(s,b)
    rows = [x.split(',') for x in b.decode().splitlines()[1:5]]
    p = [float(rows[0][2]), *[float(x[5]) for x in rows]]
    assert out['variance'][0] == pytest.approx(sum(np.diff(np.log(p))**2))
    assert out['available_at'][0] == 245
    assert out['target_unit'] == 'sum_squared_intraday_log_returns'


def test_missing_session_is_not_filled_and_hash_mismatch_rejected():
    s,b = fixture(2)
    missing = b'\n'.join(b.splitlines()[:3]+b.splitlines()[4:])+b'\n'
    with pytest.raises(ValueError, match='SHA-256'):
        build_session_variance(s,missing,manifest=manifest(s,b))
    out = prepare(s,missing)
    assert np.isnan(out['variance'][0]) and out['session_status'][0]=='missing_bar'
    assert out['variance'][1]>0


@pytest.mark.parametrize('kind',['offgrid','duplicate','early','bad_ohlc','overlap','gap_grid','bad_manifest'])
def test_invalid_inputs_fail(kind):
    s,b = fixture(2)
    rows = b.decode().splitlines()
    if kind == 'offgrid':
        rows[1] = rows[1].replace('60,62,','61,62,',1)
    elif kind == 'duplicate':
        rows.insert(1, rows[1])
    elif kind == 'early':
        rows[1] = rows[1].replace('60,62,','60,59,',1)
    elif kind == 'bad_ohlc':
        a = rows[1].split(','); a[3]='1'; rows[1]=','.join(a)
    elif kind == 'overlap':
        s=b'open_at,close_at,decision_at\n0,240,250\n180,420,430\n'
    elif kind == 'gap_grid':
        s=b'open_at,close_at,decision_at\n0,239,250\n'
    else:
        with pytest.raises(ValueError):
            prepare(s,b,availability_basis='unknown')
        return
    with pytest.raises(ValueError):
        prepare(s,('\n'.join(rows)+'\n').encode())


def test_zero_policy_explicit():
    s=b'open_at,close_at,decision_at\n0,120,130\n'
    b=b'close_at,available_at,open,high,low,close\n60,61,1,1,1,1\n120,121,1,1,1,1\n'
    with pytest.raises(ValueError,match='zero'):
        prepare(s,b)
    assert prepare(s,b,zero_policy='missing')['session_status']==['zero_variance']


def test_candidate_alignment_and_positive_losses():
    o=np.array([10,20]); e=np.array([[15,25],[25,35]]); y=np.ones((2,2))
    good={'origin':o,'label_end':e,'forecast':y}
    worse={**good,'forecast':y*2}
    scores=score_variance_candidates(o,e,y,{'good':good,'worse':worse})
    assert scores['good']['mean_qlike']==[0,0]
    assert min(scores['worse']['mean_qlike'])>0
    with pytest.raises(ValueError,match='cohort'):
        score_variance_candidates(o,e,y,{'good':good,'bad':{**good,'origin':o[::-1]}})
    with pytest.raises(ValueError,match='positive'):
        score_variance_candidates(o,e,y,{'good':good,'bad':{**good,'forecast':y*0}})


def pilot(data, **kwargs):
    return run_variance_pilot(data,baseline_end=70*86400+250,train_end=140*86400+250,
                              test_end=210*86400+250,score_as_of=211*86400,horizons=(1,5),steps=4,**kwargs)


def test_end_to_end_replays_and_uses_matched_cohort():
    data=prepare(*fixture())
    r=pilot(data); again=pilot(data)
    assert r==again
    assert set(r['scores'])=={'persistence_rv','har_anchor','har_refit_ols','har_refit_wls',
                              'technical_residual','random_frozen','continuous','shuffled'}
    assert r['trainable_parameters']['random_frozen'] < r['trainable_parameters']['continuous']
    assert not r['promotion_authorized'] and not r['selection_claim']
    assert r['counts']['test']==65
    for row in r['scores'].values():
        assert np.array(row['forecast']).shape==(65,2)
        assert np.isfinite(row['qlike']).all()


def test_future_labels_cannot_change_first_test_forecast():
    data=prepare(*fixture())
    initial=pilot(data)
    changed={**data,'variance':data['variance'].copy()}
    changed['variance'][142:] *= 3
    other=pilot(changed)
    assert initial['origin']==other['origin']
    for name in initial['scores']:
        assert initial['scores'][name]['forecast'][0]==other['scores'][name]['forecast'][0]
    assert initial['actual'][0]!=other['actual'][0]


def test_insufficient_cohort_and_bad_device_rejected():
    data=prepare(*fixture())
    with pytest.raises(ValueError,match='device'):
        pilot(data,device='mps')
    with pytest.raises(ValueError,match='32'):
        pilot(prepare(*fixture(50)))


def test_planned_test_origins_do_not_depend_on_missing_targets():
    data=prepare(*fixture())
    initial=pilot(data)
    changed={**data,'variance':data['variance'].copy()}
    changed['variance'][160] = np.nan
    other=pilot(changed)
    assert initial['planned_test_origins']==other['planned_test_origins']
    assert other['unscored_test_origins']
    assert other['counts']['test'] < initial['counts']['test']
