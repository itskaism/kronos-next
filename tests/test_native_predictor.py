"""Offline contract tests and real Python-vs-Rust parity tests for NativeKronosPredictor."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import pytest

from kronos_ops.forecast_receipt import build_forecast_receipt, content_hash, validate_receipt
from kronos_ops.native_engine import NativeKronosPredictor
from model.forecast import COLUMNS, ForecastResult, json_safe


def _fake_files():
    return {
        'model': {
            'config.json': 'a' * 64,
            'model.safetensors': 'b' * 64,
        },
        'tokenizer': {
            'config.json': 'c' * 64,
            'model.safetensors': 'd' * 64,
        },
    }


class _FakeNativeEngine:
    """Lightweight stand-in for NativeForecastEngine with evidence_json/loaded_files/forecast_results."""

    def __init__(self, *, device='cpu', max_context=16, clip=5.0, supported_timeframes=(), evidence=True):
        self.requests = []
        self.provenances = []
        self._supported_timeframes = tuple(supported_timeframes)
        self._evidence = evidence
        if evidence:
            payload = {
                'files': _fake_files(),
                'clip': float(clip),
                'max_context': int(max_context),
                'supported_timeframes': list(self._supported_timeframes),
                'device': device,
            }
            self._evidence_json = json.dumps(payload)
        else:
            self._evidence_json = None

    @property
    def evidence_json(self):
        return self._evidence_json

    @property
    def loaded_files(self):
        return None if self._evidence_json is None else json.loads(self._evidence_json)['files']

    @property
    def timeframes(self):
        return () if self._evidence_json is None else tuple(json.loads(self._evidence_json)['supported_timeframes'])

    def forecast_results(self, request, *, provenance=None):
        if self._evidence_json is None:
            raise ValueError('forecast_results requires evidence=True when loading checkpoints')
        settings = json.loads(self._evidence_json)
        files_map = settings.pop('files')
        identities = {
            role: {
                'kind': 'native_loaded_files_v1',
                'sha256': content_hash(files),
                'config_sha256': files['config.json'],
                'weights_sha256': files['model.safetensors'],
            }
            for role, files in files_map.items()
        }
        snapshot = json.loads(json.dumps(request, allow_nan=False))
        self.requests.append(snapshot)
        self.provenances.append(json_safe(provenance or {}))

        results = {}
        for idx_s, spec in enumerate(snapshot['series']):
            horizon = len(spec['future_timestamps'])
            samples = int(spec['sample_count'])
            width = len(spec['values'][0])
            base = float(spec['values'][-1][3]) + idx_s * 0.5
            raw = np.empty((1, samples, horizon, 6), dtype=np.float32)
            for s in range(samples):
                for h in range(horizon):
                    open_v = base + h + 0.1 * s
                    close_v = open_v + 0.5
                    # Deliberately violate high/low/volume on sample 0 to verify raw vs repaired preservation.
                    high_v = open_v - 0.25 if s == 0 else close_v + 1.0
                    low_v = close_v + 0.25 if s == 0 else open_v - 1.0
                    vol_v = -2.0 if s == 0 else 10.0 + h
                    amt_v = -5.0 if s == 0 else vol_v * close_v
                    raw[0, s, h] = [open_v, high_v, low_v, close_v, vol_v, amt_v]
            repaired = raw.copy()
            repaired[..., 1] = np.maximum.reduce([raw[..., 1], raw[..., 0], raw[..., 3]])
            repaired[..., 2] = np.minimum.reduce([raw[..., 2], raw[..., 0], raw[..., 3]])
            repaired[..., 4:] = np.maximum(raw[..., 4:], 0.0)

            index = pd.DatetimeIndex(spec['future_timestamps'])
            tail = slice(-settings['max_context'], None)
            forecast_times = [t.isoformat() for t in index]
            context = [t.isoformat() for t in pd.DatetimeIndex(spec['timestamps'][tail])]
            series_meta = {
                'id': spec['id'],
                'data_hash_kind': 'native_v1_supplied_columns_and_consumed_rows',
                'data_sha256': content_hash({'columns': list(COLUMNS[:width]), 'values': spec['values'][tail]}),
                'context_timestamps': context,
                'forecast_timestamps': forecast_times,
                'timestamp_sha256': content_hash({'context': context, 'forecast': forecast_times,
                                                  'timezone': str(index.tz)}),
                'imputed': (['volume=zeros'] if width == 4 else []) +
                           (['amount=volume*mean_ohlc'] if width < 6 else []),
            }
            sampling = {
                'generator': 'native_splitmix64_inverse_cdf',
                'seed': spec['seed'],
                'sample_count': spec['sample_count'],
                'temperature': 1.0,
                'top_k': 0,
                'top_p': 0.9,
                **spec.get('sampling', {}),
            }
            if 'chunk_size' in spec:
                cs = int(spec['chunk_size'])
                chunks = []
                for offset in range(0, samples, cs):
                    chunks.append({'offset': offset, 'count': min(cs, samples - offset), 'seed': spec['seed']})
                sampling['chunks'] = chunks
            metadata = {
                'backend': 'native_libtorch',
                'request_id': snapshot['request_id'],
                'checkpoints': identities,
                'series': [series_meta],
                'declared_provenance': json_safe(provenance or {}),
                'sampling': sampling,
                'raw_quantiles': 'uncalibrated',
                'use_cache': snapshot.get('use_cache', False),
                **settings,
            }
            if spec.get('timeframe') is not None:
                from model.timeframes import TIMEFRAME_IDS
                metadata['conditioning'] = {
                    'kind': 'additive_timeframe_embedding',
                    'registry': dict(TIMEFRAME_IDS),
                    'supported_timeframes': settings['supported_timeframes'],
                    'timeframes': [spec['timeframe']],
                    'joint_context_fusion': False,
                }
            results[spec['id']] = ForecastResult(raw, repaired, (index,), metadata)
        return results


def _sample_frame(rows=8, *, cols=6, base=100.0):
    x = np.arange(rows, dtype=np.float64)
    data = {
        'open': base + x,
        'high': base + 3.0 + x,
        'low': base - 1.0 + x,
        'close': base + 1.0 + x,
    }
    if cols >= 5:
        data['volume'] = 5.0 + x
    if cols == 6:
        data['amount'] = (5.0 + x) * (base + 1.0 + x)
    return pd.DataFrame(data)


def test_offline_properties_and_single_series_forecast_and_predict():
    engine = _FakeNativeEngine(device='cpu', max_context=12, clip=4.5)
    predictor = NativeKronosPredictor.from_engine(engine)

    assert predictor.device == 'cpu'
    assert predictor.max_context == 12
    assert predictor.clip == 4.5
    assert predictor.generator == 'torch_multinomial'
    assert predictor.loaded_files == _fake_files()
    assert predictor.timeframes == ()
    assert predictor.engine is engine

    times = pd.date_range('2024-06-01 09:30:00', periods=10, freq='h')
    df = _sample_frame(6)
    res = predictor.forecast(df, times[:6], times[6:], 4, T=0.8, top_k=5, top_p=0.95,
                             sample_count=3, seed=42, use_cache=True,
                             provenance={'source': 'unit-test'}, chunk_size=2)
    assert isinstance(res, ForecastResult)
    assert res.raw_paths.shape == (1, 3, 4, 6)
    assert res.repaired_paths.shape == (1, 3, 4, 6)
    assert res.timestamps[0].equals(times[6:])
    assert res.metadata['sampling']['generator'] == 'torch_multinomial'
    assert res.metadata['sampling']['seed'] == 42
    assert res.metadata['sampling']['temperature'] == 0.8
    assert res.metadata['sampling']['top_k'] == 5
    assert res.metadata['sampling']['top_p'] == 0.95
    assert res.metadata['use_cache'] is True
    assert engine.requests[-1]['series'][0]['chunk_size'] == 2
    assert len(res.metadata['series'][0]['chunks']) == 2

    frame = predictor.predict(df, times[:6], times[6:], 4, T=0.8, top_k=5, top_p=0.95,
                              sample_count=3, seed=42, use_cache=True, chunk_size=2)
    assert isinstance(frame, pd.DataFrame)
    assert list(frame.columns) == list(COLUMNS)
    assert frame.index.equals(times[6:])
    pd.testing.assert_frame_equal(frame, res.mean_frame(kind='repaired'))


def test_offline_random_seed_when_none_and_explicit_splitmix_generator():
    engine = _FakeNativeEngine()
    predictor = NativeKronosPredictor.from_engine(engine, generator='native_splitmix64_inverse_cdf')
    assert predictor.generator == 'native_splitmix64_inverse_cdf'

    times = pd.date_range('2024-06-01 09:30:00', periods=8, freq='h')
    res = predictor.forecast(_sample_frame(5), times[:5], times[5:], 3, sample_count=2, seed=None)
    sent_seed = engine.requests[-1]['series'][0]['seed']
    assert isinstance(sent_seed, int) and 0 <= sent_seed < 2**63
    assert engine.requests[-1]['series'][0]['sampling']['generator'] == 'native_splitmix64_inverse_cdf'
    assert res.metadata['sampling']['generator'] == 'native_splitmix64_inverse_cdf'


@pytest.mark.parametrize('tz', ['America/New_York', 'UTC', None])
@pytest.mark.parametrize('as_series', [False, True])
def test_offline_timezone_preservation_and_wall_clock_request_formatting(tz, as_series):
    engine = _FakeNativeEngine(max_context=10)
    predictor = NativeKronosPredictor.from_engine(engine)
    times = pd.date_range('2024-01-15 09:30:00', periods=8, freq='h', tz=tz)
    x_ts = pd.Series(times[:5]) if as_series else times[:5]
    y_ts = pd.Series(times[5:]) if as_series else times[5:]

    res = predictor.forecast(_sample_frame(5), x_ts, y_ts, 3, sample_count=2, seed=7)
    assert res.timestamps[0].equals(times[5:])
    assert str(res.timestamps[0].tz) == str(times[5:].tz)
    assert res.metadata['forecast_timestamp_timezones'] == [str(times.tz) if tz is not None else None]
    assert res.metadata['series'][0]['context_timestamps'] == [t.isoformat() for t in times[:5]]
    assert res.metadata['series'][0]['forecast_timestamps'] == [t.isoformat() for t in times[5:]]
    assert res.metadata['series'][0]['timezone'] == str(times.tz)

    # Rust JSON request must carry wall-clock naive whole-second ISO strings.
    spec = engine.requests[-1]['series'][0]
    assert spec['timestamps'] == [
        '2024-01-15T09:30:00', '2024-01-15T10:30:00', '2024-01-15T11:30:00',
        '2024-01-15T12:30:00', '2024-01-15T13:30:00',
    ]
    assert spec['future_timestamps'] == [
        '2024-01-15T14:30:00', '2024-01-15T15:30:00', '2024-01-15T16:30:00',
    ]

    pred_df = predictor.predict(_sample_frame(5), x_ts, y_ts, 3, sample_count=2, seed=7)
    assert pred_df.index.equals(times[5:])

    receipt = build_forecast_receipt(res, provenance={'feed': 'unit'})
    recovered = validate_receipt(receipt)
    assert recovered.timestamps[0].equals(times[5:])


def test_offline_multi_series_batch_order_timezones_and_64_series_chunking():
    engine = _FakeNativeEngine(max_context=12, supported_timeframes=('M5', 'H1'))
    predictor = NativeKronosPredictor.from_engine(engine)
    assert predictor.timeframes == ('M5', 'H1')

    t_ny = pd.date_range('2024-03-01 09:30:00', periods=9, freq='h', tz='America/New_York')
    t_utc = pd.date_range('2024-03-01 14:00:00', periods=8, freq='5min', tz='UTC')
    df0 = _sample_frame(6, base=100.0)
    df1 = _sample_frame(5, base=200.0)

    res = predictor.forecast_batch(
        [df0, df1], [t_ny[:6], t_utc[:5]], [t_ny[6:], t_utc[5:]], 3,
        sample_count=2, seed=11, timeframes=['H1', 'M5'], provenance={'desk': 'sim'},
    )
    assert len(engine.requests) == 1
    assert [s['id'] for s in engine.requests[0]['series']] == ['s0', 's1']
    assert [s['timeframe'] for s in engine.requests[0]['series']] == ['H1', 'M5']
    assert res.raw_paths.shape == (2, 2, 3, 6)
    assert res.repaired_paths.shape == (2, 2, 3, 6)
    assert res.timestamps[0].equals(t_ny[6:])
    assert res.timestamps[1].equals(t_utc[5:])
    assert res.metadata['forecast_timestamp_timezones'] == ['America/New_York', 'UTC']
    assert res.metadata['conditioning']['timeframes'] == ['H1', 'M5']
    assert res.metadata['series'][0]['timeframe'] == 'H1'
    assert res.metadata['series'][1]['timeframe'] == 'M5'

    frames = predictor.predict_batch(
        [df0, df1], [t_ny[:6], t_utc[:5]], [t_ny[6:], t_utc[5:]], 3,
        sample_count=2, seed=11, timeframes=['H1', 'M5'],
    )
    assert len(frames) == 2
    assert frames[0].index.equals(t_ny[6:])
    assert frames[1].index.equals(t_utc[5:])
    pd.testing.assert_frame_equal(frames[0], res.mean_frame(0, kind='repaired'))
    pd.testing.assert_frame_equal(frames[1], res.mean_frame(1, kind='repaired'))

    receipt = build_forecast_receipt(res, provenance={'desk': 'sim'})
    validate_receipt(receipt)

    # Verify >64 series automatically splits into <=64-series native requests and stacks cleanly.
    engine_large = _FakeNativeEngine(max_context=12)
    pred_large = NativeKronosPredictor.from_engine(engine_large)
    base_t = pd.date_range('2024-03-01 09:00:00', periods=5, freq='h')
    dfs = [_sample_frame(3, base=50.0 + i) for i in range(66)]
    xs = [base_t[:3]] * 66
    ys = [base_t[3:]] * 66
    large_res = pred_large.forecast_batch(dfs, xs, ys, 2, sample_count=1, seed=5)
    assert len(engine_large.requests) == 2
    assert len(engine_large.requests[0]['series']) == 64
    assert len(engine_large.requests[1]['series']) == 2
    assert large_res.raw_paths.shape == (66, 1, 2, 6)
    assert len(large_res.metadata['request_ids']) == 2


def test_offline_missing_volume_amount_imputation_and_context_slicing():
    engine = _FakeNativeEngine(max_context=4)
    predictor = NativeKronosPredictor.from_engine(engine)
    times = pd.date_range('2024-05-01 00:00:00', periods=8, freq='h', tz='UTC')

    # 4-col OHLC with history longer than max_context=4
    res4 = predictor.forecast(_sample_frame(6, cols=4), times[:6], times[6:], 2, seed=1)
    assert len(engine.requests[-1]['series'][0]['values']) == 4
    assert len(engine.requests[-1]['series'][0]['values'][0]) == 4
    assert res4.metadata['series'][0]['imputed'] == ['volume=zeros', 'amount=volume*mean_ohlc']
    assert res4.metadata['series'][0]['context_timestamps'] == [t.isoformat() for t in times[2:6]]

    # 5-col OHLCV
    res5 = predictor.forecast(_sample_frame(4, cols=5), times[:4], times[4:6], 2, seed=1)
    assert len(engine.requests[-1]['series'][0]['values'][0]) == 5
    assert res5.metadata['series'][0]['imputed'] == ['amount=volume*mean_ohlc']

    # OHLC + amount (missing volume)
    df_amt_only = _sample_frame(4, cols=6).drop(columns=['volume'])
    res_amt = predictor.forecast(df_amt_only, times[:4], times[4:6], 2, seed=1)
    assert len(engine.requests[-1]['series'][0]['values'][0]) == 6
    assert all(row[4] == 0.0 for row in engine.requests[-1]['series'][0]['values'])
    assert res_amt.metadata['series'][0]['imputed'] == ['volume=zeros']


def test_offline_pin_and_unpin_checkpoint_identity_never_overwrites_native_hashes():
    engine = _FakeNativeEngine()
    predictor = NativeKronosPredictor.from_engine(engine)
    times = pd.date_range('2024-05-01 00:00:00', periods=6, freq='h')
    df = _sample_frame(4)

    baseline = predictor.forecast(df, times[:4], times[4:], 2, seed=3)
    native_model = dict(baseline.metadata['checkpoints']['model'])
    native_tok = dict(baseline.metadata['checkpoints']['tokenizer'])

    # Zero-arg KronosPredictor-compatible pin returns native identities.
    pinned_default = predictor.pin_checkpoint_identity()
    assert pinned_default['model'] == native_model
    assert pinned_default['tokenizer'] == native_tok

    # Dict-arg pin merges extra metadata alongside native hashes, never overwriting native hashes/kind.
    pinned = predictor.pin_checkpoint_identity({
        'model': {
            'repo_id': 'NeoQuasar/Kronos-small',
            'revision': '901c26c1',
            'kind': 'spoofed',
            'sha256': '0' * 64,
            'config_sha256': '1' * 64,
            'weights_sha256': '2' * 64,
        },
        'tokenizer': {'repo_id': 'NeoQuasar/Kronos-Tokenizer-base'},
    })
    assert pinned['model']['repo_id'] == 'NeoQuasar/Kronos-small'
    assert pinned['model']['sha256'] == native_model['sha256']
    assert pinned['model']['config_sha256'] == native_model['config_sha256']
    assert pinned['model']['weights_sha256'] == native_model['weights_sha256']
    assert pinned['model']['kind'] == 'native_loaded_files_v1'

    with_pin = predictor.forecast(df, times[:4], times[4:], 2, seed=3)
    assert with_pin.metadata['checkpoints']['model']['repo_id'] == 'NeoQuasar/Kronos-small'
    assert with_pin.metadata['checkpoints']['model']['sha256'] == native_model['sha256']
    assert with_pin.metadata['checkpoints']['model']['config_sha256'] == native_model['config_sha256']
    assert with_pin.metadata['checkpoints']['model']['weights_sha256'] == native_model['weights_sha256']
    assert with_pin.metadata['checkpoints']['tokenizer']['repo_id'] == 'NeoQuasar/Kronos-Tokenizer-base'

    # Receipt validation passes with pinned metadata intact.
    validate_receipt(build_forecast_receipt(with_pin, provenance={'source': 'pin-test'}))

    # Unpin restores native-only checkpoint metadata.
    predictor.unpin_checkpoint_identity()
    after_unpin = predictor.forecast(df, times[:4], times[4:], 2, seed=3)
    assert 'repo_id' not in after_unpin.metadata['checkpoints']['model']
    assert after_unpin.metadata['checkpoints']['model'] == native_model


def test_offline_negative_controls():
    engine = _FakeNativeEngine()
    with pytest.raises(ValueError, match='generator'):
        NativeKronosPredictor.from_engine(engine, generator='unknown_rng')
    with pytest.raises(ValueError, match='generator'):
        NativeKronosPredictor('/tmp/m', '/tmp/t', generator='unknown_rng')
    with pytest.raises(ValueError, match='evidence=True'):
        NativeKronosPredictor.from_engine(_FakeNativeEngine(evidence=False))

    predictor = NativeKronosPredictor.from_engine(engine)
    times = pd.date_range('2024-05-01 00:00:00', periods=8, freq='h')
    df = _sample_frame(5)

    # Invalid pin_checkpoint_identity inputs
    with pytest.raises(ValueError):
        predictor.pin_checkpoint_identity(['not', 'a', 'dict'])
    with pytest.raises(ValueError):
        predictor.pin_checkpoint_identity({'model': 'not-a-dict'})
    with pytest.raises(ValueError):
        predictor.pin_checkpoint_identity({'': {}})

    # Batch length mismatches & empty batch
    with pytest.raises(ValueError, match='consistent, nonzero'):
        predictor.forecast_batch([], [], [], 3)
    with pytest.raises(ValueError, match='consistent, nonzero'):
        predictor.forecast_batch([df, df], [times[:5]], [times[5:]], 3)
    with pytest.raises(ValueError, match='same number of rows'):
        predictor.forecast(df, times[:4], times[5:], 3)
    with pytest.raises(ValueError, match='y_timestamp length'):
        predictor.forecast(df, times[:5], times[5:7], 3)

    # NaT, sub-second, non-monotonic, duplicate, timezone mismatch, y[0] <= x[-1]
    nat_x = pd.DatetimeIndex([times[0], pd.NaT, times[2], times[3], times[4]])
    with pytest.raises(ValueError, match='finite, unique and increasing'):
        predictor.forecast(df, nat_x, times[5:], 3)

    subsec_x = pd.date_range('2024-05-01 00:00:00.250', periods=5, freq='s')
    subsec_y = pd.date_range('2024-05-01 00:00:05.000', periods=3, freq='s')
    with pytest.raises(ValueError, match='whole-second'):
        predictor.forecast(df, subsec_x, subsec_y, 3)

    subsec_y_bad = pd.date_range('2024-05-01 00:00:05.500', periods=3, freq='s')
    with pytest.raises(ValueError, match='whole-second'):
        predictor.forecast(df, pd.date_range('2024-05-01 00:00:00', periods=5, freq='s'), subsec_y_bad, 3)

    rev_x = times[:5][::-1]
    with pytest.raises(ValueError, match='finite, unique and increasing'):
        predictor.forecast(df, rev_x, times[5:], 3)

    with pytest.raises(ValueError, match='follow context'):
        predictor.forecast(df, times[:5], times[4:7], 3)

    with pytest.raises(ValueError, match='same timezone'):
        predictor.forecast(df, times[:5].tz_localize('UTC'), times[5:], 3)

    # DST fall-back wall-clock reversal in America/New_York
    dst_times = pd.date_range('2024-11-03 00:30:00', periods=8, freq='30min', tz='America/New_York')
    with pytest.raises(ValueError, match='wall-clock'):
        predictor.forecast(_sample_frame(5), dst_times[:5], dst_times[5:], 3)

    # Timeframe mismatches
    with pytest.raises(ValueError, match='Legacy model'):
        predictor.forecast(df, times[:5], times[5:], 3, timeframe='H1')

    cond_pred = NativeKronosPredictor.from_engine(_FakeNativeEngine(supported_timeframes=('H1',)))
    with pytest.raises(ValueError, match='one timeframe name per series'):
        cond_pred.forecast_batch([df, df], [times[:5], times[:5]], [times[5:], times[5:]], 3, timeframes=['H1'])
    with pytest.raises(ValueError, match='not supported'):
        cond_pred.forecast(df, times[:5], times[5:], 3, timeframe='M5')

    # Non-finite OHLC values and missing columns
    bad_nan = df.copy()
    bad_nan.loc[2, 'close'] = np.nan
    with pytest.raises(ValueError, match='NaN or infinite'):
        predictor.forecast(bad_nan, times[:5], times[5:], 3)

    bad_inf = df.copy()
    bad_inf.loc[1, 'high'] = np.inf
    with pytest.raises(ValueError, match='NaN or infinite'):
        predictor.forecast(bad_inf, times[:5], times[5:], 3)

    bad_overflow = df.copy()
    bad_overflow.loc[0, 'open'] = 1e300
    with pytest.raises(ValueError, match='NaN or infinite'):
        predictor.forecast(bad_overflow, times[:5], times[5:], 3)

    with pytest.raises(ValueError, match='Price columns'):
        predictor.forecast(df.drop(columns=['close']), times[:5], times[5:], 3)

    # Invalid sampling/control parameters
    with pytest.raises(ValueError, match='seed'):
        predictor.forecast(df, times[:5], times[5:], 3, seed=-1)
    with pytest.raises(ValueError, match='use_cache'):
        predictor.forecast(df, times[:5], times[5:], 3, use_cache='yes')
    with pytest.raises(ValueError, match='chunk_size'):
        predictor.forecast(df, times[:5], times[5:], 3, chunk_size=0)


@pytest.fixture(scope='module')
def tiny_native_checkpoints(tmp_path_factory):
    import torch
    from tests.test_core_numerics import tiny_pair

    root = tmp_path_factory.mktemp('native-predictor-checkpoints')
    with torch.random.fork_rng():
        torch.manual_seed(23)
        model, tokenizer = tiny_pair(dropout=0.0)
    model.save_pretrained(root / 'model')
    tokenizer.save_pretrained(root / 'tokenizer')
    return str(root / 'model'), str(root / 'tokenizer')


@pytest.mark.parametrize('use_cache', [False, True])
def test_native_predictor_matches_python_predictor_single_and_batch(tiny_native_checkpoints, use_cache):
    import os
    import torch  # noqa: F401 - register application libtorch before importing _kronos_native
    if os.environ.get('KRONOS_TEST_NATIVE_MODULE') == '1':
        import _kronos_native  # noqa: F401
    else:
        pytest.importorskip('_kronos_native')
    from model import Kronos, KronosPredictor, KronosTokenizer
    from kronos_ops.native_engine import NativeForecastEngine

    model_dir, tok_dir = tiny_native_checkpoints
    py_predictor = KronosPredictor(
        Kronos.from_pretrained(model_dir, strict=True),
        KronosTokenizer.from_pretrained(tok_dir, strict=True),
        device='cpu',
        max_context=12,
    )
    native_predictor = NativeKronosPredictor(
        model_dir, tok_dir, device='cpu', max_context=12, generator='torch_multinomial'
    )

    ny_times = pd.date_range('2024-01-15 09:30:00', periods=15, freq='h', tz='America/New_York')
    x_ts, y_ts = ny_times[:10], ny_times[10:]
    df0 = _sample_frame(10, cols=6, base=100.0)
    df1 = _sample_frame(10, cols=6, base=150.0)

    # 1. Single-series greedy (top_k=1): exact 0 diff on paths and predict DataFrame.
    native_greedy = native_predictor.forecast(
        df0, x_ts, y_ts, 5, T=1.0, top_k=1, top_p=1.0, sample_count=2, seed=17, use_cache=use_cache
    )
    py_greedy = py_predictor.forecast(
        df0, x_ts, y_ts, 5, T=1.0, top_k=1, top_p=1.0, sample_count=2, verbose=False, seed=17, use_cache=use_cache
    )
    np.testing.assert_array_equal(native_greedy.raw_paths, py_greedy.raw_paths)
    np.testing.assert_array_equal(native_greedy.repaired_paths, py_greedy.repaired_paths)
    assert native_greedy.timestamps[0].equals(y_ts)

    native_pred_df = native_predictor.predict(
        df0, x_ts, y_ts, 5, T=1.0, top_k=1, top_p=1.0, sample_count=2, seed=17, use_cache=use_cache
    )
    py_pred_df = py_predictor.predict(
        df0, x_ts, y_ts, 5, T=1.0, top_k=1, top_p=1.0, sample_count=2, verbose=False, seed=17, use_cache=use_cache
    )
    pd.testing.assert_frame_equal(native_pred_df, py_pred_df, check_exact=True)

    # 2. Single-series stochastic torch_multinomial: matches Python within rtol=3e-6, atol=3e-5.
    native_stoch = native_predictor.forecast(
        df0, x_ts, y_ts, 5, T=0.87, top_k=13, top_p=0.91, sample_count=4, seed=17, use_cache=use_cache
    )
    py_stoch = py_predictor.forecast(
        df0, x_ts, y_ts, 5, T=0.87, top_k=13, top_p=0.91, sample_count=4, verbose=False, seed=17, use_cache=use_cache
    )
    np.testing.assert_allclose(native_stoch.raw_paths, py_stoch.raw_paths, rtol=3e-6, atol=3e-5)
    np.testing.assert_allclose(native_stoch.repaired_paths, py_stoch.repaired_paths, rtol=3e-6, atol=3e-5)
    native_stoch_df = native_predictor.predict(
        df0, x_ts, y_ts, 5, T=0.87, top_k=13, top_p=0.91, sample_count=4, seed=17, use_cache=use_cache
    )
    py_stoch_df = py_predictor.predict(
        df0, x_ts, y_ts, 5, T=0.87, top_k=13, top_p=0.91, sample_count=4, verbose=False, seed=17, use_cache=use_cache
    )
    np.testing.assert_allclose(native_stoch_df.to_numpy(), py_stoch_df.to_numpy(), rtol=3e-6, atol=3e-5)
    assert native_stoch_df.index.equals(y_ts)

    # 3. B=2 batch greedy (top_k=1): exact 0 diff vs KronosPredictor.forecast_batch & predict_batch.
    native_batch_greedy = native_predictor.forecast_batch(
        [df0, df1], [x_ts, x_ts], [y_ts, y_ts], 5,
        T=1.0, top_k=1, top_p=1.0, sample_count=2, seed=17, use_cache=use_cache,
    )
    py_batch_greedy = py_predictor.forecast_batch(
        [df0, df1], [x_ts, x_ts], [y_ts, y_ts], 5,
        T=1.0, top_k=1, top_p=1.0, sample_count=2, verbose=False, seed=17, use_cache=use_cache,
    )
    np.testing.assert_array_equal(native_batch_greedy.raw_paths, py_batch_greedy.raw_paths)
    np.testing.assert_array_equal(native_batch_greedy.repaired_paths, py_batch_greedy.repaired_paths)

    native_batch_dfs = native_predictor.predict_batch(
        [df0, df1], [x_ts, x_ts], [y_ts, y_ts], 5,
        T=1.0, top_k=1, top_p=1.0, sample_count=2, seed=17, use_cache=use_cache,
    )
    py_batch_dfs = py_predictor.predict_batch(
        [df0, df1], [x_ts, x_ts], [y_ts, y_ts], 5,
        T=1.0, top_k=1, top_p=1.0, sample_count=2, verbose=False, seed=17, use_cache=use_cache,
    )
    for n_df, p_df in zip(native_batch_dfs, py_batch_dfs):
        pd.testing.assert_frame_equal(n_df, p_df, check_exact=True)

    # 4. B=2 batch stochastic torch_multinomial: each independent series matches Python's seeded single-series draw.
    native_batch_stoch = native_predictor.forecast_batch(
        [df0, df1], [x_ts, x_ts], [y_ts, y_ts], 5,
        T=0.87, top_k=13, top_p=0.91, sample_count=4, seed=17, use_cache=use_cache,
    )
    for idx, df in enumerate((df0, df1)):
        expected_i = py_predictor.forecast(
            df, x_ts, y_ts, 5, T=0.87, top_k=13, top_p=0.91, sample_count=4,
            verbose=False, seed=17, use_cache=use_cache,
        )
        np.testing.assert_allclose(native_batch_stoch.raw_paths[idx:idx + 1], expected_i.raw_paths, rtol=3e-6, atol=3e-5)
        np.testing.assert_allclose(native_batch_stoch.repaired_paths[idx:idx + 1], expected_i.repaired_paths, rtol=3e-6, atol=3e-5)

    # 5. from_engine reuses an already-loaded engine and matches identically.
    shared_engine = NativeForecastEngine(model_dir, tok_dir, device='cpu', max_context=12, evidence=True)
    wrapped = NativeKronosPredictor.from_engine(shared_engine)
    wrapped_res = wrapped.forecast(
        df0, x_ts, y_ts, 5, T=1.0, top_k=1, top_p=1.0, sample_count=2, seed=17, use_cache=use_cache
    )
    np.testing.assert_array_equal(wrapped_res.raw_paths, native_greedy.raw_paths)

    # 6. Receipt build + validation succeeds on real native ForecastResult (B=1 and B=2, tz-aware, pinned).
    native_predictor.pin_checkpoint_identity({'model': {'source': 'tiny_pair'}})
    pinned_batch = native_predictor.forecast_batch(
        [df0, df1], [x_ts, x_ts], [y_ts, y_ts], 5,
        T=0.87, top_k=13, top_p=0.91, sample_count=2, seed=19, use_cache=use_cache,
        provenance={'calendar': 'NYSE', 'instrument': 'SYNTH'},
    )
    for res_obj in (native_stoch, pinned_batch):
        receipt = build_forecast_receipt(res_obj, provenance={'calendar': 'NYSE', 'instrument': 'SYNTH'})
        recovered = validate_receipt(receipt)
        np.testing.assert_array_equal(recovered.raw_paths, res_obj.raw_paths)
        np.testing.assert_array_equal(recovered.repaired_paths, res_obj.repaired_paths)
        assert all(a.equals(b) for a, b in zip(recovered.timestamps, res_obj.timestamps))
    native_predictor.unpin_checkpoint_identity()
