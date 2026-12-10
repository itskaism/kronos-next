"""Process/protocol controls; fixtures do not claim native model or performance parity."""
import copy
import json
import os
from pathlib import Path
import sys

import pytest

from kronos_ops.rust_client import RustForecastError, forecast_rust


def request():
    return {'schema_version': 1, 'request_id': 'test',
            'series': [{'id': 'fixture', 'timestamps': ['2024-01-01T00:00:00Z'],
                        'values': [[1, 2, 0, 1, 0, 0]], 'future_timestamps': ['2024-01-01T01:00:00Z'],
                        'sample_count': 3, 'seed': 17}]}


def worker(tmp_path, mode='valid'):
    binary = tmp_path / f'worker-{mode}'
    binary.write_text(f'''#!{sys.executable}
import json, sys, time
mode = {mode!r}
assert sys.argv[1] == 'forecast-json' and sys.argv[sys.argv.index('--request') + 1] == '-'
payload = sys.stdin.buffer.read()
req = json.loads(payload)
if mode == 'failed':
    print('deliberate fixture failure', file=sys.stderr)
    sys.exit(7)
if mode == 'timeout':
    time.sleep(5)
out = {{'schema_version':1, 'request_id':req['request_id'], 'columns':['open','high','low','close','volume','amount'], 'series':[]}}
for spec in req['series']:
    n, h = spec['sample_count'], len(spec['future_timestamps'])
    out['series'].append({{'id':spec['id'],'timestamps':spec['future_timestamps'],
        'mean':[[0.]*6 for _ in range(h)],
        'raw_paths':[[[0.]*6 for _ in range(h)] for _ in range(n)],
        'repaired_paths':[[[0.]*6 for _ in range(h)] for _ in range(n)]}})
if mode == 'wrong_id': out['request_id'] = 'different'
if mode == 'wrong_shape': out['series'][0]['raw_paths'].pop()
if mode == 'nonfinite': out['series'][0]['mean'][0][0] = float('nan')
print(json.dumps(out))
''')
    binary.chmod(0o755)
    return binary


@pytest.mark.parametrize('use_cache', [False, True])
def test_real_process_roundtrip_and_input_immutability(tmp_path, use_cache):
    data = request()
    data['use_cache'] = use_cache
    original = copy.deepcopy(data)
    result = forecast_rust(data, executable=worker(tmp_path), model_dir=tmp_path, tokenizer_dir=tmp_path)
    assert data == original
    assert len(result['series'][0]['raw_paths']) == 3


@pytest.mark.parametrize('mode,match', [('failed', 'exited 7'), ('wrong_id', 'request_id'),
                                      ('wrong_shape', 'sample count'),
                                      ('nonfinite', 'invalid/nonfinite JSON')])
def test_worker_failures_or_unrelated_results_are_rejected(tmp_path, mode, match):
    with pytest.raises(RustForecastError, match=match):
        forecast_rust(request(), executable=worker(tmp_path, mode), model_dir=tmp_path, tokenizer_dir=tmp_path)


def test_timeout_is_not_returned_as_success(tmp_path):
    with pytest.raises(TimeoutError, match='timeout'):
        forecast_rust(request(), executable=worker(tmp_path, 'timeout'), model_dir=tmp_path,
                      tokenizer_dir=tmp_path, timeout=.1)


@pytest.mark.parametrize('change', [{'device': 'mps'}, {'max_context': 0}, {'clip': float('nan')}, {'timeout': 0}])
def test_invalid_execution_options_fail_before_process(tmp_path, change):
    with pytest.raises(ValueError):
        forecast_rust(request(), executable=tmp_path / 'absent', model_dir=tmp_path, tokenizer_dir=tmp_path, **change)


@pytest.fixture(scope='module')
def native_checkpoints(tmp_path_factory):
    model = os.environ.get('KRONOS_RUST_TEST_MODEL')
    tokenizer = os.environ.get('KRONOS_RUST_TEST_TOKENIZER')
    if model or tokenizer:
        if not (model and tokenizer):
            pytest.fail('Provide both native test checkpoint directories or neither')
        return model, tokenizer
    import torch
    from tests.test_core_numerics import tiny_pair
    root = tmp_path_factory.mktemp('rust-native-checkpoints')
    with torch.random.fork_rng():
        torch.manual_seed(23)
        model, tokenizer = tiny_pair(dropout=0.)
    model.save_pretrained(root / 'model')
    tokenizer.save_pretrained(root / 'tokenizer')
    return root / 'model', root / 'tokenizer'


@pytest.mark.skipif(not os.environ.get('KRONOS_TEST_NATIVE_MODULE'), reason='requires real native extension')
def test_resident_torch_multinomial_matches_private_python_generator(native_checkpoints):
    import numpy as np
    import pandas as pd
    import torch
    from model import Kronos, KronosPredictor, KronosTokenizer
    from kronos_ops.forecast_chunks import forecast_in_chunks
    from kronos_ops.native_engine import NativeForecastEngine

    model, tok = map(str, native_checkpoints)
    device = os.environ.get('KRONOS_TEST_NATIVE_DEVICE', 'cpu')
    predictor = KronosPredictor(Kronos.from_pretrained(model, strict=True),
                                KronosTokenizer.from_pretrained(tok, strict=True), device=device, max_context=12)
    engine = NativeForecastEngine(model, tok, device=device, max_context=12, evidence=True)
    times = pd.date_range('2024-01-01', periods=15, freq='h', tz='UTC')
    x = np.arange(10, dtype=np.float32)
    frame = pd.DataFrame(dict(open=100+x, high=103+x, low=99+x, close=101+x, volume=5+x, amount=(5+x)*(101+x)))
    state = torch.cuda.get_rng_state if device == 'cuda' else torch.get_rng_state
    before = state().clone()
    first = None
    for cache, size, seed in [(False, 4, 17), (True, 4, 17), (True, 2, 2**32+7), (False, 4, 19)]:
        spec = dict(id='s', timestamps=[v.isoformat() for v in times[:10]], values=frame.values.tolist(),
                    future_timestamps=[v.isoformat() for v in times[10:]], sample_count=4, seed=seed,
                    sampling=dict(generator='torch_multinomial', temperature=.87, top_p=.91, top_k=13))
        if size < 4:
            spec['chunk_size'] = size
        req = dict(schema_version=1, request_id='oracle', series=[spec], use_cache=cache)
        actual = engine.forecast_results(req)['s']
        expected = forecast_in_chunks(predictor, frame, times[:10], times[10:], 5, sample_count=4, seed=seed,
                                      chunk_size=size, use_cache=cache, verbose=False, top_k=13, T=.87, top_p=.91)
        for key in ('raw_paths', 'repaired_paths'):
            np.testing.assert_allclose(getattr(actual,key), getattr(expected,key), rtol=3e-6, atol=3e-5)
        assert actual.metadata['sampling']['generator'] == 'torch_multinomial'
        if size == 2:
            worker = forecast_rust(req, executable=os.environ['KRONOS_RUST_BIN'], model_dir=model,
                                   tokenizer_dir=tok, device=device, max_context=12)
            np.testing.assert_array_equal(np.asarray(worker['series'][0]['raw_paths'], dtype=np.float32), actual.raw_paths[0])
        if first is None:
            first = actual.raw_paths
        if seed == 19:
            assert not np.array_equal(first,actual.raw_paths)
    assert torch.equal(before,state())


@pytest.mark.skipif(not os.environ.get('KRONOS_TEST_NATIVE_MODULE'), reason='Requires the in-process extension')
def test_resident_result_binds_loaded_bytes_and_consumed_history(native_checkpoints, tmp_path):
    import hashlib
    import numpy as np
    from model.forecast import ForecastResult
    from kronos_ops.native_engine import NativeForecastEngine
    from kronos_ops.forecast_receipt import build_forecast_receipt, content_hash, validate_receipt

    model, tokenizer = map(Path, native_checkpoints)
    local = tmp_path / 'checkpoint'
    local.symlink_to(model, target_is_directory=True)
    engine = NativeForecastEngine(local, tokenizer, max_context=1, evidence=True,
                                  device=os.environ.get('KRONOS_TEST_NATIVE_DEVICE', 'cpu'))
    local.unlink()
    data = request()
    spec = data['series'][0]
    spec['timestamps'].insert(0, '2023-12-31T23:00:00Z')
    spec['values'] = [[9, 9, 9, 9], [4, 5, 2, 3]]
    first = engine.forecast_results(data, provenance={'feed': 'test'})['fixture']
    for role, directory in [('model', model), ('tokenizer', tokenizer)]:
        files = {}
        for filename in ['config.json','model.safetensors']:
            with (directory/filename).open('rb') as reader:
                files[filename] = hashlib.file_digest(reader, 'sha256').hexdigest()
        assert first.metadata['checkpoints'][role]['sha256'] == content_hash(files)
    spec['values'][0][0] += 5
    assert first.to_dict() == engine.forecast_results(data, provenance={'feed':'test'})['fixture'].to_dict()
    spec['values'][1][0] += 1
    changed = engine.forecast_results(data)['fixture']
    assert changed.metadata['series'][0]['data_sha256'] != first.metadata['series'][0]['data_sha256']
    assert changed.metadata['series'][0]['context_timestamps'] == ['2024-01-01T00:00:00+00:00']
    receipt = build_forecast_receipt(first, provenance={'feed':'test'})
    validate_receipt(receipt)
    recovered = ForecastResult.from_dict(receipt['forecast'])
    np.testing.assert_array_equal(recovered.raw_paths, first.raw_paths)
    np.testing.assert_array_equal(recovered.repaired_paths, first.repaired_paths)


@pytest.mark.skipif(not os.environ.get('KRONOS_TEST_NATIVE_MODULE'), reason='Requires the in-process extension')
def test_resident_engine_reuses_weights_and_matches_worker(native_checkpoints, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from kronos_ops.native_engine import NativeForecastEngine

    model, tokenizer = native_checkpoints
    local = tmp_path / 'model'
    local.symlink_to(model, target_is_directory=True)
    device = os.environ.get('KRONOS_TEST_NATIVE_DEVICE', 'cpu')
    opts = dict(device=device, max_context=32)
    engine = NativeForecastEngine(local, tokenizer, **opts)
    local.unlink()  # A second load through the original path cannot succeed.
    data = request()
    data['series'][0].update(chunk_size=2, sample_count=5)
    variants = [dict(data, use_cache=cache) for cache in [False, True]]
    expected = [forecast_rust(q, executable=os.environ['KRONOS_RUST_BIN'], model_dir=model,
                              tokenizer_dir=tokenizer, **opts) for q in variants]
    monkeypatch.setattr('subprocess.run', lambda *a, **kw: pytest.fail('unexpected worker process'))
    with pytest.raises(ValueError, match='nonempty|unique'):
        engine.forecast(dict(data, series=data['series'] * 2))
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(engine.forecast, variants)) == expected


@pytest.mark.skipif(not os.environ.get('KRONOS_RUST_BIN'), reason='Requires a compiled native worker')
@pytest.mark.parametrize('limit', [2, 5])
def test_native_chunks_replay_the_python_seed_schedule(native_checkpoints, limit):
    from kronos_ops.forecast_chunks import chunk_seed
    import numpy as np
    model, tokenizer = native_checkpoints
    opts = dict(executable=os.environ['KRONOS_RUST_BIN'], model_dir=model, tokenizer_dir=tokenizer,
                max_context=32, device=os.environ.get('KRONOS_CHUNK_TEST_DEVICE', 'cpu'))
    data = request()
    spec = data['series'][0]
    spec.update(sample_count=5, chunk_size=limit, seed=2**32 + 3)
    actual = forecast_rust(data, **opts)['series'][0]
    del spec['chunk_size']
    paths = {'raw_paths': [], 'repaired_paths': []}
    for i, offset in enumerate(range(0, 5, limit)):
        size = min(limit, 5 - offset)
        seed = 2**32 + 3 if limit == 5 else chunk_seed(2**32 + 3, i)
        assert actual['chunks'][i] == dict(offset=offset, count=size, seed=seed)
        spec.update(sample_count=size, seed=seed)
        standalone = forecast_rust(data, **opts)['series'][0]
        for name in paths:
            paths[name].extend(standalone[name])
    for name in paths:
        assert actual[name] == paths[name]
    np.testing.assert_allclose(actual['mean'], np.mean(paths['repaired_paths'], axis=0), rtol=2e-6, atol=1e-5)


@pytest.mark.skipif(not os.environ.get('KRONOS_RUST_BIN'), reason='Requires a compiled native worker')
@pytest.mark.parametrize('use_cache', [False, True])
def test_actual_native_worker_roundtrip(native_checkpoints, use_cache):
    model, tokenizer = native_checkpoints
    options = {'executable': os.environ['KRONOS_RUST_BIN'], 'model_dir': model,
               'tokenizer_dir': tokenizer, 'max_context': 6}
    data = request()
    data['use_cache'] = use_cache
    first = data['series'][0]
    first['timestamps'] = [f'2024-01-01T0{hour}:00:00Z' for hour in range(4)]
    first['values'] = [[100 + i, 102 + i, 99 + i, 101 + i, 0, 0] for i in range(4)]
    # Four history rows and five future rows cross the six-row cache boundary.
    first['future_timestamps'] = [f'2024-01-01T0{hour}:00:00Z' for hour in range(4, 9)]
    second = copy.deepcopy(first)
    second.update(id='fixture-second', seed=19)
    data['series'].append(second)
    actual = forecast_rust(data, **options)
    assert actual == forecast_rust(data, **options)
    assert len(actual['series']) == 2
    assert all(len(row['raw_paths']) == 3 for row in actual['series'])
    data['series'].reverse()
    reversed_result = forecast_rust(data, **options)
    assert {row['id']: row for row in actual['series']} == {row['id']: row for row in reversed_result['series']}


@pytest.mark.skipif(not os.environ.get('KRONOS_RUST_BIN'), reason='Requires a compiled native worker')
@pytest.mark.parametrize('width', [4, 5, 6])
@pytest.mark.parametrize('use_cache', [False, True])
def test_native_optional_channels_match_explicit_imputation(native_checkpoints, width, use_cache):
    model, tokenizer = native_checkpoints
    options = {'executable': os.environ['KRONOS_RUST_BIN'], 'model_dir': model,
               'tokenizer_dir': tokenizer, 'max_context': 6}
    data = request()
    data['use_cache'] = use_cache
    data['series'][0]['values'] = [[100, 102, 99, 101, 2, 777][:width]]
    explicit = copy.deepcopy(data)
    if width == 4:
        explicit['series'][0]['values'][0] += [0, 0]
    elif width == 5:
        explicit['series'][0]['values'][0] += [201]
    assert forecast_rust(data, **options) == forecast_rust(explicit, **options)


@pytest.mark.skipif(not os.environ.get('KRONOS_RUST_BIN'), reason='Requires a compiled native worker')
@pytest.mark.parametrize('change', ['timestamps', 'columns', 'sampling', 'allocation'])
def test_native_errors_reach_the_client(native_checkpoints, change):
    model, tokenizer = native_checkpoints
    data = request()
    row = data['series'][0]
    if change == 'timestamps': row['future_timestamps'] = row['timestamps']
    elif change == 'columns': row['values'] = [[1, 2, 3]]
    elif change == 'sampling': row['sampling'] = {'top_p': -1}
    else: row['sample_count'] = 2_000_000
    with pytest.raises(RustForecastError, match='exited'):
        forecast_rust(data, executable=os.environ['KRONOS_RUST_BIN'], model_dir=model, tokenizer_dir=tokenizer)


def test_batch_starts_exactly_one_worker(tmp_path, monkeypatch):
    import subprocess
    real_run = subprocess.run
    calls = []
    def counted(*args, **kwargs):
        calls.append(args[0])
        return real_run(*args, **kwargs)
    monkeypatch.setattr(subprocess, 'run', counted)
    data = request()
    other = copy.deepcopy(data['series'][0]); other['id'] = 'second'
    data['series'].append(other)
    result = forecast_rust(data, executable=worker(tmp_path), model_dir=tmp_path, tokenizer_dir=tmp_path)
    assert len(calls) == 1 and len(result['series']) == 2
