"""Isolated JSON client for kronos-rs; never loads another libtorch into Python.

The subprocess boundary intentionally supports different torch/libtorch builds.
This is not an in-process native Python binding and includes process/model-load
cost on every call. Only the explicit torch_multinomial generator uses PyTorch's draw algorithm.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

MAX_REQUEST_BYTES = 32 * 1024 * 1024
MAX_RESPONSE_BYTES = 128 * 1024 * 1024
_COLUMNS = ['open', 'high', 'low', 'close', 'volume', 'amount']


class RustForecastError(RuntimeError):
    """The native worker failed or returned an invalid/mismatched response."""


def _require(condition, message):
    if not condition:
        raise RustForecastError(message)


def _rows(value, count, label):
    _require(isinstance(value, list) and len(value) == count, f'{label}: wrong row count')
    for row in value:
        _require(isinstance(row, list) and len(row) == 6, f'{label}: expected six feature columns')
        _require(all(type(number) in (int, float) and math.isfinite(number) for number in row),
                 f'{label}: all feature values must be finite numbers')


def _validate_response(result, request):
    _require(isinstance(result, dict) and result.get('schema_version') == 1, 'Unsupported Rust response schema')
    _require(result.get('request_id') == request['request_id'], 'Rust response request_id mismatch')
    _require(result.get('columns') == _COLUMNS, 'Rust response feature columns mismatch')
    results = result.get('series')
    _require(isinstance(results, list) and len(results) == len(request['series']), 'Rust response series count mismatch')
    for row, spec in zip(results, request['series']):
        _require(isinstance(row, dict) and row.get('id') == spec['id'], 'Rust response series identity/order mismatch')
        horizon, samples = len(spec['future_timestamps']), spec['sample_count']
        _require(row.get('timestamps') == spec['future_timestamps'], 'Rust response horizon/sample/timestamp mismatch')
        if 'chunk_size' in spec:
            chunks = row.get('chunks')
            _require(isinstance(chunks, list) and chunks, 'Rust response missing chunk information')
            offset = 0
            size = None
            for part in chunks:
                _require(isinstance(part, dict) and type(part.get('offset')) is int and part['offset'] == offset
                         and type(part.get('count')) is int and 0 < part['count'] <= spec['chunk_size']
                         and type(part.get('seed')) is int and 0 <= part['seed'] < 2 ** 64,
                         'Invalid Rust chunk descriptor')
                size = part['count'] if size is None else size
                _require(part['count'] == min(size, samples - offset), 'Invalid Rust chunk size/order')
                offset += part['count']
            _require(offset == samples, 'Incomplete Rust chunk stream')
            if len(chunks) == 1:
                _require(chunks[0]['seed'] == spec['seed'], 'Single chunk changed the request seed')
        _rows(row.get('mean'), horizon, 'mean')
        for name in ('raw_paths', 'repaired_paths'):
            paths = row.get(name)
            _require(isinstance(paths, list) and len(paths) == samples, f'{name}: wrong sample count')
            for path in paths:
                _rows(path, horizon, name)
    return result


def forecast_rust(request, *, executable, model_dir, tokenizer_dir, device='cpu',
                  max_context=512, clip=5.0, timeout=60.0):
    """Execute a bounded batch with one process and one model load for all series.

    Use this for offline batches when a separate native runtime is required.
    A repeated call reloads the model: combine independent series in one request
    to amortize loading. A reused Python predictor is preferable for interactive
    single-series requests unless measurements justify the process boundary.

    The native schema is documented in rust/README.md. Returned data is a plain
    validated dictionary, keeping this boundary independent of Python torch.
    """
    if (not isinstance(request, dict) or request.get('schema_version') != 1
            or type(request.get('request_id')) is not str or not request['request_id']
            or not isinstance(request.get('series'), list) or not request['series']):
        raise ValueError('A schema-version-1 request with request_id and series is required')
    for item in request['series']:
        if (not isinstance(item, dict) or not {'id', 'future_timestamps', 'sample_count', 'seed'} <= item.keys()
                or type(item['id']) is not str or not isinstance(item['future_timestamps'], list)
                or type(item['sample_count']) is not int or item['sample_count'] <= 0
                or type(item['seed']) is not int or not 0 <= item['seed'] < 2 ** 64):
            raise ValueError('Every series needs an id, future timestamps, positive sample count and uint64 seed')
        if 'chunk_size' in item and (type(item['chunk_size']) is not int or not 0 < item['chunk_size'] < 2 ** 63):
            raise ValueError('chunk_size must be a positive signed 64-bit integer')
    if device not in ('cpu', 'cuda', 'auto'):
        raise ValueError('device must be cpu, cuda or auto')
    if type(request.get('use_cache', False)) is not bool:
        raise ValueError('use_cache must be a JSON boolean')
    if type(max_context) is not int or max_context <= 0:
        raise ValueError('max_context must be a positive integer')
    if type(clip) not in (float, int) or not math.isfinite(clip) or clip <= 0:
        raise ValueError('clip must be finite and positive')
    if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('timeout must be finite and positive')
    payload = json.dumps(request, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
    if len(payload) > MAX_REQUEST_BYTES:
        raise ValueError('JSON request exceeds 32 MiB')
    binary = Path(executable).expanduser().resolve(strict=True)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError('executable must be an executable local kronos-rs file')
    directories = [Path(value).expanduser().resolve(strict=True) for value in (model_dir, tokenizer_dir)]
    if any(not directory.is_dir() for directory in directories):
        raise ValueError('model_dir and tokenizer_dir must be existing local directories')
    command = [str(binary), 'forecast-json', '--model', str(directories[0]), '--tokenizer', str(directories[1]),
               '--request', '-', '--device', device, '--max-context', str(max_context), '--clip', str(clip)]
    # Temporary files avoid an unbounded in-memory capture if a worker fails noisily.
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        try:
            completed = subprocess.run(command, input=payload, stdout=stdout, stderr=stderr,
                                       timeout=timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f'Rust forecast exceeded timeout={timeout:g} seconds') from exc
        if completed.returncode:
            stderr.seek(0)
            detail = stderr.read(16384).decode('utf-8', errors='replace').strip()
            raise RustForecastError(f'Rust forecast exited {completed.returncode}: {detail}')
        if stdout.tell() > MAX_RESPONSE_BYTES:
            raise RustForecastError('Rust response exceeds 128 MiB')
        stdout.seek(0)
        def reject_constant(value):
            raise ValueError(f'Nonfinite JSON constant {value}')
        try:
            result = json.loads(stdout.read(), parse_constant=reject_constant)
        except (ValueError, UnicodeDecodeError) as exc:
            raise RustForecastError('Rust worker returned invalid/nonfinite JSON') from exc
    return _validate_response(result, request)
