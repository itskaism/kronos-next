"""One-time, resumable CSV-to-gzip migration of a published tick generation."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from .qdm import _atomic_json, _lock, external_busy
from .qdm_dataset import _identity, _sync_directory, require_qdm_space
from .qdm_ticks import (GZIP_FILENAME, MANIFEST, _filename, _manifest,
                        _storage_digest, _validate)

CHUNK = 8 * 1024 * 1024
WORKSPACE = '.qdm-ticks-gzip-migration'


def _verify_stream(source, compressed, summary):
    """Compare every byte, count every row, and rehash the decompressed stream."""
    digest = hashlib.sha256()
    size = lines = 0
    last = b''
    with source.open('rb') as old, gzip.open(compressed, 'rb') as new:
        while True:
            left, right = old.read(CHUNK), new.read(CHUNK)
            if left != right:
                raise ValueError('Migration decompressed stream differs from original CSV')
            if not right:
                break
            digest.update(right)
            size += len(right)
            lines += right.count(b'\n')
            last = right[-1:]
    rows = lines + int(bool(last) and last != b'\n') - 1
    if rows != summary['rows']:
        raise ValueError('Migration row count mismatch')
    if size != summary['bytes'] or digest.hexdigest() != summary['sha256']:
        raise ValueError('Migration canonical CSV digest or size mismatch')
    return {'rows': rows, 'canonical_bytes': size, 'canonical_sha256': digest.hexdigest(),
            'full_stream_byte_equality': True}


def _verify_bars(candidate_dir, summary, reference):
    """Exercise the actual training aggregation, not a substitute implementation."""
    import numpy as np
    import pandas as pd
    from .training_data import _tick_minutes

    identity = _identity(reference)
    reference_digest = _storage_digest(reference, tuple(identity))
    frame, provenance = _tick_minutes(candidate_dir, summary['file_id'],
                                     {'quote_convention': 'bid', 'expected_sha256': summary['sha256']})
    columns = ['open', 'high', 'low', 'close']
    expected = pd.read_parquet(reference, columns=['timestamps', *columns])
    if len(frame) != len(expected):
        raise ValueError('Migration training bar row count mismatch')
    actual_digest, expected_digest = hashlib.sha256(), hashlib.sha256()
    for offset in range(0, len(frame), 131072):
        actual = frame.iloc[offset:offset + 131072]
        original = expected.iloc[offset:offset + 131072]
        if not np.array_equal(actual.timestamps.array.asi8, original.timestamps.array.asi8):
            raise ValueError('Migration training bar timestamps differ')
        left = np.ascontiguousarray(actual[columns].to_numpy(dtype='<f8'))
        right = np.ascontiguousarray(original[columns].to_numpy(dtype='<f8'))
        if not np.array_equal(left, right):
            raise ValueError('Migration training bid OHLC differs')
        actual_digest.update(left.tobytes())
        expected_digest.update(right.tobytes())
    if _identity(reference) != identity:
        raise ValueError('Migration reference changed during verification')
    return {'rows': len(frame), 'timestamps_equal': True, 'bid_ohlc_equal': True,
            'bid_ohlc_sha256': actual_digest.hexdigest(),
            'reference_bid_ohlc_sha256': expected_digest.hexdigest(),
            'reference_sha256': reference_digest, 'reference': str(reference),
            'reference_identity': identity, 'raw_tick_rows': provenance['raw_tick_rows'],
            'hash_encoding': 'row-major open,high,low,close little-endian float64'}


def _cleanup_original(data_dir, receipt):
    original = receipt['original']
    path = data_dir / original['summary']['file_id']
    if path.exists():
        _validate(data_dir, original)
        path.unlink()
        _sync_directory(path.parent)


def migrate_qdm_ticks_gzip(data_dir, *, tick_runtime, reference_parquet=None, prepare_only=False):
    """Hold the native tick lock; prepare/verify before atomic selection and cleanup.

    An interrupted compression restarts its partial file. A completed candidate
    and successful training audit are reused only while their exact identities
    remain unchanged. A post-switch interruption resumes CSV cleanup. Preparation
    alone never switches the live manifest or deletes the source.
    """
    started = time.monotonic()
    data_dir = Path(data_dir).expanduser().resolve()
    tick_runtime = Path(tick_runtime).expanduser().resolve()
    reference = Path(reference_parquet).expanduser().resolve() if reference_parquet else None
    fd = _lock(tick_runtime)
    if fd is None:
        raise ValueError('QDM tick runtime is active; migration refused')
    try:
        if external_busy(tick_runtime):
            raise ValueError('External QDM tick runtime is active; migration refused')
        return _migrate_locked(data_dir, reference, prepare_only, started)
    finally:
        os.close(fd)


def _migrate_locked(data_dir, reference, prepare_only, started):
    current = _manifest(data_dir)
    if current is None:
        raise ValueError('No published ticks to migrate')
    _validate(data_dir, current)
    workspace = data_dir / WORKSPACE
    if workspace.is_symlink():
        raise ValueError('Migration workspace must not be a symlink')
    receipt_path = workspace / 'receipt.json'
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else None
    if _filename(current) == GZIP_FILENAME:
        if receipt and receipt.get('candidate') == current:
            if not prepare_only:
                _cleanup_original(data_dir, receipt)
            return dict(receipt['verification'], status='already_migrated',
                        seconds=time.monotonic() - started)
        return {'status': 'already_compressed', 'rows': current['summary']['rows'],
                'canonical_sha256': current['summary']['sha256']}
    if receipt and receipt['original'] != current:
        raise ValueError('Migration source generation changed; retained workspace needs operator review')
    source = data_dir / current['summary']['file_id']
    workspace.mkdir(mode=0o700, exist_ok=True)
    if receipt is None:
        require_qdm_space(data_dir, additional_bytes=current['summary']['bytes'] * 101 // 100 + CHUNK)
        receipt = {'original': current, 'generation': uuid.uuid4().hex}
        _atomic_json(receipt_path, receipt)
    generation = receipt['generation']
    if (len(generation) != 32 or any(c not in '0123456789abcdef' for c in generation)):
        raise ValueError('Invalid migration generation')
    candidate_root = workspace / 'qdm-ticks' / generation
    final = data_dir / 'qdm-ticks' / generation
    if candidate_root.is_symlink() or final.is_symlink():
        raise ValueError('Migration generation must not be a symlink')
    candidate_root.mkdir(parents=True, exist_ok=True)
    compressed = candidate_root / GZIP_FILENAME
    if not compressed.exists() and final.exists():
        # Recover an interruption after the directory move but before manifest commit.
        candidate_root.rmdir()
        os.replace(final, candidate_root)
        _sync_directory(final.parent)
    if not compressed.exists():
        partial = candidate_root / (GZIP_FILENAME + '.partial')
        require_qdm_space(data_dir, additional_bytes=current['summary']['bytes'] * 101 // 100 + CHUNK)
        with source.open('rb') as raw, partial.open('wb') as target:
            with gzip.GzipFile(filename='', fileobj=target, mode='wb', compresslevel=6, mtime=0) as output:
                while chunk := raw.read(CHUNK):
                    require_qdm_space(data_dir, additional_bytes=CHUNK * 2)
                    output.write(chunk)
            target.flush()
            os.fsync(target.fileno())
        _validate(data_dir, current)
        os.replace(partial, compressed)
        _sync_directory(candidate_root)
    verification = _verify_stream(source, compressed, current['summary'])
    identity = _identity(compressed)
    storage_sha = _storage_digest(compressed, tuple(identity))
    summary = dict(current['summary'], file_id=f'qdm-ticks/{generation}/{GZIP_FILENAME}',
                   storage_format='csv+gzip', storage_sha256=storage_sha,
                   canonical_bytes=current['summary']['bytes'], bytes=identity[2])
    candidate = {'version': 1, 'generation': generation, 'summary': summary,
                 'identities': {GZIP_FILENAME: identity}}
    _atomic_json(workspace / MANIFEST, candidate)
    old_verification = receipt.get('verification', {})
    bars = old_verification.get('training_bars')
    if reference is not None:
        if not (bars and receipt.get('candidate') == candidate
                and bars['reference'] == str(reference)
                and bars['reference_identity'] == _identity(reference)
                and bars['reference_sha256'] == _storage_digest(reference, tuple(_identity(reference)))):
            bars = _verify_bars(workspace, summary, reference)
    else:
        bars = None
    verification.update(storage_sha256=storage_sha, bytes_before=current['summary']['bytes'],
                        bytes_after=identity[2], training_bars=bars,
                        verification_seconds=time.monotonic() - started)
    receipt.update(candidate=candidate, verification=verification)
    _atomic_json(receipt_path, receipt)
    if _manifest(data_dir) != current:
        raise ValueError('Published tick generation changed during migration')
    _validate(data_dir, current)
    _validate(workspace, candidate)
    if prepare_only:
        return dict(verification, status='ready_for_cutover', seconds=time.monotonic() - started)
    require_qdm_space(data_dir)
    os.replace(candidate_root, final)
    _sync_directory(final.parent)
    _validate(data_dir, candidate)
    _atomic_json(data_dir / MANIFEST, candidate)
    _cleanup_original(data_dir, receipt)
    verification['seconds'] = time.monotonic() - started
    receipt['verification'] = verification
    _atomic_json(receipt_path, receipt)
    return dict(verification, status='migrated')


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--migrate-gzip', required=True, metavar='DATA_DIR')
    parser.add_argument('--tick-runtime', default=os.environ.get('KRONOS_QDM_TICK_RUNTIME'))
    parser.add_argument('--reference-parquet', help='Audit actual training bid M1 bars against this existing artifact')
    parser.add_argument('--prepare-only', action='store_true', help='Verify and retain candidate without switching or deleting CSV')
    args = parser.parse_args()
    if not args.tick_runtime:
        parser.error('--tick-runtime or KRONOS_QDM_TICK_RUNTIME is required to exclude active jobs')
    print(json.dumps(migrate_qdm_ticks_gzip(args.migrate_gzip, tick_runtime=args.tick_runtime,
                                         reference_parquet=args.reference_parquet,
                                         prepare_only=args.prepare_only), indent=2), flush=True)
