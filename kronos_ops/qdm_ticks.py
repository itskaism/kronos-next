"""Immutable real bid/ask ticks with byte-preserving, deterministic gzip storage."""
from __future__ import annotations

import csv
from functools import lru_cache
import gzip
import io
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import uuid

from .qdm_dataset import _check_cancelled, _identity, _sync_directory, require_qdm_space

MANIFEST = '.qdm-ticks-current.json'
FILENAME = 'XAUUSD-tick.csv'
GZIP_FILENAME = FILENAME + '.gz'
COLUMNS = ['timestamps', 'bid', 'ask']


def _filename(manifest):
    storage = manifest['summary'].get('storage_format', 'csv')
    if storage not in ('csv', 'csv+gzip'):
        raise ValueError('Invalid tick storage format')
    return GZIP_FILENAME if storage == 'csv+gzip' else FILENAME


@lru_cache(maxsize=8)
def _storage_digest(path, identity):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if tuple(_identity(path)) != identity:
        raise ValueError('Managed ticks changed while checking storage digest')
    return digest


def _manifest(data_dir):
    path = data_dir / MANIFEST
    if not path.exists():
        return None
    try:
        if path.stat().st_size > 32768:
            raise ValueError('Invalid tick manifest')
        value = json.loads(path.read_text(encoding='utf-8'))
        generation = value['generation']
        if (not isinstance(generation, str) or len(generation) != 32
                or any(c not in '0123456789abcdef' for c in generation)
                or value['version'] != 1
                or value['summary']['file_id'] != f'qdm-ticks/{generation}/{_filename(value)}'):
            raise ValueError('Invalid tick manifest')
        return value
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError('Managed tick manifest is unavailable or invalid') from exc


def _validate(data_dir, manifest):
    root = data_dir / 'qdm-ticks' / manifest['generation']
    try:
        name = _filename(manifest)
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(data_dir):
            raise ValueError('Managed tick artifact escaped its data directory')
        identity = _identity(path)
        if identity != manifest['identities'][name]:
            raise ValueError('Managed ticks changed; republish before using them')
        if name == GZIP_FILENAME and _storage_digest(path, tuple(identity)) != manifest['summary']['storage_sha256']:
            raise ValueError('Managed tick storage digest changed')
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError('Managed tick artifacts are unavailable or invalid') from exc
    return root


def get_qdm_tick_dataset(data_dir):
    data_dir = Path(data_dir).expanduser().resolve()
    manifest = _manifest(data_dir)
    if manifest is None:
        return None
    _validate(data_dir, manifest)
    if _manifest(data_dir) != manifest:
        raise ValueError('Managed tick generation changed during read')
    return manifest['summary']


def iter_qdm_ticks(data_dir, file_id):
    """Stream frozen ticks, retaining equal timestamps and checking early close."""
    data_dir = Path(data_dir).expanduser().resolve()
    manifest = _manifest(data_dir)
    if manifest is None or manifest['summary']['file_id'] != file_id:
        raise ValueError('Managed ticks are unpublished or stale')
    root = _validate(data_dir, manifest)
    count = 0
    previous = None
    path = root / _filename(manifest)
    opener = gzip.open if _filename(manifest) == GZIP_FILENAME else open
    try:
        with opener(path, 'rt', newline='', encoding='ascii') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != COLUMNS:
                raise ValueError('Invalid managed tick columns')
            for row in reader:
                if count % 1024 == 0:
                    _validate(data_dir, manifest)
                    if _manifest(data_dir) != manifest:
                        raise ValueError('Managed tick generation changed during read')
                count += 1
                if previous is not None and row['timestamps'] < previous:
                    raise ValueError('Managed tick timestamps must be nondecreasing')
                previous = row['timestamps']
                yield {'timestamps': row['timestamps'], 'bid': float(row['bid']),
                       'ask': float(row['ask']), 'bid_volume': None, 'ask_volume': None}
            if count != manifest['summary']['rows']:
                raise ValueError('Managed tick row count changed')
    finally:
        _validate(data_dir, manifest)
        if _manifest(data_dir) != manifest:
            raise ValueError('Managed tick generation changed during read')


def publish_qdm_ticks(source_csv, data_dir, *, progress=None, cancelled=None, owned_export=False):
    """Validate and gzip native bytes without changing their canonical SHA-256.

    Owned exports are removed only after publication commits. External sources
    are never removed. Compression is streamed with a protected space reserve.
    """
    source_csv = Path(source_csv)
    data_dir = Path(data_dir).expanduser().resolve()
    _check_cancelled(cancelled)
    if source_csv.is_symlink() or not source_csv.is_file():
        raise ValueError('QDM tick source must be a regular file')
    source_identity = _identity(source_csv)
    data_dir.mkdir(parents=True, exist_ok=True)
    require_qdm_space(data_dir, additional_bytes=1024 * 1024)
    generation = uuid.uuid4().hex
    stage = data_dir / f'.qdm-ticks-stage-{generation}'
    final = data_dir / 'qdm-ticks' / generation
    temporary = data_dir / f'.qdm-ticks-manifest-{generation}'
    stage.mkdir(mode=0o700)
    committed = False
    try:
        output_path = stage / GZIP_FILENAME
        count, size = 0, 0
        first = previous = None
        low, high = math.inf, -math.inf
        digest = hashlib.sha256()
        with source_csv.open('rb') as raw, output_path.open('xb') as output, \
                gzip.GzipFile(filename='', mode='wb', compresslevel=6, mtime=0, fileobj=output) as compressed, \
                io.BufferedWriter(compressed, buffer_size=1024 * 1024) as destination:
            header = raw.readline(4096)
            if header.rstrip(b'\r\n') != ','.join(COLUMNS).encode('ascii'):
                raise ValueError('Expected native timestamps,bid,ask header')
            digest.update(header)
            destination.write(header)
            size += len(header)
            while True:
                # Bound malformed lines too, not just normal native records.
                line = raw.readline(4096)
                if not line:
                    break
                if len(line) >= 4096:
                    raise ValueError('Oversized native tick row')
                if count % 1024 == 0:
                    _check_cancelled(cancelled)
                    require_qdm_space(data_dir)
                try:
                    row = line.decode('ascii').rstrip('\r\n').split(',')
                    if len(row) != 3:
                        raise ValueError('expected timestamp, bid and ask')
                    dt = datetime.fromisoformat(row[0])
                    if dt.tzinfo is None or dt.utcoffset().total_seconds() != 0 or dt.microsecond % 1000:
                        raise ValueError('expected UTC millisecond tick time')
                    timestamp = dt.astimezone(timezone.utc).isoformat(timespec='milliseconds')
                    if timestamp != row[0]:
                        raise ValueError('expected canonical UTC timestamp')
                    bid, ask = float(row[1]), float(row[2])
                    if previous is not None and timestamp < previous:
                        raise ValueError('out-of-order tick')
                    if not all(math.isfinite(value) and value > 0 for value in (bid, ask)) or bid > ask:
                        raise ValueError('invalid bid/ask quote')
                except (ValueError, OverflowError, UnicodeError) as exc:
                    raise ValueError(f'Invalid QDM tick row {count + 2}: {exc}') from exc
                digest.update(line)
                destination.write(line)
                size += len(line)
                count += 1
                first = first or timestamp
                previous = timestamp
                low, high = min(low, bid), max(high, ask)
                if progress and count % 65536 == 0:
                    progress({'phase': 'validating', 'rows': count, 'materialized_bytes': size})
            if not count:
                raise ValueError('QDM tick export contains no rows')
        if _identity(source_csv) != source_identity:
            raise ValueError('QDM source changed during publication')
        summary = {
            'file_id': f'qdm-ticks/{generation}/{GZIP_FILENAME}', 'symbol': 'XAUUSD', 'timeframe': 'tick',
            'rows': count, 'start_date': first, 'end_date': previous, 'bytes': output_path.stat().st_size,
            'sha256': digest.hexdigest(), 'source_sha256': digest.hexdigest(),
            'canonical_bytes': size, 'storage_format': 'csv+gzip',
            'storage_sha256': _storage_digest(output_path, tuple(_identity(output_path))),
            'timezone': 'UTC', 'timestamp_semantics': 'quote_time', 'price_basis': 'bid_ask',
            'volume_policy': 'unavailable_omitted', 'indexed': False, 'forecast_ready': False,
            'provider': 'Dukascopy', 'acquisition': 'QDM native tick',
            'raw_bytes_preserved': True, 'storage_copies': 1,
            'price_range': {'min': low, 'max': high},
            'quality_issues': ['Side volumes are unavailable in this export; no liquidity is inferred.',
                               'Observed gaps and equal-timestamp ticks are preserved without filling or deduplication.',
                               'Coverage describes exported observations, not proven complete market history.'],
        }
        if progress:
            progress({'phase': 'publishing', 'rows': count, 'materialized_bytes': size})
        require_qdm_space(data_dir)
        _check_cancelled(cancelled)
        with output_path.open('rb') as stream:
            os.fsync(stream.fileno())
        _sync_directory(stage)
        identities = {GZIP_FILENAME: _identity(output_path)}
        final.parent.mkdir(exist_ok=True)
        if final.parent.is_symlink() or not final.parent.resolve().is_relative_to(data_dir):
            raise ValueError('Managed tick directory must remain inside its data directory')
        os.replace(stage, final)
        _sync_directory(final.parent)
        manifest = {'version': 1, 'generation': generation, 'summary': summary, 'identities': identities}
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(manifest, stream)
            stream.flush()
            os.fsync(stream.fileno())
        _check_cancelled(cancelled)
        _validate(data_dir, manifest)
        os.replace(temporary, data_dir / MANIFEST)
        committed = True
        _sync_directory(data_dir)
        if owned_export and _identity(source_csv) == source_identity:
            source_csv.unlink()
        return summary
    finally:
        if not committed:
            shutil.rmtree(stage, ignore_errors=True)
            shutil.rmtree(final, ignore_errors=True)
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    from .qdm_tick_migration import main
    main()
