"""Streaming QDM publication with immutable generations and a sparse byte index.

Only the atomically replaced manifest admits a generation. Stat identities bind
both artifacts on every read; changed or stale generations fail closed rather
than falling back to an unindexed CSV. Raw source bytes are retained privately.
"""
from __future__ import annotations

import csv
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
from typing import TypedDict
import uuid


class DatasetSummary(TypedDict):
    file_id: str
    symbol: str
    timeframe: str
    rows: int
    start_date: str
    end_date: str
    bytes: int
    sha256: str
    volume_policy: str
    quality_issues: list[str]
    indexed: bool
    price_range: dict[str, float]
    source_sha256: str
    timezone: str
    timestamp_semantics: str


class QdmPublicationCancelled(ValueError):
    """Publication stopped before its commit point."""


class QdmInsufficientSpace(ValueError):
    """Available storage reached the protected reserve before publication."""


DISK_RESERVE_BYTES = 512 * 1024 * 1024


def require_qdm_space(path, *, additional_bytes=0):
    """Check actual filesystem free bytes, never estimate historical tick size."""
    path = Path(path)
    while not path.exists():
        parent = path.parent
        if parent == path:
            raise QdmInsufficientSpace('QDM storage is unavailable')
        path = parent
    free = shutil.disk_usage(path).free
    if free < DISK_RESERVE_BYTES + additional_bytes:
        raise QdmInsufficientSpace('QDM storage reached its protected free-space reserve')
    return free


MANIFEST = '.qdm-current.json'
BLOCK_ROWS = 1024
COPY_CHUNK_BYTES = 1024 * 1024
COLUMNS = ['timestamps', 'open', 'high', 'low', 'close']
QUALITY_ISSUES = [
    'Source volume unit is unknown; volume is omitted from model input and retained in the raw export.',
    'Full-calendar completeness is not proven; observed gaps are preserved without filling.',
    'Price-side identity is not verified for the entire historical series.',
]


def is_qdm_file_id(file_id: str) -> bool:
    parts = Path(file_id).parts
    return (len(parts) >= 2 and parts[0] == 'qdm' and len(parts[1]) == 32
            and all(c in '0123456789abcdef' for c in parts[1]))


def _identity(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _check_cancelled(cancelled) -> None:
    if cancelled and cancelled():
        raise QdmPublicationCancelled('Dataset publication cancelled')


def _read_manifest(data_dir: Path) -> dict | None:
    path = data_dir / MANIFEST
    if not path.exists():
        return None
    try:
        if path.stat().st_size > 32768:
            raise ValueError('Invalid managed dataset manifest')
        value = json.loads(path.read_text(encoding='utf-8'))
        generation = value['generation']
        if not isinstance(generation, str) or len(generation) != 32 or any(c not in '0123456789abcdef' for c in generation):
            raise ValueError('Invalid managed dataset generation')
        if value['version'] != 1 or value['summary']['file_id'] != f'qdm/{generation}/XAUUSD-M1.csv':
            raise ValueError('Invalid managed dataset manifest')
        return value
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError('Managed dataset manifest is unavailable or invalid') from exc


def _validate_generation(data_dir: Path, manifest: dict) -> Path:
    root = data_dir / 'qdm' / manifest['generation']
    try:
        for name in ('XAUUSD-M1.csv', 'index.sqlite3', 'source.csv'):
            path = root / name
            if path.is_symlink() or not path.resolve().is_relative_to(data_dir.resolve()):
                raise ValueError('Managed dataset artifact escaped its data directory')
            if _identity(path) != manifest['identities'][name]:
                raise ValueError('Managed dataset changed; republish before using it')
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError('Managed dataset artifacts are unavailable or invalid') from exc
    return root


def get_qdm_dataset(data_dir: Path) -> DatasetSummary | None:
    """Return bounded metadata, refusing externally modified artifacts."""
    data_dir = Path(data_dir).expanduser().resolve()
    manifest = _read_manifest(data_dir)
    if manifest is None:
        return None
    _validate_generation(data_dir, manifest)
    if _read_manifest(data_dir) != manifest:
        raise ValueError('Managed dataset generation changed during read; reload the dataset')
    return manifest['summary']


def resolve_qdm_file(file_id: str, data_dir: Path) -> Path:
    data_dir = Path(data_dir).expanduser().resolve()
    manifest = _read_manifest(data_dir)
    if manifest is None or manifest['summary']['file_id'] != file_id:
        raise ValueError('Managed dataset is unpublished or stale; select the current dataset')
    return _validate_generation(data_dir, manifest) / 'XAUUSD-M1.csv'


def _stream_source(source_csv: Path, source_identity: list[int], *, destination=None, cancelled=None) -> str:
    """Hash bounded chunks, optionally preserving the exact source bytes."""
    digest = hashlib.sha256()
    with source_csv.open('rb') as source:
        stat = os.fstat(source.fileno())
        if [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns] != source_identity:
            raise ValueError('QDM source changed during publication')
        while True:
            _check_cancelled(cancelled)
            chunk = source.read(COPY_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            if destination is not None:
                destination.write(chunk)
    if _identity(source_csv) != source_identity:
        raise ValueError('QDM source changed during publication')
    return digest.hexdigest()


def _reuse_generation(source_csv: Path, source_identity: list[int], data_dir: Path, *, progress, cancelled) -> DatasetSummary | None:
    """Reuse only a stable, validated active generation after the publishing gate."""
    try:
        manifest_identity = _identity(data_dir / MANIFEST)
        manifest = _read_manifest(data_dir)
        if manifest is None:
            return None
        root = _validate_generation(data_dir, manifest)
        summary = manifest['summary']
        with closing(sqlite3.connect((root / 'index.sqlite3').as_uri() + '?mode=ro&immutable=1', uri=True)) as connection:
            if json.loads(connection.execute('SELECT value FROM metadata').fetchone()[0]) != summary:
                return None
        if _identity(data_dir / MANIFEST) != manifest_identity or _read_manifest(data_dir) != manifest:
            return None
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        # A damaged active artifact is not eligible for reuse; rebuild it.
        return None
    source_sha256 = _stream_source(source_csv, source_identity, cancelled=cancelled)
    if source_sha256 != summary.get('source_sha256'):
        return None
    _check_cancelled(cancelled)
    if progress:
        # The native ROWS completeness gate must also run when no bytes are written.
        progress({'phase': 'publishing', 'rows': summary['rows'], 'materialized_bytes': 0})
    _check_cancelled(cancelled)
    if _identity(source_csv) != source_identity:
        raise ValueError('QDM source changed during publication')
    _validate_generation(data_dir, manifest)
    if _identity(data_dir / MANIFEST) != manifest_identity or _read_manifest(data_dir) != manifest:
        raise ValueError('Managed dataset generation changed during publication')
    return summary


def publish_qdm_csv(source_csv: Path, data_dir: Path, *, progress=None, cancelled=None) -> DatasetSummary:
    """Validate once, preserve exact raw bytes, and atomically publish OHLC UTC.

    No source rows are repaired, deduplicated, reordered, merged, or filled.
    A failed/cancelled publication leaves the previous manifest unchanged.
    """
    source_csv = Path(source_csv)
    data_dir = Path(data_dir).expanduser().resolve()
    _check_cancelled(cancelled)
    if not source_csv.is_file():
        raise ValueError('QDM source CSV is missing')
    source_identity = _identity(source_csv)
    data_dir.mkdir(parents=True, exist_ok=True)
    reused = _reuse_generation(source_csv, source_identity, data_dir, progress=progress, cancelled=cancelled)
    if reused is not None:
        return reused
    generation = uuid.uuid4().hex
    stage = data_dir / f'.qdm-stage-{generation}'
    final = data_dir / 'qdm' / generation
    manifest_tmp = data_dir / f'.qdm-manifest-{generation}'
    stage.mkdir(mode=0o700)
    committed = False
    connection = None
    try:
        connection = sqlite3.connect(stage / 'index.sqlite3')
        connection.execute('PRAGMA journal_mode=OFF')
        connection.execute('CREATE TABLE blocks (row_idx INTEGER PRIMARY KEY, timestamp TEXT UNIQUE NOT NULL, offset INTEGER NOT NULL)')
        connection.execute('CREATE TABLE metadata (value TEXT NOT NULL)')
        with (stage / 'source.csv').open('wb') as raw:
            source_sha256 = _stream_source(source_csv, source_identity, destination=raw, cancelled=cancelled)
            raw.flush()
            os.fsync(raw.fileno())
        digest = hashlib.sha256()
        count, canonical_bytes = 0, 0
        first, previous = None, None
        low_price, high_price = math.inf, -math.inf
        with (stage / 'source.csv').open('r', encoding='utf-8-sig', newline='') as source, (stage / 'XAUUSD-M1.csv').open('wb') as canonical:
            reader = csv.reader(source)
            if next(reader, None) != ['Date', 'Time', 'Open', 'High', 'Low', 'Close', 'Volume']:
                raise ValueError('Expected QDM Date,Time,Open,High,Low,Close,Volume header')
            header = (','.join(COLUMNS) + '\n').encode('ascii')
            output = bytearray(header)
            canonical_bytes += len(header)
            for row in reader:
                if count % BLOCK_ROWS == 0:
                    _check_cancelled(cancelled)
                try:
                    if len(row) != 7:
                        raise ValueError('expected seven fields')
                    dt = datetime.fromisoformat(row[0].replace('.', '-') + 'T' + row[1])
                    if dt.tzinfo is not None or dt.second or dt.microsecond:
                        raise ValueError('expected naive UTC minute bar-open time')
                    timestamp = dt.replace(tzinfo=timezone.utc).isoformat()
                    if previous is not None and timestamp <= previous:
                        raise ValueError('duplicate or out-of-order timestamp')
                    prices = [float(value) for value in row[2:6]]
                    volume = float(row[6])
                    if not all(math.isfinite(value) for value in (*prices, volume)):
                        raise ValueError('nonfinite numeric value')
                    o, h, l, c = prices
                    if min(prices) <= 0 or l > min(o, c) or h < max(o, c) or l > h or volume < 0:
                        raise ValueError('inconsistent OHLC or negative volume')
                except (ValueError, OverflowError) as exc:
                    raise ValueError(f'Invalid QDM row {count + 2}: {exc}') from exc
                if count % BLOCK_ROWS == 0:
                    connection.execute('INSERT INTO blocks VALUES (?, ?, ?)', (count, timestamp, canonical_bytes))
                encoded = (timestamp + ',' + ','.join(value.strip() for value in row[2:6]) + '\n').encode('ascii')
                output.extend(encoded)
                if len(output) >= COPY_CHUNK_BYTES:
                    canonical.write(output)
                    digest.update(output)
                    output.clear()
                canonical_bytes += len(encoded)
                count += 1
                first = first or timestamp
                previous = timestamp
                low_price, high_price = min(low_price, l), max(high_price, h)
                if progress and count % 65536 == 0:
                    progress({'phase': 'validating', 'rows': count, 'materialized_bytes': canonical_bytes - len(output)})
            if not count:
                raise ValueError('QDM source CSV contains no rows')
            if output:
                canonical.write(output)
                digest.update(output)
            canonical.flush()
            os.fsync(canonical.fileno())
        if _identity(source_csv) != source_identity:
            raise ValueError('QDM source changed during publication')
        summary: DatasetSummary = {
            'file_id': f'qdm/{generation}/XAUUSD-M1.csv', 'symbol': 'XAUUSD', 'timeframe': 'M1',
            'rows': count, 'start_date': first, 'end_date': previous, 'bytes': canonical_bytes,
            'sha256': digest.hexdigest(), 'volume_policy': 'unknown_unit_omitted_raw_preserved',
            'quality_issues': list(QUALITY_ISSUES), 'indexed': True,
            'price_range': {'min': low_price, 'max': high_price}, 'source_sha256': source_sha256,
            'timezone': 'UTC', 'timestamp_semantics': 'bar_open',
        }
        connection.execute('INSERT INTO metadata VALUES (?)', (json.dumps(summary),))
        connection.commit()
        connection.close()
        connection = None
        with (stage / 'index.sqlite3').open('rb') as index:
            os.fsync(index.fileno())
        _sync_directory(stage)
        identities = {name: _identity(stage / name) for name in ('XAUUSD-M1.csv', 'index.sqlite3', 'source.csv')}
        if progress:
            progress({'phase': 'publishing', 'rows': count, 'materialized_bytes': canonical_bytes})
        _check_cancelled(cancelled)
        final.parent.mkdir(exist_ok=True)
        if final.parent.is_symlink() or not final.parent.resolve().is_relative_to(data_dir):
            raise ValueError('Managed dataset directory must remain inside its data directory')
        os.replace(stage, final)
        _sync_directory(final.parent)
        manifest = {'version': 1, 'generation': generation, 'summary': summary,
                    'identities': identities}
        with manifest_tmp.open('x', encoding='utf-8') as stream:
            json.dump(manifest, stream)
            stream.flush()
            os.fsync(stream.fileno())
        _check_cancelled(cancelled)
        _validate_generation(data_dir, manifest)
        os.replace(manifest_tmp, data_dir / MANIFEST)
        committed = True
        _sync_directory(data_dir)
        return summary
    finally:
        if connection is not None:
            connection.close()
        if not committed:
            shutil.rmtree(stage, ignore_errors=True)
            shutil.rmtree(final, ignore_errors=True)
        manifest_tmp.unlink(missing_ok=True)


def read_qdm_rows(file_id: str, data_dir: Path, *, lookback: int, pred_len: int, start_date: str | None = None) -> tuple[list[list], int, DatasetSummary]:
    """Read at most one sparse block plus the bounded forecast window."""
    if type(lookback) is not int or type(pred_len) is not int or not 1 <= lookback <= 2048 or not 1 <= pred_len <= 4096:
        raise ValueError('Invalid managed prediction window size')
    data_dir = Path(data_dir).expanduser().resolve()
    manifest = _read_manifest(data_dir)
    if manifest is None or manifest['summary']['file_id'] != file_id:
        raise ValueError('Managed dataset is unpublished or stale; select the current dataset')
    root = _validate_generation(data_dir, manifest)
    summary = manifest['summary']
    target = None
    if start_date:
        try:
            import pandas as pd
            dt = pd.Timestamp(start_date)
            if pd.isna(dt):
                raise ValueError('Invalid prediction start date')
            dt = dt.tz_localize('UTC') if dt.tzinfo is None else dt.tz_convert('UTC')
            # Validated bars are minute-aligned. Ceil without discarding ns so the
            # sparse seek and pandas' later >= filter select exactly the same row.
            target = dt.ceil('min').isoformat()
        except (ValueError, TypeError, AttributeError, OverflowError) as exc:
            raise ValueError('Invalid prediction start date') from exc
    start_idx = max(0, summary['rows'] - max(lookback, 2))
    connection = sqlite3.connect((root / 'index.sqlite3').as_uri() + '?mode=ro&immutable=1', uri=True)
    try:
        if json.loads(connection.execute('SELECT value FROM metadata').fetchone()[0]) != summary:
            raise ValueError('Managed dataset index generation does not match')
        if target:
            block = connection.execute('SELECT row_idx, offset FROM blocks WHERE timestamp <= ? ORDER BY timestamp DESC LIMIT 1', (target,)).fetchone()
            block = block or connection.execute('SELECT row_idx, offset FROM blocks ORDER BY row_idx LIMIT 1').fetchone()
        else:
            block = connection.execute('SELECT row_idx, offset FROM blocks WHERE row_idx <= ? ORDER BY row_idx DESC LIMIT 1', (start_idx,)).fetchone()
    finally:
        connection.close()
    rows = []
    first_idx = None
    wanted = lookback + pred_len if target else max(lookback, 2)
    with (root / 'XAUUSD-M1.csv').open('rb') as stream:
        stream.seek(block[1])
        row_idx = block[0]
        for line in stream:
            fields = line.decode('ascii').rstrip('\n').split(',')
            if (target and fields[0] >= target) or (not target and row_idx >= start_idx):
                if first_idx is None:
                    first_idx = row_idx
                rows.append([fields[0], *(float(value) for value in fields[1:])])
                if len(rows) == wanted:
                    break
            row_idx += 1
    _validate_generation(data_dir, manifest)
    if _read_manifest(data_dir) != manifest:
        raise ValueError('Managed dataset generation changed during read; reload the dataset')
    if len(rows) < (lookback + pred_len if target else lookback):
        raise ValueError('Insufficient data for the requested prediction window')
    return rows, first_idx, summary


def get_qdm_tick_dataset(data_dir):
    """Return real-tick metadata, independently of the M1 publication."""
    from .qdm_ticks import get_qdm_tick_dataset as get_ticks
    return get_ticks(data_dir)


def iter_qdm_ticks(data_dir, file_id):
    """Yield frozen, ordered bid/ask tick dictionaries in bounded memory."""
    from .qdm_ticks import iter_qdm_ticks as ticks
    return ticks(data_dir, file_id)
