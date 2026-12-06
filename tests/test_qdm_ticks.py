"""Offline real-format tick storage contracts; fixtures are not provider evidence."""
import hashlib
import gzip
from itertools import islice
import json

import pytest

from kronos_ops.qdm_dataset import (QdmPublicationCancelled, get_qdm_dataset,
                                    get_qdm_tick_dataset, iter_qdm_ticks, publish_qdm_csv)
from kronos_ops.qdm_ticks import publish_qdm_ticks


@pytest.fixture
def ticks(tmp_path):
    path = tmp_path / 'ticks.csv'
    path.write_text('timestamps,bid,ask\n'
                    '2025-01-02T12:00:00.123+00:00,2640.123,2640.223\n'
                    '2025-01-02T12:00:00.123+00:00,2640.124,2640.224\n'
                    '2025-01-02T12:00:01.001+00:00,2640.120,2640.220\n')
    return path


def test_ticks_preserve_quotes_milliseconds_order_and_raw_bytes(ticks, tmp_path):
    root = tmp_path / 'data'
    summary = publish_qdm_ticks(ticks, root)
    assert get_qdm_tick_dataset(root) == summary
    assert summary['rows'] == 3
    assert summary['timeframe'] == 'tick'
    assert summary['forecast_ready'] is False
    assert summary['price_basis'] == 'bid_ask'
    assert summary['start_date'] == '2025-01-02T12:00:00.123+00:00'
    assert summary['end_date'] == '2025-01-02T12:00:01.001+00:00'
    assert summary['sha256'] == hashlib.sha256(ticks.read_bytes()).hexdigest()
    assert summary['source_sha256'] == summary['sha256']
    assert gzip.decompress((root / summary['file_id']).read_bytes()) == ticks.read_bytes()
    assert summary['storage_sha256'] == hashlib.sha256((root / summary['file_id']).read_bytes()).hexdigest()
    assert summary['storage_format'] == 'csv+gzip'
    assert summary['canonical_bytes'] == ticks.stat().st_size
    assert summary['bytes'] == (root / summary['file_id']).stat().st_size
    assert not (root / summary['file_id']).with_name('source.csv').exists()
    assert summary['storage_copies'] == 1
    rows = list(iter_qdm_ticks(root, summary['file_id']))
    assert rows[0]['timestamps'] == rows[1]['timestamps']
    assert [row['bid'] for row in rows] == [2640.123, 2640.124, 2640.120]
    assert all(row['bid_volume'] is None and row['ask_volume'] is None for row in rows)
    assert get_qdm_dataset(root) is None


def test_tick_publication_never_replaces_m1_manifest(ticks, tmp_path):
    root = tmp_path / 'data'
    bars = tmp_path / 'bars.csv'
    bars.write_text('Date,Time,Open,High,Low,Close,Volume\n2025.01.02,12:00,2640,2642,2639,2641,10\n')
    m1 = publish_qdm_csv(bars, root)
    before = (root / '.qdm-current.json').read_bytes()
    publish_qdm_ticks(ticks, root)
    assert (root / '.qdm-current.json').read_bytes() == before
    assert get_qdm_dataset(root) == m1


@pytest.mark.parametrize('row', [
    '2025-01-02T12:00:00.001+00:00,2641,2640',
    '2025-01-02T12:00:00.001+00:00,nan,2640',
    '2025-01-02T12:00:00.001+00:00,0,2640',
    '2025-01-02T12:00:00.000001+00:00,2640,2641',
    '2025-01-02T12:00:00.001+01:00,2640,2641',
    '2025-01-02T12:00:00.123+00:00,2640,2641\n2025-01-02T11:59:59.123+00:00,2640,2641',
    '2025-01-02T12:00:00.001+00:00,2640,2641,0,0',
])
def test_invalid_ticks_preserve_prior_generation(ticks, tmp_path, row):
    root = tmp_path / 'data'
    prior = publish_qdm_ticks(ticks, root)
    ticks.write_text('timestamps,bid,ask\n' + row + '\n')
    with pytest.raises(ValueError):
        publish_qdm_ticks(ticks, root)
    assert get_qdm_tick_dataset(root) == prior
    assert not list(root.glob('.qdm-ticks-stage-*'))
    assert len(list((root / 'qdm-ticks').iterdir())) == 1


def test_cancel_at_publication_gate_leaves_prior_manifest(ticks, tmp_path):
    root = tmp_path / 'data'
    prior = publish_qdm_ticks(ticks, root)
    cancelled = False
    def progress(event):
        nonlocal cancelled
        if event['phase'] == 'publishing':
            cancelled = True
    with pytest.raises(QdmPublicationCancelled):
        publish_qdm_ticks(ticks, root, progress=progress, cancelled=lambda: cancelled)
    assert get_qdm_tick_dataset(root) == prior
    assert len(list((root / 'qdm-ticks').iterdir())) == 1


def test_changed_artifacts_and_stale_ids_fail_closed(ticks, tmp_path):
    root = tmp_path / 'data'
    prior = publish_qdm_ticks(ticks, root)
    current = publish_qdm_ticks(ticks, root)
    with pytest.raises(ValueError, match='stale'):
        list(iter_qdm_ticks(root, prior['file_id']))
    with (root / current['file_id']).open('ab') as stream:
        stream.write(b'\n')
    with pytest.raises(ValueError, match='changed'):
        get_qdm_tick_dataset(root)
    with pytest.raises(ValueError, match='changed'):
        list(iter_qdm_ticks(root, current['file_id']))


def test_preview_close_checks_frozen_identity(ticks, tmp_path):
    root = tmp_path / 'data'
    summary = publish_qdm_ticks(ticks, root)
    stream = iter_qdm_ticks(root, summary['file_id'])
    assert len(list(islice(stream, 1))) == 1
    with (root / summary['file_id']).open('ab') as target:
        target.write(b'\n')
    with pytest.raises(ValueError, match='changed'):
        stream.close()


def test_native_count_gate_preserves_prior_publication(ticks, tmp_path):
    root = tmp_path / 'data'
    prior = publish_qdm_ticks(ticks, root)
    def progress(event):
        if event['phase'] == 'publishing':
            raise ValueError('native row count mismatch')
    with pytest.raises(ValueError, match='row count'):
        publish_qdm_ticks(ticks, root, progress=progress)
    assert get_qdm_tick_dataset(root) == prior


def test_tick_manifest_cannot_escape_storage(ticks, tmp_path):
    root = tmp_path / 'data'
    publish_qdm_ticks(ticks, root)
    manifest = root / '.qdm-ticks-current.json'
    value = json.loads(manifest.read_text())
    value['generation'] = '../' + 'a' * 29
    manifest.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        get_qdm_tick_dataset(root)


def test_insufficient_space_preserves_native_source_and_publication(ticks, tmp_path, monkeypatch):
    from collections import namedtuple
    from kronos_ops import qdm_dataset
    root = tmp_path / 'data'
    prior = publish_qdm_ticks(ticks, root)
    original = ticks.read_bytes()
    usage = namedtuple('usage', 'total used free')
    monkeypatch.setattr(qdm_dataset.shutil, 'disk_usage', lambda _path: usage(1000, 999, 1))
    with pytest.raises(qdm_dataset.QdmInsufficientSpace):
        publish_qdm_ticks(ticks, root)
    assert get_qdm_tick_dataset(root) == prior
    assert ticks.read_bytes() == original
    assert len(list((root / 'qdm-ticks').iterdir())) == 1


def test_owned_export_compresses_then_removes_source_after_commit(ticks, tmp_path):
    raw = ticks.read_bytes()
    root = tmp_path / 'data'
    summary = publish_qdm_ticks(ticks, root, owned_export=True)
    target = root / summary['file_id']
    assert not ticks.exists()
    assert gzip.decompress(target.read_bytes()) == raw
    assert summary['sha256'] == summary['source_sha256']
    assert [p.name for p in target.parent.iterdir()] == ['XAUUSD-tick.csv.gz']


def test_cancel_before_owned_commit_preserves_export(ticks, tmp_path):
    raw = ticks.read_bytes()
    cancelled = False
    def progress(event):
        nonlocal cancelled
        cancelled = event['phase'] == 'publishing'
    with pytest.raises(QdmPublicationCancelled):
        publish_qdm_ticks(ticks, tmp_path / 'data', owned_export=True,
                          progress=progress, cancelled=lambda: cancelled)
    assert ticks.read_bytes() == raw


@pytest.fixture
def legacy(ticks, tmp_path, monkeypatch):
    """A real version-1 uncompressed generation, as published before gzip."""
    from kronos_ops.qdm_dataset import _identity
    from kronos_ops.qdm_ticks import MANIFEST, FILENAME
    from kronos_ops import qdm_tick_migration
    # No native QDM server is part of these offline storage fixtures.
    monkeypatch.setattr(qdm_tick_migration, 'external_busy', lambda _: False)
    root = tmp_path / 'data'
    summary = publish_qdm_ticks(ticks, root)
    compressed = root / summary['file_id']
    source = compressed.with_name(FILENAME)
    source.write_bytes(gzip.decompress(compressed.read_bytes()))
    compressed.unlink()
    summary = dict(summary, file_id=source.relative_to(root).as_posix(), bytes=source.stat().st_size)
    for key in ('storage_format', 'storage_sha256', 'canonical_bytes'):
        summary.pop(key)
    manifest = json.loads((root / MANIFEST).read_text())
    manifest.update(summary=summary, identities={FILENAME: _identity(source)})
    (root / MANIFEST).write_text(json.dumps(manifest))
    runtime = tmp_path / 'tick-runtime'
    runtime.mkdir()
    return root, runtime, summary


def test_gzip_publication_is_deterministic(ticks, tmp_path):
    first = publish_qdm_ticks(ticks, tmp_path / 'one')
    second = publish_qdm_ticks(ticks, tmp_path / 'two')
    raw = (tmp_path / 'one' / first['file_id']).read_bytes()
    assert raw == (tmp_path / 'two' / second['file_id']).read_bytes()
    assert raw[3] == 0  # no filename or other optional header fields
    assert raw[4:8] == b'\0' * 4


def test_migration_preserves_identity_every_row_and_is_idempotent(legacy):
    from kronos_ops.qdm_tick_migration import migrate_qdm_ticks_gzip
    root, runtime, old = legacy
    rows = list(iter_qdm_ticks(root, old['file_id']))
    before = (root / old['file_id']).read_bytes()
    result = migrate_qdm_ticks_gzip(root, tick_runtime=runtime)
    new = get_qdm_tick_dataset(root)
    assert result['rows'] == old['rows'] == 3
    assert result['full_stream_byte_equality'] is True
    assert new['sha256'] == new['source_sha256'] == old['sha256']
    assert list(iter_qdm_ticks(root, new['file_id'])) == rows
    assert gzip.decompress((root / new['file_id']).read_bytes()) == before
    assert not (root / old['file_id']).exists()
    assert migrate_qdm_ticks_gzip(root, tick_runtime=runtime)['status'] == 'already_migrated'


def test_prepare_only_preserves_live_manifest_and_csv_then_resumes(legacy):
    from kronos_ops.qdm_tick_migration import migrate_qdm_ticks_gzip, WORKSPACE
    root, runtime, old = legacy
    result = migrate_qdm_ticks_gzip(root, tick_runtime=runtime, prepare_only=True)
    assert result['status'] == 'ready_for_cutover'
    assert get_qdm_tick_dataset(root) == old
    assert (root / old['file_id']).is_file()
    candidate = get_qdm_tick_dataset(root / WORKSPACE)
    inode = (root / WORKSPACE / candidate['file_id']).stat().st_ino
    migrate_qdm_ticks_gzip(root, tick_runtime=runtime)
    assert get_qdm_tick_dataset(root) == candidate
    assert (root / candidate['file_id']).stat().st_ino == inode


def test_migration_rejects_row_count_mismatch_before_switch(legacy):
    from kronos_ops.qdm_tick_migration import migrate_qdm_ticks_gzip
    from kronos_ops.qdm_ticks import MANIFEST
    root, runtime, old = legacy
    path = root / MANIFEST
    value = json.loads(path.read_text())
    value['summary']['rows'] += 1
    path.write_text(json.dumps(value))
    before = path.read_bytes()
    with pytest.raises(ValueError, match='row count mismatch'):
        migrate_qdm_ticks_gzip(root, tick_runtime=runtime)
    assert path.read_bytes() == before
    assert (root / old['file_id']).exists()


def test_migration_rejects_wrong_canonical_digest(legacy):
    from kronos_ops.qdm_tick_migration import migrate_qdm_ticks_gzip
    from kronos_ops.qdm_ticks import MANIFEST
    root, runtime, old = legacy
    path = root / MANIFEST
    value = json.loads(path.read_text())
    value['summary']['sha256'] = '0' * 64
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='canonical CSV digest'):
        migrate_qdm_ticks_gzip(root, tick_runtime=runtime)
    assert (root / old['file_id']).exists()


def test_tampered_compressed_storage_rejected_even_with_updated_stat(ticks, tmp_path):
    from kronos_ops.qdm_dataset import _identity
    from kronos_ops.qdm_ticks import MANIFEST, GZIP_FILENAME
    root = tmp_path / 'data'
    summary = publish_qdm_ticks(ticks, root)
    target = root / summary['file_id']
    target.write_bytes(gzip.compress(ticks.read_bytes().replace(b'2640.123', b'2640.125')))
    path = root / MANIFEST
    value = json.loads(path.read_text())
    value['identities'][GZIP_FILENAME] = _identity(target)
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='storage digest changed'):
        get_qdm_tick_dataset(root)


def test_migration_refuses_active_tick_job(legacy):
    import os
    from kronos_ops.qdm import _lock
    from kronos_ops.qdm_tick_migration import migrate_qdm_ticks_gzip
    root, runtime, old = legacy
    fd = _lock(runtime)
    try:
        with pytest.raises(ValueError, match='runtime is active'):
            migrate_qdm_ticks_gzip(root, tick_runtime=runtime)
    finally:
        os.close(fd)
    assert get_qdm_tick_dataset(root) == old


def test_migration_rejects_tampered_candidate_before_switch(legacy):
    from kronos_ops.qdm_tick_migration import migrate_qdm_ticks_gzip, WORKSPACE
    root, runtime, old = legacy
    migrate_qdm_ticks_gzip(root, tick_runtime=runtime, prepare_only=True)
    candidate = get_qdm_tick_dataset(root / WORKSPACE)
    target = root / WORKSPACE / candidate['file_id']
    target.write_bytes(gzip.compress(b'timestamps,bid,ask\n'))
    with pytest.raises(ValueError, match='differs from original'):
        migrate_qdm_ticks_gzip(root, tick_runtime=runtime)
    assert get_qdm_tick_dataset(root) == old
    assert (root / old['file_id']).exists()


def test_migration_recovers_after_switch_before_cleanup(legacy, monkeypatch):
    from kronos_ops import qdm_tick_migration as migration
    root, runtime, old = legacy
    cleanup = migration._cleanup_original
    def interrupted(*args):
        raise OSError('simulated cleanup interruption')
    monkeypatch.setattr(migration, '_cleanup_original', interrupted)
    with pytest.raises(OSError, match='interruption'):
        migration.migrate_qdm_ticks_gzip(root, tick_runtime=runtime)
    assert get_qdm_tick_dataset(root)['storage_format'] == 'csv+gzip'
    assert (root / old['file_id']).exists()
    monkeypatch.setattr(migration, '_cleanup_original', cleanup)
    assert migration.migrate_qdm_ticks_gzip(root, tick_runtime=runtime)['status'] == 'already_migrated'
    assert not (root / old['file_id']).exists()


def test_migration_protects_free_space(legacy, monkeypatch):
    from collections import namedtuple
    from kronos_ops import qdm_dataset
    from kronos_ops.qdm_tick_migration import migrate_qdm_ticks_gzip
    root, runtime, old = legacy
    usage = namedtuple('usage', 'total used free')
    monkeypatch.setattr(qdm_dataset.shutil, 'disk_usage', lambda _: usage(1000, 999, 1))
    with pytest.raises(qdm_dataset.QdmInsufficientSpace):
        migrate_qdm_ticks_gzip(root, tick_runtime=runtime)
    assert get_qdm_tick_dataset(root) == old
    assert (root / old['file_id']).exists()


@pytest.mark.parametrize('tamper', [False, True])
def test_migration_exercises_training_bars_before_cutover(legacy, tamper):
    pytest.importorskip('pyarrow')
    from kronos_ops.qdm_dataset import _identity
    from kronos_ops.qdm_tick_migration import migrate_qdm_ticks_gzip
    from kronos_ops.qdm_ticks import MANIFEST, FILENAME
    from kronos_ops.training_data import _tick_minutes
    root, runtime, old = legacy
    source = root / old['file_id']
    source.write_text('timestamps,bid,ask\n' + ''.join(
        f'2025-01-02T12:0{i}:00.000+00:00,{2640+i},{2641+i}\n' for i in range(5)))
    value = json.loads((root / MANIFEST).read_text())
    value['summary'].update(rows=5, bytes=source.stat().st_size,
                            sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    value['summary']['source_sha256'] = value['summary']['sha256']
    value['identities'][FILENAME] = _identity(source)
    (root / MANIFEST).write_text(json.dumps(value))
    expected, _ = _tick_minutes(root, old['file_id'], {'quote_convention': 'bid'})
    assert len(expected) == 3
    reference = root / 'reference.parquet'
    if tamper:
        expected.loc[1, 'close'] += 1
    expected.to_parquet(reference)
    if tamper:
        with pytest.raises(ValueError, match='bid OHLC differs'):
            migrate_qdm_ticks_gzip(root, tick_runtime=runtime, reference_parquet=reference)
        assert source.exists()
        assert get_qdm_tick_dataset(root)['file_id'] == old['file_id']
    else:
        result = migrate_qdm_ticks_gzip(root, tick_runtime=runtime, reference_parquet=reference)
        assert result['training_bars']['rows'] == 3
        assert result['training_bars']['bid_ohlc_sha256'] == result['training_bars']['reference_bid_ohlc_sha256']
        assert not source.exists()


def test_migration_refuses_external_tick_runtime(legacy, monkeypatch):
    from kronos_ops import qdm_tick_migration as migration
    root, runtime, old = legacy
    monkeypatch.setattr(migration, 'external_busy', lambda _: True)
    with pytest.raises(ValueError, match='External QDM tick runtime is active'):
        migration.migrate_qdm_ticks_gzip(root, tick_runtime=runtime)
    assert get_qdm_tick_dataset(root) == old


def test_migration_recovers_directory_move_before_manifest_switch(legacy, monkeypatch):
    from kronos_ops import qdm_tick_migration as migration
    root, runtime, old = legacy
    atomic = migration._atomic_json
    def interrupted(path, value):
        if path == root / migration.MANIFEST:
            raise OSError('simulated switch interruption')
        atomic(path, value)
    monkeypatch.setattr(migration, '_atomic_json', interrupted)
    with pytest.raises(OSError, match='switch interruption'):
        migration.migrate_qdm_ticks_gzip(root, tick_runtime=runtime)
    assert get_qdm_tick_dataset(root) == old
    assert (root / old['file_id']).exists()
    monkeypatch.setattr(migration, '_atomic_json', atomic)
    assert migration.migrate_qdm_ticks_gzip(root, tick_runtime=runtime)['status'] == 'migrated'
    assert not (root / old['file_id']).exists()


def test_migration_restarts_interrupted_partial_compression(legacy, monkeypatch):
    from kronos_ops import qdm_tick_migration as migration
    root, runtime, old = legacy
    check_space = migration.require_qdm_space
    def interrupted(path, *, additional_bytes=0):
        if additional_bytes == migration.CHUNK * 2:
            raise OSError('simulated compression interruption')
        return check_space(path, additional_bytes=additional_bytes)
    monkeypatch.setattr(migration, 'require_qdm_space', interrupted)
    with pytest.raises(OSError, match='compression interruption'):
        migration.migrate_qdm_ticks_gzip(root, tick_runtime=runtime)
    assert get_qdm_tick_dataset(root) == old
    assert (root / old['file_id']).exists()
    monkeypatch.setattr(migration, 'require_qdm_space', check_space)
    assert migration.migrate_qdm_ticks_gzip(root, tick_runtime=runtime)['status'] == 'migrated'
    assert not list((root / migration.WORKSPACE).rglob('*.partial'))
