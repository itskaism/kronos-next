"""Publication and bounded indexed-window contracts; no QDM runtime required."""
import csv
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from kronos_ops import qdm_dataset as qdm
from webui.data_access import managed_metadata, managed_prediction_window
from webui.safe_files import list_data_files, resolve_data_file_id
from webui.windowing import select_prediction_window


def source_csv(tmp_path, rows=20):
    source = tmp_path / 'source-export.csv'
    with source.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Date', 'Time', 'Open', 'High', 'Low', 'Close', 'Volume'])
        start = datetime(2025, 1, 1)
        for i in range(rows):
            dt = start + timedelta(minutes=i)
            writer.writerow([dt.strftime('%Y.%m.%d'), dt.strftime('%H:%M'), 10 + i, 12 + i, 9 + i, 11 + i, 100 + i])
    return source


def test_publication_preserves_raw_source_but_excludes_unknown_volume(tmp_path):
    source = source_csv(tmp_path)
    original = source.read_bytes()
    root = tmp_path / 'data'
    summary = qdm.publish_qdm_csv(source, root)
    canonical = resolve_data_file_id(summary['file_id'], root)
    assert qdm.get_qdm_dataset(root) == summary
    assert source.read_bytes() == original
    assert (canonical.parent / 'source.csv').read_bytes() == original
    assert summary['source_sha256'] == hashlib.sha256(original).hexdigest()
    assert summary['sha256'] == hashlib.sha256(canonical.read_bytes()).hexdigest()
    assert summary['bytes'] == canonical.stat().st_size
    assert summary['rows'] == 20
    assert canonical.read_text().splitlines()[0] == 'timestamps,open,high,low,close'
    assert summary['start_date'] == '2025-01-01T00:00:00+00:00'
    assert [item['id'] for item in list_data_files(root)] == [summary['file_id']]
    with pytest.raises(ValueError):
        resolve_data_file_id(canonical.parent / 'source.csv', root)


@pytest.mark.parametrize('replacement', [
    '2025.01.01,00:00,10,12,9,11,nan',
    '2025.01.01,00:00,inf,12,9,11,2',
    '2025.01.01,00:00,10,9,8,11,2',
    '2025.01.01,00:00,10,12,11,11,2',
    '2025.01.01,00:00,-1,12,-2,11,2',
    '2025.01.01,00:00,10,12,9,11,-2',
    '2025.01.01,00:00:01,10,12,9,11,2',
    'invalid,00:00,10,12,9,11,2',
    '2025.01.01,00:00,10,12,9,11',
])
def test_invalid_rows_never_replace_previous_generation(tmp_path, replacement):
    source = source_csv(tmp_path)
    root = tmp_path / 'data'
    previous = qdm.publish_qdm_csv(source, root)
    source.write_text('Date,Time,Open,High,Low,Close,Volume\n' + replacement + '\n')
    with pytest.raises(ValueError):
        qdm.publish_qdm_csv(source, root)
    assert qdm.get_qdm_dataset(root) == previous
    assert not list(root.glob('.qdm-stage-*'))
    assert len(list((root / 'qdm').iterdir())) == 1


@pytest.mark.parametrize('second', ['00:00', '00:01'])
def test_duplicate_and_out_of_order_rows_are_not_repaired(tmp_path, second):
    source = tmp_path / 'bad.csv'
    source.write_text('Date,Time,Open,High,Low,Close,Volume\n'
                      '2025.01.01,00:01,10,12,9,11,1\n'
                      f'2025.01.01,{second},10,12,9,11,1\n')
    root = tmp_path / 'data'
    with pytest.raises(ValueError, match='duplicate or out-of-order'):
        qdm.publish_qdm_csv(source, root)
    assert qdm.get_qdm_dataset(root) is None
    assert list_data_files(root) == []


def test_missing_and_empty_source_rejected(tmp_path):
    root = tmp_path / 'data'
    with pytest.raises(ValueError, match='missing'):
        qdm.publish_qdm_csv(tmp_path / 'absent.csv', root)
    source = source_csv(tmp_path, 0)
    with pytest.raises(ValueError, match='no rows'):
        qdm.publish_qdm_csv(source, root)
    assert qdm.get_qdm_dataset(root) is None


@pytest.mark.parametrize('changed_source', [False, True])
def test_cancellation_and_callback_failure_do_not_publish(tmp_path, changed_source):
    source = source_csv(tmp_path)
    root = tmp_path / 'data'
    previous = qdm.publish_qdm_csv(source, root)
    if changed_source:
        source_csv(tmp_path, 21)
    stop = False

    def cancel_before_commit(progress):
        nonlocal stop
        if progress['phase'] == 'publishing':
            assert progress['rows'] == (21 if changed_source else 20)
            assert qdm.get_qdm_dataset(root) == previous
            assert [row['id'] for row in list_data_files(root)] == [previous['file_id']]
            stop = True

    with pytest.raises(qdm.QdmPublicationCancelled):
        qdm.publish_qdm_csv(source, root, progress=cancel_before_commit, cancelled=lambda: stop)

    def reject_truncated_export(progress):
        if progress['phase'] == 'publishing':
            raise ValueError('row count does not match native export')

    with pytest.raises(ValueError, match='row count'):
        qdm.publish_qdm_csv(source, root, progress=reject_truncated_export)
    assert qdm.get_qdm_dataset(root) == previous
    assert not list(root.glob('.qdm-stage-*'))
    assert not list(root.glob('.qdm-manifest-*'))
    assert len(list((root / 'qdm').iterdir())) == 1


@pytest.mark.parametrize('artifact', ['XAUUSD-M1.csv', 'index.sqlite3', 'source.csv'])
def test_artifact_mutation_fails_closed_without_csv_fallback(tmp_path, artifact):
    root = tmp_path / 'data'
    summary = qdm.publish_qdm_csv(source_csv(tmp_path), root)
    path = (root / summary['file_id']).parent / artifact
    with path.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='changed'):
        qdm.get_qdm_dataset(root)
    with pytest.raises(ValueError):
        resolve_data_file_id(summary['file_id'], root)
    assert list_data_files(root) == []


def test_old_generation_rejected_after_new_publication(tmp_path):
    root = tmp_path / 'data'
    source = source_csv(tmp_path)
    old = qdm.publish_qdm_csv(source, root)
    source_csv(tmp_path, 21)
    current = qdm.publish_qdm_csv(source, root)
    assert (root / old['file_id']).is_file()  # Retention does not make it selectable.
    assert [item['id'] for item in list_data_files(root)] == [current['file_id']]
    with pytest.raises(ValueError, match='stale'):
        managed_prediction_window(old['file_id'], root, 4, 3)


@pytest.mark.parametrize('fraction, first_row', [('', 7000), ('.000000001', 7001), ('.000001', 7001)])
def test_sparse_index_reads_only_bounded_context_and_targets(tmp_path, monkeypatch, fraction, first_row):
    root = tmp_path / 'data'
    summary = qdm.publish_qdm_csv(source_csv(tmp_path, 10000), root)
    canonical = root / summary['file_id']
    original_open = Path.open
    lines = []

    class CountedRead:
        def __init__(self, stream):
            self.stream = stream
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.stream.close()
        def seek(self, offset):
            return self.stream.seek(offset)
        def __iter__(self):
            for line in self.stream:
                lines.append(1)
                yield line

    def counted_open(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        return CountedRead(stream) if path == canonical else stream

    def forbid_full_csv(*args, **kwargs):
        raise AssertionError('managed path attempted a full CSV load')

    monkeypatch.setattr(Path, 'open', counted_open)
    monkeypatch.setattr(pd, 'read_csv', forbid_full_csv)
    info = managed_metadata(summary['file_id'], root)
    assert info['rows'] == 10000
    assert lines == []
    frame, latest = managed_prediction_window(summary['file_id'], root, 4, 3)
    assert len(lines) <= qdm.BLOCK_ROWS + 4
    assert len(frame) == 4
    assert latest.historical_start_idx == 9996
    assert latest.x_df['open'].tolist() == [10006, 10007, 10008, 10009]
    assert latest.actual_data == []
    lines.clear()
    start = (datetime(2025, 1, 1) + timedelta(minutes=7000)).isoformat() + fraction + 'Z'
    frame, historical = managed_prediction_window(summary['file_id'], root, 4, 3, start)
    assert len(lines) <= qdm.BLOCK_ROWS + 7
    assert len(frame) == 7
    assert historical.historical_start_idx == first_row
    assert historical.x_df['open'].tolist() == list(range(first_row + 10, first_row + 14))
    assert [row['open'] for row in historical.actual_data] == list(range(first_row + 14, first_row + 17))
    assert all(row['volume'] is None for row in historical.actual_data)
    assert list(historical.x_df.columns) == ['open', 'high', 'low', 'close']


def test_naive_and_offset_start_dates_select_same_utc_rows(tmp_path):
    root = tmp_path / 'data'
    summary = qdm.publish_qdm_csv(source_csv(tmp_path), root)
    windows = [managed_prediction_window(summary['file_id'], root, 4, 3, start)[1] for start in (
        '2025-01-01T00:05:00', '2025-01-01T00:05:00Z', '2025-01-01T09:05:00+09:00',
    )]
    for window in windows:
        assert window.historical_start_idx == 5
        assert window.x_df['open'].tolist() == [15, 16, 17, 18]
        assert str(window.x_timestamp.dt.tz) == 'UTC'
    with pytest.raises(ValueError, match='Insufficient'):
        managed_prediction_window(summary['file_id'], root, 4, 3, '2026-01-01')


def test_latest_one_row_context_uses_actual_last_cadence(tmp_path):
    root = tmp_path / 'data'
    summary = qdm.publish_qdm_csv(source_csv(tmp_path), root)
    frame, window = managed_prediction_window(summary['file_id'], root, 1, 2)
    assert len(frame) == 2
    assert window.historical_start_idx == 19
    assert window.y_timestamp.iloc[0] - window.x_timestamp.iloc[-1] == pd.Timedelta(minutes=1)


@pytest.mark.parametrize('aware', [False, True])
def test_generic_windows_normalize_request_timezone(aware):
    timestamps = pd.date_range('2025-01-01', periods=10, freq='min', tz='UTC' if aware else None)
    frame = pd.DataFrame({'timestamps': timestamps, 'open': 10, 'high': 12, 'low': 9, 'close': 11})
    window = select_prediction_window(frame, 2, 2, '2025-01-01T09:03:00+09:00')
    assert window.historical_start_idx == 3


def test_generation_switch_during_window_read_is_not_served(tmp_path, monkeypatch):
    root = tmp_path / 'data'
    summary = qdm.publish_qdm_csv(source_csv(tmp_path), root)
    original = qdm._read_manifest
    calls = 0

    def changed_manifest(path):
        nonlocal calls
        calls += 1
        value = original(path)
        if calls > 1:
            value['generation'] = '0' * 32
        return value

    monkeypatch.setattr(qdm, '_read_manifest', changed_manifest)
    with pytest.raises(ValueError, match='generation changed'):
        qdm.read_qdm_rows(summary['file_id'], root, lookback=4, pred_len=3)


def test_index_generation_metadata_mismatch_is_rejected(tmp_path):
    import sqlite3
    root = tmp_path / 'data'
    summary = qdm.publish_qdm_csv(source_csv(tmp_path), root)
    index = (root / summary['file_id']).parent / 'index.sqlite3'
    with sqlite3.connect(index) as connection:
        connection.execute('UPDATE metadata SET value = ?', (json.dumps({**summary, 'rows': 2}),))
    # Model a mismatched generation descriptor, not only an ordinary changed stat.
    manifest_path = root / qdm.MANIFEST
    manifest = json.loads(manifest_path.read_text())
    manifest['identities']['index.sqlite3'] = qdm._identity(index)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='index generation'):
        qdm.read_qdm_rows(summary['file_id'], root, lookback=4, pred_len=3)


def test_generic_qdm_named_folder_and_feather_remain_selectable(tmp_path):
    root = tmp_path / 'data'
    ordinary = root / 'qdm' / 'user-prices.csv'
    ordinary.parent.mkdir(parents=True)
    ordinary.write_text('timestamps,open,high,low,close\n2025-01-01,10,12,9,11\n')
    feather = root / 'user-prices.feather'
    # Selection must not deserialize either format just to enumerate files.
    feather.write_bytes(b'not opened by picker')
    assert {item['id'] for item in list_data_files(root)} == {
        'qdm/user-prices.csv', 'user-prices.feather',
    }
    assert resolve_data_file_id('qdm/user-prices.csv', root) == ordinary
    assert resolve_data_file_id('user-prices.feather', root) == feather


def test_gaps_are_preserved_without_calendar_repair(tmp_path):
    root = tmp_path / 'data'
    source = tmp_path / 'gapped.csv'
    source.write_text('Date,Time,Open,High,Low,Close,Volume\n'
                      '2025.01.01,00:00,10,12,9,11,1\n'
                      '2025.01.01,00:05,11,13,10,12,1\n'
                      '2025.01.01,00:06,12,14,11,13,1\n')
    summary = qdm.publish_qdm_csv(source, root)
    _, window = managed_prediction_window(summary['file_id'], root, 1, 2, '2025-01-01')
    assert summary['rows'] == 3
    assert [row['timestamp'] for row in window.actual_data] == [
        '2025-01-01T00:05:00+00:00', '2025-01-01T00:06:00+00:00',
    ]


@pytest.mark.parametrize('fraction, first_row', [
    ('', 5), ('.000000001', 6), ('.000001', 6),
])
@pytest.mark.parametrize('timezone', ['Z', '+09:00', ''])
def test_minute_boundary_precision_matches_generic_window(tmp_path, fraction, first_row, timezone):
    root = tmp_path / 'data'
    summary = qdm.publish_qdm_csv(source_csv(tmp_path, 20), root)
    generic = pd.read_csv(root / summary['file_id'])
    generic['timestamps'] = pd.to_datetime(generic['timestamps'], utc=True)
    generic = generic.astype({column: float for column in qdm.COLUMNS[1:]})
    hour = '09' if timezone == '+09:00' else '00'
    start = f'2025-01-01T{hour}:05:00{fraction}{timezone}'
    expected = select_prediction_window(generic, 4, 3, start)
    frame, actual = managed_prediction_window(summary['file_id'], root, 4, 3, start)
    assert len(frame) == 7
    assert actual.historical_start_idx == expected.historical_start_idx == first_row
    pd.testing.assert_frame_equal(actual.x_df, expected.x_df)
    pd.testing.assert_series_equal(actual.x_timestamp, expected.x_timestamp)
    pd.testing.assert_series_equal(actual.y_timestamp, expected.y_timestamp)
    assert actual.actual_data == expected.actual_data


def test_identical_source_reuses_verified_generation_without_output(tmp_path, monkeypatch):
    source = source_csv(tmp_path)
    root = tmp_path / 'data'
    previous = qdm.publish_qdm_csv(source, root)
    manifest_path = root / qdm.MANIFEST
    manifest_identity = qdm._identity(manifest_path)
    manifest_bytes = manifest_path.read_bytes()
    # Different source identity is fine: reuse is based on the complete digest.
    incoming = tmp_path / 'second-export.csv'
    incoming.write_bytes(source.read_bytes())

    def unexpected(*args, **kwargs):
        raise AssertionError('identical source must not allocate or revalidate a generation')

    monkeypatch.setattr(qdm.uuid, 'uuid4', unexpected)
    monkeypatch.setattr(qdm.csv, 'reader', unexpected)
    events = []
    assert qdm.publish_qdm_csv(incoming, root, progress=events.append) == previous
    assert events == [{'phase': 'publishing', 'rows': 20, 'materialized_bytes': 0}]
    assert qdm._identity(manifest_path) == manifest_identity
    assert manifest_path.read_bytes() == manifest_bytes
    assert len(list((root / 'qdm').iterdir())) == 1
    assert not list(root.glob('.qdm-stage-*'))


@pytest.mark.parametrize('artifact', ['XAUUSD-M1.csv', 'index.sqlite3', 'source.csv'])
def test_identical_source_rebuilds_changed_active_artifact(tmp_path, artifact):
    source = source_csv(tmp_path)
    root = tmp_path / 'data'
    previous = qdm.publish_qdm_csv(source, root)
    path = (root / previous['file_id']).parent / artifact
    with path.open('ab') as stream:
        stream.write(b'changed')
    current = qdm.publish_qdm_csv(source, root)
    assert current['file_id'] != previous['file_id']
    assert current['source_sha256'] == previous['source_sha256']
    assert current['sha256'] == previous['sha256']
    assert qdm.get_qdm_dataset(root) == current
    with pytest.raises(ValueError, match='stale'):
        qdm.read_qdm_rows(previous['file_id'], root, lookback=4, pred_len=3)


@pytest.mark.parametrize('change', ['source', 'manifest', 'canonical'])
def test_reuse_rechecks_identities_after_publishing_gate(tmp_path, change):
    source = source_csv(tmp_path)
    root = tmp_path / 'data'
    previous = qdm.publish_qdm_csv(source, root)

    def change_before_return(event):
        assert event['phase'] == 'publishing'
        if change == 'source':
            source_csv(tmp_path, 21)
        elif change == 'manifest':
            # Even an equivalent manifest rewrite invalidates this reuse attempt.
            manifest = root / qdm.MANIFEST
            replacement = root / 'replacement.json'
            replacement.write_bytes(manifest.read_bytes())
            replacement.replace(manifest)
        else:
            with (root / previous['file_id']).open('ab') as stream:
                stream.write(b'changed')

    with pytest.raises(ValueError, match='changed'):
        qdm.publish_qdm_csv(source, root, progress=change_before_return)
    assert len(list((root / 'qdm').iterdir())) == 1
    assert not list(root.glob('.qdm-stage-*'))


def test_chunked_copy_preserves_bom_quotes_and_crlf(tmp_path, monkeypatch):
    source = source_csv(tmp_path, 80)
    original = b'\xef\xbb\xbf' + source.read_bytes().replace(b',00:00,', b',"00:00",')
    source.write_bytes(original)
    monkeypatch.setattr(qdm, 'COPY_CHUNK_BYTES', 97)
    root = tmp_path / 'data'
    summary = qdm.publish_qdm_csv(source, root)
    canonical = root / summary['file_id']
    assert (canonical.parent / 'source.csv').read_bytes() == original
    assert summary['source_sha256'] == hashlib.sha256(original).hexdigest()
    assert summary['sha256'] == hashlib.sha256(canonical.read_bytes()).hexdigest()
    assert summary['rows'] == 80
    assert summary['bytes'] == canonical.stat().st_size


def test_full_copy_cancellation_cleans_unpublished_chunks(tmp_path, monkeypatch):
    source = source_csv(tmp_path, 80)
    root = tmp_path / 'data'
    monkeypatch.setattr(qdm, 'COPY_CHUNK_BYTES', 64)
    checks = 0

    def cancelled():
        nonlocal checks
        checks += 1
        return checks >= 4

    with pytest.raises(qdm.QdmPublicationCancelled):
        qdm.publish_qdm_csv(source, root, cancelled=cancelled)
    assert qdm.get_qdm_dataset(root) is None
    assert not list(root.glob('.qdm-stage-*'))


def test_chunked_full_validation_rejects_late_invalid_row(tmp_path, monkeypatch):
    source = source_csv(tmp_path, 80)
    root = tmp_path / 'data'
    previous = qdm.publish_qdm_csv(source, root)
    with source.open('a') as stream:
        stream.write('2025.01.01,01:20,10,9,8,11,1\n')
    monkeypatch.setattr(qdm, 'COPY_CHUNK_BYTES', 97)
    with pytest.raises(ValueError, match='inconsistent OHLC'):
        qdm.publish_qdm_csv(source, root)
    assert qdm.get_qdm_dataset(root) == previous
    assert len(list((root / 'qdm').iterdir())) == 1


def test_changed_raw_volume_requires_new_generation_even_with_identical_ohlc(tmp_path):
    source = source_csv(tmp_path)
    root = tmp_path / 'data'
    previous = qdm.publish_qdm_csv(source, root)
    source.write_bytes(source.read_bytes().replace(b',100\r\n', b',101\r\n'))
    current = qdm.publish_qdm_csv(source, root)
    assert current['file_id'] != previous['file_id']
    assert current['source_sha256'] != previous['source_sha256']
    assert current['sha256'] == previous['sha256']
    assert (root / current['file_id']).with_name('source.csv').read_bytes() == source.read_bytes()


def test_reuse_rebuilds_mismatched_index_metadata(tmp_path):
    import sqlite3
    source = source_csv(tmp_path)
    root = tmp_path / 'data'
    previous = qdm.publish_qdm_csv(source, root)
    index = (root / previous['file_id']).with_name('index.sqlite3')
    with sqlite3.connect(index) as connection:
        connection.execute('UPDATE metadata SET value = ?', (json.dumps({**previous, 'rows': 2}),))
    manifest_path = root / qdm.MANIFEST
    manifest = json.loads(manifest_path.read_text())
    manifest['identities']['index.sqlite3'] = qdm._identity(index)
    manifest_path.write_text(json.dumps(manifest))
    current = qdm.publish_qdm_csv(source, root)
    assert current['file_id'] != previous['file_id']
    assert current['rows'] == 20
    assert qdm.get_qdm_dataset(root) == current
