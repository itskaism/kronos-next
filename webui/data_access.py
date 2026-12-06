"""Metadata and bounded forecast reads for published QDM generations."""
from pathlib import Path

import pandas as pd

from kronos_ops.qdm_dataset import COLUMNS, get_qdm_dataset, is_qdm_file_id, read_qdm_rows

try:
    from .windowing import select_prediction_window, validate_prediction_size
except ImportError:
    from windowing import select_prediction_window, validate_prediction_size


def managed_file_id(path: Path, data_dir: Path) -> str | None:
    relative = path.resolve().relative_to(Path(data_dir).expanduser().resolve())
    return relative.as_posix() if is_qdm_file_id(relative.as_posix()) else None


def managed_metadata(file_id: str, data_dir: Path) -> dict:
    summary = get_qdm_dataset(data_dir)
    if summary is None or summary['file_id'] != file_id:
        raise ValueError('Managed dataset is unpublished or stale; select the current dataset')
    return {
        'rows': summary['rows'], 'columns': list(COLUMNS),
        'start_date': summary['start_date'], 'end_date': summary['end_date'],
        'price_range': summary['price_range'], 'prediction_columns': COLUMNS[1:],
        'timeframe': '1 minutes', 'instrument': summary['symbol'],
        'source': 'QDM', 'timezone': summary['timezone'],
        'volume_policy': summary['volume_policy'], 'quality_issues': summary['quality_issues'],
        'dataset_sha256': summary['sha256'], 'source_sha256': summary['source_sha256'],
        'indexed': True,
    }


def managed_prediction_window(file_id: str, data_dir: Path, lookback: int, pred_len: int, start_date: str | None = None):
    validate_prediction_size(lookback, pred_len)
    rows, offset, summary = read_qdm_rows(
        file_id, data_dir, lookback=lookback, pred_len=pred_len, start_date=start_date,
    )
    frame = pd.DataFrame(rows, columns=COLUMNS)
    frame['timestamps'] = pd.to_datetime(frame['timestamps'], utc=True)
    frame.index += offset
    frame.attrs.update({
        'quality_issues': summary['quality_issues'], 'instrument': summary['symbol'],
        'source': 'QDM', 'dataset_sha256': summary['sha256'], 'source_sha256': summary['source_sha256'],
        'volume_policy': summary['volume_policy'], 'timestamp_semantics': summary['timestamp_semantics'],
        'source_file_id': summary['file_id'],
    })
    window = select_prediction_window(frame, lookback, pred_len, start_date)
    window.historical_start_idx += offset
    return frame, window
