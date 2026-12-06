"""Validation and test windows of the single-file CSV trainer reach back across their split boundary.

Every bar after a boundary must be scorable as a target with its full lookback; the rows before the
boundary serve only as context and are never scored.  The idea is from the fork UnicornLee/Kronos
(e4fcd9a0ae7f).  Made-up bars.
"""
import numpy as np
import pandas as pd
import pytest

from finetune_csv.finetune_base_model import CustomKlineDataset

LOOKBACK, PREDICT = 3, 2


@pytest.fixture
def bars(tmp_path):
    frame = pd.DataFrame({'timestamps': pd.date_range('2024-01-01', periods=20, freq='h')})
    for name in ['open', 'high', 'low', 'close', 'volume', 'amount']:
        frame[name] = np.arange(20, dtype=float) + 1
    path = tmp_path / 'bars.csv'
    frame.to_csv(path, index=False)
    return path, frame['timestamps']


def scored_and_context(dataset):
    """Timestamps each window scores as a target, and the rows it reads but does not score."""
    scored, unscored = set(), set()
    for index in range(len(dataset)):
        _, _, excluded = dataset[index]
        rows = dataset.timestamps.iloc[index:index + dataset.window]
        for position in range(1, dataset.window):  # position 0 is never a next-token target
            (unscored if excluded[position] else scored).add(rows.iloc[position])
    return scored, unscored


@pytest.mark.parametrize('kind,first,last', [('val', 10, 14), ('test', 15, 19)])
def test_every_bar_after_a_ratio_boundary_is_scored_and_no_bar_before_it(bars, kind, first, last):
    path, stamps = bars
    dataset = CustomKlineDataset(path, data_type=kind, lookback_window=LOOKBACK, predict_window=PREDICT,
                                 train_ratio=.5, val_ratio=.25, test_ratio=.25)
    scored, unscored = scored_and_context(dataset)
    assert scored == set(stamps.iloc[first:last + 1])
    assert unscored == set(stamps.iloc[first - LOOKBACK + 1:first])
    assert dataset.context_rows == LOOKBACK
    assert list(dataset.timestamps) == list(stamps.iloc[first - LOOKBACK:last + 1])


@pytest.mark.parametrize('kind,first,last', [('val', 6, 11), ('test', 12, 15)])
def test_every_bar_after_a_time_boundary_is_scored_and_no_bar_before_it(bars, kind, first, last):
    path, stamps = bars
    dataset = CustomKlineDataset(path, data_type=kind, lookback_window=LOOKBACK, predict_window=PREDICT,
                                 split_mode='time', train_end_time='2024-01-01 05:00:00',
                                 val_end_time='2024-01-01 11:00:00', test_end_time='2024-01-01 15:00:00')
    scored, unscored = scored_and_context(dataset)
    assert scored == set(stamps.iloc[first:last + 1])
    assert max(unscored) < stamps.iloc[first]


def test_training_windows_take_no_context_and_score_every_target(bars):
    path, stamps = bars
    dataset = CustomKlineDataset(path, data_type='train', lookback_window=LOOKBACK, predict_window=PREDICT,
                                 train_ratio=.5, val_ratio=.25, test_ratio=.25)
    assert dataset.context_rows == 0
    assert list(dataset.timestamps) == list(stamps.iloc[:10])
    for index in range(len(dataset)):
        assert not dataset[index][2].any()


def test_a_validation_split_shorter_than_one_window_is_scored_with_context(tmp_path):
    frame = pd.DataFrame({'timestamps': pd.date_range('2024-01-01', periods=8, freq='h')})
    for name in ['open', 'high', 'low', 'close', 'volume', 'amount']:
        frame[name] = np.arange(8, dtype=float) + 1
    path = tmp_path / 'short.csv'
    frame.to_csv(path, index=False)
    dataset = CustomKlineDataset(path, data_type='val', lookback_window=2, predict_window=1,
                                 train_ratio=.75, val_ratio=.25, test_ratio=0)
    scored, _ = scored_and_context(dataset)
    assert scored == set(frame['timestamps'].iloc[6:8])  # two validation bars, a window needs four rows


def test_without_boundary_context_a_split_keeps_to_its_own_rows(bars):
    path, stamps = bars
    dataset = CustomKlineDataset(path, data_type='val', lookback_window=2, predict_window=1,
                                 train_ratio=.5, val_ratio=.25, test_ratio=.25, boundary_context=False)
    assert dataset.context_rows == 0
    assert list(dataset.timestamps) == list(stamps.iloc[10:15])
    assert len(dataset) == 2 and not any(dataset[index][2].any() for index in range(len(dataset)))
