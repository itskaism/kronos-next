import numpy as np
import pandas as pd
import pytest

from examples.frozen_pilot import WINDOW, load_marks, predict_folds, technical, windows


def test_missing_week_excludes_lookback_and_target_without_bridging():
    dates = pd.bdate_range('2021-01-04', periods=460)
    marks = pd.Series(100 + np.arange(len(dates)) * .01, index=dates)
    times, _, _, ends = windows(marks)
    missing = times[44]
    # One mark isn't enough to form a weekly quote bar either.
    keep = (dates <= missing - pd.Timedelta(days=7)) | (dates >= missing)
    t, _, _, valid = windows(marks[keep])
    actual = set(t[valid]); expected = {d for d in times[ends] if not d - pd.Timedelta(weeks=WINDOW-1) <= missing <= d + pd.Timedelta(weeks=1)}
    assert actual == expected
    assert missing - pd.Timedelta(weeks=2) in actual
    assert missing + pd.Timedelta(weeks=WINDOW) in actual


def test_first_fold_is_blind_to_later_labels_and_test_feature_scaling():
    origins = pd.date_range('2021-01-01', '2025-12-19', freq='W-FRI')
    ends = origins + pd.Timedelta(weeks=1); rng = np.random.default_rng(9)
    x = rng.normal(size=(len(ends), 5)); frozen = rng.normal(size=(len(ends), 3)); y = x[:, 0] + frozen[:, 1]
    _, train, test, before = predict_folds(origins, ends, y, x, frozen)[0]
    assert ends[train].max() == origins[test].min() and ends[test].min().year == 2023
    x2, y2 = x.copy(), y.copy(); y2[test] += 1e6; x2[test[1:]] *= 100
    after = predict_folds(origins, ends, y2, x2, frozen)[0][3]
    for arm in before:
        assert after[arm][0] == before[arm][0]
    assert np.mean(abs(before['combined'] - y[test])) < .3 * np.mean(abs(before['persistence'] - y[test]))
    assert np.mean(abs(before['shuffled_combined'] - y[test])) > np.mean(abs(before['combined'] - y[test]))


def test_technical_features_use_only_given_weekly_marks():
    c = np.arange(1., 33.); p = np.stack([c,c+1,c-.5,c],axis=1)[None]
    v = technical(p)[0]
    np.testing.assert_allclose(v, [32/31-1,32/28-1,32/16-1,(c[-8:] / c[-9:-1] - 1).std(),33/31.5-1])


def test_changed_archive_is_rejected_before_decoding(tmp_path):
    f = tmp_path / 'daily.csv'; f.write_bytes(b'bad\xff')
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        load_marks(f, 'eurusd')
