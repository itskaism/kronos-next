import numpy as np
import pytest

from kronos_ops.variance_windows import build_variance_windows, chronological_masks, log_har_forecast


def data(n=100):
    close = np.arange(1, n + 1, dtype=np.int64) * 86400
    return close, close + 1, close + 2, np.exp(np.random.default_rng(31).normal(size=n))


def test_windows_have_no_future_inputs_and_use_mean_session_target():
    close, seen, decision, rv = data()
    w = build_variance_windows(close, seen, decision, rv, horizons=(1, 5))
    i = w['origin_index'][0]
    assert i == 21
    np.testing.assert_array_equal(w['history'][0], rv[:22])
    np.testing.assert_allclose(w['actual'][0], [rv[22], rv[22:27].mean()])
    np.testing.assert_array_equal(w['label_ready'][0], [seen[22], seen[26]])
    changed = rv.copy()
    changed[22:] *= 100
    other = build_variance_windows(close, seen, decision, changed, horizons=(1, 5))
    np.testing.assert_array_equal(w['history'][0], other['history'][0])
    assert not np.array_equal(w['actual'][0], other['actual'][0])


def test_missing_and_late_history_are_excluded():
    close, seen, decision, rv = data()
    seen[21] = decision[21] + 1
    rv[40] = np.nan
    w = build_variance_windows(close, seen, decision, rv, horizons=(1, 5))
    assert 21 not in w['origin_index'] and 39 not in w['origin_index']
    assert w['excluded']['missing'] > 0 and w['excluded']['late_history'] > 0


def test_train_labels_must_be_delivered_and_test_targets_completed():
    close, seen, decision, rv = data()
    seen[55] = close[85]
    w = build_variance_windows(close, seen, decision, rv, horizons=(1, 5))
    train, test = chronological_masks(w, train_end=int(decision[56]), test_end=int(close[90]), score_as_of=int(close[95]))
    assert not np.any(train & test)
    assert np.all(w['label_ready'][train] <= decision[56])
    assert np.all(w['origin'][test] > decision[56])
    assert np.all(w['label_end'][test] <= close[90])
    assert 50 not in w['origin_index'][train]


@pytest.mark.parametrize('kind', ['naive', 'reversed', 'decision', 'arrival', 'zero', 'negative', 'inf', 'horizons'])
def test_invalid_input_rejected(kind):
    close, seen, decision, rv = data()
    horizons = (1, 5)
    if kind == 'naive':
        close = close.astype(float)
    elif kind == 'reversed':
        close = close[::-1]
    elif kind == 'decision':
        decision[0] = close[1]
    elif kind == 'arrival':
        seen[0] = close[0] - 1
    elif kind == 'zero':
        rv[0] = 0
    elif kind == 'negative':
        rv[0] = -1
    elif kind == 'inf':
        rv[0] = np.inf
    else:
        horizons = (5, 1)
    with pytest.raises(ValueError):
        build_variance_windows(close, seen, decision, rv, horizons=horizons)


def test_har_recovers_planted_log_model_including_wls():
    history = np.exp(np.random.default_rng(43).normal(size=(100, 22)))
    daily, week = history[:, -1], history[:, -5:].mean(axis=1)
    actual = np.column_stack([2 * daily ** .3 * week ** .2, week ** .7])
    for weights in (None, np.linspace(.5, 1.5, 80)):
        prediction = log_har_forecast(history[:80], actual[:80], history[80:], weights=weights)
        np.testing.assert_allclose(prediction, actual[80:], rtol=1e-10)


def test_har_rejects_rank_deficiency_and_bad_weights():
    x = np.ones((10, 22))
    y = np.ones((10, 1))
    with pytest.raises(ValueError, match='rank deficient'):
        log_har_forecast(x, y, x)
    with pytest.raises(ValueError, match='WLS'):
        log_har_forecast(x, y, x, weights=np.zeros(10))
