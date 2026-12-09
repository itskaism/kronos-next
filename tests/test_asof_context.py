import numpy as np
import pytest

from kronos_ops.asof_context import align_context


def test_partial_bar_and_late_delivery_are_not_visible():
    close = np.array([60, 120, 180, 240])
    ready = np.array([61, 125, 190, 241])
    x = np.array([[1., 2.], [3., 4.], [5., 6.], [7., 8.]])
    observed = np.ones_like(x, dtype=bool)
    out = align_context([119, 124, 190], close, ready, x, observed, lookback=1)
    np.testing.assert_array_equal(out['close_at'][:, 0], [60, 120, 180])
    np.testing.assert_array_equal(out['values'][:, 0], [[1., 2.], [0., 0.], [5., 6.]])
    np.testing.assert_array_equal(out['observed'][:, 0], [[True, True], [False, False], [True, True]])


def test_missing_channels_and_future_mutations_do_not_change_earlier_context():
    close = np.arange(1, 6) * 60
    ready = close + 1
    x = np.arange(10, dtype=float).reshape(5, 2)
    mask = np.ones_like(x, dtype=bool)
    mask[1, 1] = False
    out = align_context([180], close, ready, x, mask, lookback=3)
    mutated = x.copy()
    mutated[1, 1] = np.nan
    mutated[2:] *= 100
    other = align_context([180], close, ready, mutated, mask, lookback=3)
    np.testing.assert_array_equal(out['values'], other['values'])
    np.testing.assert_array_equal(out['observed'], other['observed'])
    np.testing.assert_array_equal(out['observed'][0], [[True, True], [True, False], [False, False]])


def test_different_timeframe_grids_share_the_same_decision_clocks():
    origins = [3700, 3800]
    for close, lookback in ((np.arange(60, 3900, 60), 5), (np.array([1800, 3600, 5400]), 2)):
        x = np.ones((len(close), 1))
        result = align_context(origins, close, close, x, np.ones_like(x, dtype=bool), lookback=lookback)
        np.testing.assert_array_equal(result['origin'], origins)
        assert (result['close_at'] <= np.array(origins)[:, None]).all()
        assert result['values'].shape == (2, lookback, 1)


@pytest.mark.parametrize('kind', ['history', 'arrival', 'order', 'nan', 'mask', 'clock', 'budget'])
def test_invalid_context_rejected(kind):
    close = np.array([60, 120, 180])
    ready = close.copy()
    origins = [120]
    x = np.ones((3, 2))
    mask = np.ones_like(x, dtype=bool)
    lookback = 2
    if kind == 'history':
        lookback = 3
    elif kind == 'arrival':
        ready[0] -= 1
    elif kind == 'order':
        close = close[::-1]
    elif kind == 'nan':
        x[0, 0] = np.nan
    elif kind == 'mask':
        mask = mask.astype(int)
    elif kind == 'clock':
        origins = [120.]
    else:
        origins = np.arange(120, 500121)
    with pytest.raises(ValueError):
        align_context(origins, close, ready, x, mask, lookback=lookback)
