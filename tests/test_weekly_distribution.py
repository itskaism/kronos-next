import numpy as np

from examples.weekly_distribution import WINDOW, distributions


def test_distributions_use_only_adjacent_observed_history_returns():
    prices = np.arange(1., WINDOW + 4)
    end = WINDOW
    ix = np.array([end])
    before = distributions(prices, ix)
    np.testing.assert_allclose(before['trailing'], [1 / prices[1:end]])
    np.testing.assert_array_equal(before['zero'], [[0.]])
    prices[end + 1:] *= 10
    prices[0] *= 5
    for arm, members in distributions(prices, ix).items():
        np.testing.assert_array_equal(members, before[arm])
    prices[end] *= 2
    changed = distributions(prices, ix)['trailing'] != before['trailing']
    assert np.flatnonzero(changed).tolist() == [WINDOW - 2]
