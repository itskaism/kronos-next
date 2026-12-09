import json

import numpy as np
import pandas as pd

from examples.weekly_macro import SNAPSHOT, features
from examples.fomc_statements import RANGE, number


def test_change_and_dissent_are_not_the_adopted_range():
    sentence = 'lower the target range for the federal funds rate by 1/4 percentage point to 4-1/4 to 4-1/2 percent.'
    assert tuple(map(number, RANGE.search(sentence).groups())) == (4.25, 4.5)
    releases = {r['date']: r for r in json.loads(SNAPSHOT.read_text())['records']}
    assert (releases['2024-12-18']['low_pct'], releases['2024-12-18']['high_pct']) == (4.25, 4.5)
    assert '2025-08-22' not in releases


def test_weekly_rate_change_waits_for_two_available_statements():
    rows = [{'date': d, 'low_pct': v, 'high_pct': v + .25}
            for d, v in [('2024-01-01', 1), ('2024-02-01', 2), ('2024-03-01', 4)]]
    t = pd.DatetimeIndex(['2024-02-08', '2024-02-09', '2024-03-08', '2024-03-09'])
    x = features(t, rows)
    assert np.isnan(x[0]).all()
    np.testing.assert_array_equal(x[1:], [[2.125, 1], [2.125, 1], [4.125, 2]])
    late = features(t, rows, delay=9)
    assert np.isnan(late[1]).all()
    np.testing.assert_array_equal(late[-1], [2.125, 1])
