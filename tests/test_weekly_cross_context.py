import numpy as np
import pandas as pd
import pytest

from examples.weekly_cross_context import WEEK, diagnostic, history_features, study


def marks(returns, weeks):
    closes = 100 * np.cumprod(1 + returns)
    return pd.concat([pd.Series(closes, index=weeks), pd.Series(closes, index=weeks-pd.Timedelta(days=1))]).sort_index()


def test_exact_one_week_context_recovers_delayed_driver_not_stale_control():
    weeks = pd.date_range('2014-01-03', '2025-12-26', freq='W-FRI')
    z = np.random.default_rng(13).normal(0, .016, len(weeks))
    own = marks(np.r_[0., 0., z[:-2]], weeks); related = marks(z, weeks)
    value = study(own, related)
    for fold in value['years'].values():
        mae = fold['mae']
        assert mae['cross'] < .25 * min(mae['own'], mae['delayed'], mae['zero'])
        assert fold['fit_through'] <= fold['first_origin']
    changed = related.copy(); changed[changed.index.year >= 2025] *= np.linspace(1.,2.,sum(changed.index.year >= 2025))
    altered = study(own, changed)
    assert altered['years'][2024] == value['years'][2024]
    assert altered['years'][2025]['mae']['cross'] != value['years'][2025]['mae']['cross']
    missing = weeks[160]; reduced = related[~related.index.isin([missing, missing-pd.Timedelta(days=1)])]
    features, _ = history_features(reduced)
    assert missing-WEEK in features.index and missing not in features.index and missing+31*WEEK not in features.index
    assert missing+32*WEEK in features.index and weeks[-1] in features.index


def test_costs_charge_both_legs_on_reversal_and_exit_at_gaps():
    dates = pd.to_datetime(['2024-01-05','2024-01-12','2024-01-26'])
    actual = np.array([.02, -.01, .03]); pred = np.array([1.,-1.,-1.])
    r = diagnostic(pred,actual,dates)
    assert r['turnover'] == 6 and r['gross'] == pytest.approx(0.)
    assert r['net_10bp'] == pytest.approx(-.006) and r['net_25bp'] == pytest.approx(-.015)
    assert all(value == 0 for value in diagnostic(np.zeros(3), actual, dates).values())
