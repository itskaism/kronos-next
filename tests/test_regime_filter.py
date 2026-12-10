import numpy as np
import pytest

from kronos_ops.regime_filter import fit_volatility_regime, filter_volatility_regime


def train():
    c = np.arange(1, 41, dtype=np.int64)*60
    v = np.tile(np.r_[np.full(10, .01), np.full(10, .2)], 2)
    return c, c+1, v


def fitted():
    return fit_volatility_regime(*train(), cutoff=2401)


def evaluation():
    c = np.arange(41, 47, dtype=np.int64)*60
    return c, c+1, c+2, np.array([.01, .01, .2, .2, .01, .2])


def test_states_and_filter_on_planted_separated_variances():
    m = fitted()
    assert m.train_counts == (20, 20)
    assert m.means[1] > m.means[0]
    out = filter_volatility_regime(m, *evaluation())
    np.testing.assert_allclose(out['probabilities'].sum(axis=1), 1.)
    assert out['probabilities'][0, 0] > .99
    assert out['probabilities'][2, 1] > .99
    assert out['observed'].all()


def test_future_mutation_does_not_change_training_or_previous_filter():
    c, a, x = train()
    later = np.r_[x, [.4, .5]]
    c2 = np.r_[c, [2460, 2520]]
    assert fit_volatility_regime(c2, c2+1, later, cutoff=2401) == fitted()
    e = evaluation(); original = filter_volatility_regime(fitted(), *e)
    e[-1][3:] *= 10
    changed = filter_volatility_regime(fitted(), *e)
    np.testing.assert_array_equal(original['probabilities'][:3], changed['probabilities'][:3])


def test_late_or_missing_row_uses_transition_without_emission():
    c, a, o, x = evaluation()
    a[2] = o[2]+1
    x[3] = np.nan
    m = fitted()
    result = filter_volatility_regime(m, c, a, o, x)
    assert not result['observed'][2:4].any()
    np.testing.assert_allclose(result['probabilities'][2], result['probabilities'][1] @ np.array(m.transition))
    np.testing.assert_allclose(result['probabilities'][3], result['probabilities'][2] @ np.array(m.transition))
    x[2] = 100.
    np.testing.assert_array_equal(result['probabilities'], filter_volatility_regime(m, c, a, o, x)['probabilities'])


@pytest.mark.parametrize('kind', ['too_few', 'constant', 'late', 'zero', 'bad_clock', 'reverse', 'cutoff'])
def test_fit_refuses_invalid_or_unusable_cohort(kind):
    c, a, x = train(); cutoff = 2401
    if kind == 'too_few':
        cutoff = 500
    elif kind == 'constant':
        x[:] = 1.
    elif kind == 'late':
        a[:] = cutoff + 1
    elif kind == 'zero':
        x[0] = 0
    elif kind == 'bad_clock':
        a[0] = c[0]-1
    elif kind == 'reverse':
        c = c[::-1]
    else:
        cutoff = True
    with pytest.raises(ValueError):
        fit_volatility_regime(c, a, x, cutoff=cutoff)


def test_filter_refuses_training_period_and_partial_session_order():
    c, a, x = train()
    with pytest.raises(ValueError):
        filter_volatility_regime(fitted(), c, a, a, x)
    c, a, o, x = evaluation()
    o[0] = c[1]
    with pytest.raises(ValueError):
        filter_volatility_regime(fitted(), c, a, o, x)
