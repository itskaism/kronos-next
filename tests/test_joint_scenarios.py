import numpy as np
import pytest

from kronos_ops.joint_scenarios import draw_joint_returns, fit_residual_correlation, joint_scores


def fixture():
    z = np.random.default_rng(12).normal(size=80)
    actual = np.column_stack((z, z * .9 + .1 * np.arange(80) / 80))
    origin = np.arange(80, dtype=np.int64)
    end = np.broadcast_to(origin[:, None] + 1, actual.shape).copy()
    return actual, np.zeros_like(actual), np.ones_like(actual), origin, end, end + 1


def test_fit_shrinks_and_draws_joint_dependence():
    corr = fit_residual_correlation(*fixture(), cutoff=81, shrinkage=.2)
    assert .75 < corr[0, 1] < .8
    np.testing.assert_allclose(np.diag(corr), 1)
    x = draw_joint_returns([0, 0], [1, 2], corr, draws=512, seed=6)
    np.testing.assert_array_equal(x, draw_joint_returns([0, 0], [1, 2], corr, draws=512, seed=6))
    assert np.corrcoef(x.T)[0, 1] > .65
    assert np.std(x[:, 1]) > np.std(x[:, 0]) * 1.7


def test_full_shrinkage_is_independence_control():
    np.testing.assert_array_equal(fit_residual_correlation(*fixture(), cutoff=81, shrinkage=1), np.eye(2))


@pytest.mark.parametrize('kind', ['late', 'early_end', 'scale', 'constant', 'duplicate', 'nan', 'shrinkage'])
def test_fit_rejects_invalid_evidence(kind):
    a, c, s, o, e, r = fixture()
    shrinkage = .2
    if kind == 'late':
        r[-1, 0] = 82
    elif kind == 'early_end':
        e[0, 0] = o[0]
    elif kind == 'scale':
        s[0, 0] = 0
    elif kind == 'constant':
        a[:, 0] = 2
    elif kind == 'duplicate':
        o[1] = o[0]
    elif kind == 'nan':
        a[0, 0] = np.nan
    else:
        shrinkage = 0
    with pytest.raises(ValueError):
        fit_residual_correlation(a, c, s, o, e, r, cutoff=81, shrinkage=shrinkage)


@pytest.mark.parametrize('corr', [[[1, 2], [2, 1]], [[1, .2], [.3, 1]], [[2, 0], [0, 1]]])
def test_invalid_correlation_refused(corr):
    with pytest.raises(ValueError):
        draw_joint_returns([0, 0], [1, 1], corr)


def test_scores_match_hand_calculated_empirical_distribution():
    x = np.array([[0., 0.], [2., 0.]])
    y = np.array([0., 0.])
    result = joint_scores(x, y)
    assert result['energy'] == pytest.approx(.5)
    assert result['variogram'] == pytest.approx(.5)
    assert joint_scores(np.zeros((2, 2)), y) == {'energy': 0., 'variogram': 0.}


def test_scores_detect_dependence_with_identical_marginals():
    together = [[-1, -1], [1, 1]]
    opposite = [[-1, 1], [1, -1]]
    assert joint_scores(together, [1, 1])['variogram'] < joint_scores(opposite, [1, 1])['variogram']
