import numpy as np
import pytest

from kronos_ops.quantile_reliability import (apply_interval_expansion, fit_interval_expansion,
                                            interval_scores, select_research_interval)


SHA = 'a' * 64


def fit(**kwargs):
    o = np.arange(10, 19)
    data = dict(lower=np.zeros(9), upper=np.ones(9), actual=np.arange(9, dtype=float),
                origin=o, label_end=o + 1, label_ready=o + 2,
                train_cutoff=9, calibration_cutoff=20, scope='FX:H1:return', model_sha=SHA, alpha=.2)
    return fit_interval_expansion(**(data | kwargs))


def test_registered_rank_and_apply():
    model = fit()
    assert model.expansion == 6 and model.rows == 9
    lo, hi = apply_interval_expansion([1., 2.], [2., 3.], [21, 22], model,
                                     scope=model.scope, model_sha=SHA)
    np.testing.assert_array_equal(lo, [-5., -4.])
    np.testing.assert_array_equal(hi, [8., 9.])


def test_no_narrowing_when_all_labels_covered():
    assert fit(actual=np.ones(9) * .5).expansion == 0


@pytest.mark.parametrize('changes', [dict(train_cutoff=10), dict(calibration_cutoff=19),
    dict(alpha=.01), dict(model_sha='bad'), dict(lower=np.ones(9) * 2),
    dict(actual=np.full(9, np.nan)), dict(origin=np.ones(9, dtype=int) * 10)])
def test_fit_rejects_bad_splits_or_inputs(changes):
    with pytest.raises(ValueError):
        fit(**changes)


@pytest.mark.parametrize('origin,scope,sha', [(20, 'FX:H1:return', SHA), (21, 'FX:D1:return', SHA),
                                             (21, 'FX:H1:return', 'b' * 64)])
def test_apply_rejects_same_period_and_changed_identity(origin, scope, sha):
    with pytest.raises(ValueError):
        apply_interval_expansion(0., 1., origin, fit(), scope=scope, model_sha=sha)


def test_interval_score_penalizes_missed_outcome_and_counts_boundaries():
    score = interval_scores([0., 0., 0.], [1., 1., 1.], [0., 1., 2.], alpha=.2)
    np.testing.assert_array_equal(score['covered'], [True, True, False])
    np.testing.assert_array_equal(score['score'], [1., 1., 11.])


def test_research_fallback_and_abstention_are_distinct():
    candidate, baseline = (-.1, .1), (-.2, .2)
    assert select_research_interval(candidate, baseline, data_ready=True, candidate_eligible=True, max_width=.5)['source'] == 'candidate'
    assert select_research_interval(candidate, baseline, data_ready=True, candidate_eligible=False, max_width=.5)['source'] == 'baseline'
    assert select_research_interval(candidate, baseline, data_ready=False, candidate_eligible=True, max_width=.5)['source'] == 'abstain'
    assert select_research_interval(candidate, baseline, data_ready=True, candidate_eligible=True, max_width=.01)['source'] == 'abstain'
    with pytest.raises(ValueError):
        select_research_interval((1., 0.), baseline, data_ready=True, candidate_eligible=True, max_width=.5)


def test_policy_does_not_use_overflowed_integer_width():
    bounds = (np.int64(-2**63), np.int64(2**63 - 1))
    selected = select_research_interval(bounds, (-.1, .1), data_ready=True,
                                       candidate_eligible=True, max_width=.5)
    assert selected['source'] == 'baseline'
    with pytest.raises(ValueError):
        select_research_interval(None, None, data_ready=True, candidate_eligible=True, max_width=True)
