from datetime import date

import pytest

from examples.forward_weekly_score import metrics, score, target_mark


def test_score_uses_only_eligible_week_and_frozen_arms(tmp_path):
    for symbol, rows in [('DEXUSEU', '2026-12-15,1.1\n2026-12-18,1.2\n'), ('DCOILBRENTEU', '2026-12-17,99\n')]:
        (tmp_path/f'{symbol}.csv').write_text(f'observation_date,{symbol}\n2026-12-11,888\n{rows}2026-12-21,999\n')
    domains = score(tmp_path)['domains']
    assert domains['DCOILBRENTEU']['status'] == 'missing' and 'zero' not in domains['DCOILBRENTEU']
    fx = domains['DEXUSEU']
    assert fx['last_mark'] == '2026-12-18' and fx['empirical']['members'] == 29 and fx['zero']['members'] == 1
    assert fx['zero']['crps'] == abs(fx['realized'])
    assert target_mark(b'observation_date,X\n2026-12-18,\n2026-12-14,7\n2026-12-16,8\n', 'X') == (date(2026,12,16), 8)


@pytest.mark.parametrize('rows', ['2026-12-18,2\n2026-12-18,3', '2026-12-17,nan', '2026-12-18,-1'])
def test_refuses_invalid_target_marks(rows):
    with pytest.raises(ValueError):
        target_mark(f'observation_date,X\n{rows}\n'.encode(), 'X')


def test_empirical_score_equals_definition_with_linear_interval():
    paths = [-2., 0., 3., 3.]; actual = 1.
    expected = sum(abs(x-actual) for x in paths)/4 - sum(abs(x-y) for x in paths for y in paths)/32
    assert metrics(paths, actual) == {'members':4, 'crps':expected, 'covered80':True, 'width80':4.4}
