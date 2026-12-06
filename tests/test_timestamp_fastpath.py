import pandas as pd
import pytest

from kronos_ops.data_contract import parse_research_timestamps


@pytest.mark.parametrize('as_series', [False, True])
@pytest.mark.parametrize('unit', ['ns', 'us'])
def test_typed_aware_timestamps_preserve_instants_order_and_input(as_series, unit):
    expected = pd.DatetimeIndex(['2026-11-01T06:30:00Z', '2026-11-01T05:30:00Z'])
    original = expected.tz_convert('America/New_York').as_unit(unit).rename('timestamps')
    values = pd.Series(original) if as_series else original
    before = values.copy(deep=True)
    actual = parse_research_timestamps(values, source_timezone='Asia/Jakarta')
    pd.testing.assert_index_equal(actual, expected)
    if as_series:
        pd.testing.assert_series_equal(values, before)
    else:
        pd.testing.assert_index_equal(values, before)


@pytest.mark.parametrize('as_series', [False, True])
def test_typed_aware_nat_remains_rejected(as_series):
    values = pd.DatetimeIndex(['2026-01-01T00:00:00Z', pd.NaT])
    if as_series:
        values = pd.Series(values)
    with pytest.raises(ValueError):
        parse_research_timestamps(values)


@pytest.mark.parametrize('source_timezone', [None, 'America/New_York'])
def test_empty_typed_clock_keeps_existing_declared_clock_policy(source_timezone):
    values = pd.DatetimeIndex([], tz='Asia/Jakarta', name='timestamps')
    expected = pd.DatetimeIndex([], tz='UTC' if source_timezone else None)
    pd.testing.assert_index_equal(parse_research_timestamps(values, source_timezone=source_timezone), expected)


def test_mixed_clock_object_input_still_fails_closed():
    aware = pd.Timestamp('2026-01-01T00:00:00Z')
    with pytest.raises(ValueError):
        parse_research_timestamps(pd.Series([aware, aware.tz_localize(None)], dtype=object))
