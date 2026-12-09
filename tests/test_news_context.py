from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from kronos_ops.news_context import NewsVersion, news_at


T = datetime(2025, 1, 1, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)


def version(**changes):
    row = NewsVersion("wire", "a", "v1", "a" * 64, "test fixture", T, T + HOUR,
                      T + 2 * HOUR, "extractor-v1", ("EURUSD",), "macro", 0.2)
    return replace(row, **changes)


def at(rows, hour, entity="EURUSD", age=24):
    return news_at(rows, origin=T + hour * HOUR, entity=entity, max_age=age * HOUR)


def test_delivery_and_extraction_gate_and_future_mutation():
    row = version()
    future = version(version_id="v2", published_at=T + 5 * HOUR,
                     first_seen_at=T + 6 * HOUR, features_ready_at=T + 7 * HOUR,
                     sentiment=-0.8)
    assert at([row], 0) == at([row], 1) == ()
    assert at([future, row], 2) == at([row], 2) == (row,)
    assert at([row, future], 6) == ()
    assert at([row, future], 7) == (future,)


def test_correction_removes_old_entity_and_retraction_suppresses():
    row = version()
    correction = version(version_id="v2", first_seen_at=T + 3 * HOUR,
                         features_ready_at=T + 4 * HOUR, entities=("USDJPY",))
    retract = version(version_id="v3", first_seen_at=T + 5 * HOUR,
                      features_ready_at=None, extractor_id=None, entities=(),
                      event_type=None, sentiment=None, retracted=True)
    assert at([row, correction], 4) == ()
    assert at([row, correction], 4, "USDJPY") == (correction,)
    assert at([row, correction, retract], 5, "USDJPY") == ()


def test_age_uses_publication_not_late_delivery():
    row = version(first_seen_at=T + 7 * HOUR, features_ready_at=T + 8 * HOUR)
    assert at([row], 8, age=4) == ()


def test_same_content_from_distinct_sources_is_not_counted_as_one_event():
    row = version()
    other = version(source="another")
    assert at([row, other], 2) == (other, row)


@pytest.mark.parametrize("changes", [
    {"published_at": T.replace(tzinfo=None)}, {"first_seen_at": T - HOUR},
    {"features_ready_at": T}, {"features_ready_at": None}, {"content_sha256": "bad"},
    {"rights_reference": ""}, {"entities": ["EURUSD"]}, {"entities": ("x", "x")},
    {"sentiment": float("nan")}, {"sentiment": 2}, {"retracted": True},
])
def test_invalid_versions_fail(changes):
    with pytest.raises(ValueError):
        version(**changes)


def test_duplicate_or_ambiguous_order_refused():
    row = version()
    for other in (row, version(version_id="v2")):
        with pytest.raises(ValueError):
            at([row, other], 3)


def test_unknown_extraction_is_not_zero_sentiment_or_old_features():
    row = version()
    pending = version(version_id="v2", first_seen_at=T + 3 * HOUR,
                      features_ready_at=None, extractor_id=None, entities=(),
                      event_type=None, sentiment=None)
    assert at([row, pending], 3) == ()
