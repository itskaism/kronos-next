"""Observed-only news versions for point-in-time feature joins.

No collection, text extraction, sentiment model or license verification is
performed here. Version metadata and extracted features are caller supplied.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
import re


def _utc(value):
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("news clocks require timezone-aware datetimes")
    return value.astimezone(timezone.utc)


def _identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("news identifiers must be nonempty strings")


@dataclass(frozen=True)
class NewsVersion:
    source: str
    article_id: str
    version_id: str
    content_sha256: str
    rights_reference: str
    published_at: datetime
    first_seen_at: datetime
    # None means the extraction has not been made available to the system.
    features_ready_at: datetime | None = None
    extractor_id: str | None = None
    entities: tuple[str, ...] = ()
    event_type: str | None = None
    sentiment: float | None = None
    retracted: bool = False

    def __post_init__(self):
        for value in (self.source, self.article_id, self.version_id, self.rights_reference):
            _identifier(value)
        if not isinstance(self.content_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.content_sha256):
            raise ValueError("content_sha256 must identify exact version bytes")
        published, seen = _utc(self.published_at), _utc(self.first_seen_at)
        if seen < published:
            raise ValueError("a version cannot be observed before its publication")
        object.__setattr__(self, "published_at", published)
        object.__setattr__(self, "first_seen_at", seen)
        if type(self.retracted) is not bool or not isinstance(self.entities, tuple):
            raise ValueError("retracted must be bool and entities an immutable tuple")
        for entity in self.entities:
            _identifier(entity)
        if len(set(self.entities)) != len(self.entities):
            raise ValueError("duplicate entity identifiers")
        if self.features_ready_at is None:
            if self.extractor_id is not None or self.entities or self.event_type is not None or self.sentiment is not None:
                raise ValueError("extracted fields require a recorded availability time")
        else:
            ready = _utc(self.features_ready_at)
            if ready < seen:
                raise ValueError("extraction cannot precede observed version")
            object.__setattr__(self, "features_ready_at", ready)
            _identifier(self.extractor_id)
            _identifier(self.event_type)
            if self.sentiment is not None and (isinstance(self.sentiment, bool)
                    or not isinstance(self.sentiment, (int, float))
                    or not math.isfinite(self.sentiment) or not -1 <= self.sentiment <= 1):
                raise ValueError("sentiment must be finite in [-1, 1] or absent")
        if self.retracted and self.features_ready_at is not None:
            raise ValueError("retractions do not supply predictive features")


def news_at(versions, *, origin, entity, max_age):
    """Select latest visible versions, then filter by extraction, age and entity.

    A newly observed correction suppresses the preceding version even if its
    own features are not yet ready. A retraction suppresses immediately. Age
    is measured from version publication, not ingestion or extraction. The
    caller must retain source versions; later article text is not an archive.
    Different sources are not treated as independent events or deduplicated.
    """
    origin = _utc(origin)
    _identifier(entity)
    if not isinstance(max_age, timedelta) or max_age <= timedelta(0):
        raise ValueError("max_age must be a positive timedelta")
    ids, clocks, latest = set(), set(), {}
    for row in versions:
        if not isinstance(row, NewsVersion):
            raise ValueError("versions must contain NewsVersion records")
        key = (row.source, row.article_id)
        identity = (*key, row.version_id)
        clock = (*key, row.first_seen_at)
        if identity in ids or clock in clocks:
            raise ValueError("duplicate version identity or ambiguous observation order")
        ids.add(identity)
        clocks.add(clock)
        if row.first_seen_at <= origin and (key not in latest or row.first_seen_at > latest[key].first_seen_at):
            latest[key] = row
    return tuple(row for _, row in sorted(latest.items())
                 if not row.retracted and row.features_ready_at is not None
                 and row.features_ready_at <= origin and origin - row.published_at <= max_age
                 and entity in row.entities)
