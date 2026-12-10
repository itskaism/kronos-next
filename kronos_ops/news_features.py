"""Point-in-time deterministic text baseline, not a semantic sentiment model."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re

import numpy as np

from .news_context import NewsVersion, _utc, news_at


def _bins(bins):
    if type(bins) is not int or not 8 <= bins <= 256:
        raise ValueError("bins must be an integer in [8, 256]")
    return bins


@dataclass(frozen=True)
class TextFeature:
    version: NewsVersion
    ready_at: object
    values: tuple[float, ...]

    def __post_init__(self):
        if not isinstance(self.version, NewsVersion) or self.version.retracted:
            raise ValueError("require a nonretracted news version")
        ready = _utc(self.ready_at)
        if ready < self.version.first_seen_at:
            raise ValueError("text feature cannot precede delivery")
        object.__setattr__(self, "ready_at", ready)
        if not isinstance(self.values, tuple):
            raise ValueError("values must be immutable")
        _bins(len(self.values))
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in self.values):
            raise ValueError("require finite numeric text features")
        if not math.isclose(math.hypot(*self.values), 1., rel_tol=1e-7, abs_tol=1e-7):
            raise ValueError("text features must have unit L2 norm")


def encode_news_text(version, content, *, ready_at, bins=64):
    """Signed hashed unigram features of exact UTF-8 article-version bytes.

    Record actual extraction completion; the function cannot prove that clock.
    No vocabulary fitting, future corpus, pretrained model or network call.
    """
    _bins(bins)
    if not isinstance(version, NewsVersion) or not isinstance(content, bytes) or not 0 < len(content) <= 262144:
        raise ValueError("require a news version and 1..262144 text bytes")
    if hashlib.sha256(content).hexdigest() != version.content_sha256:
        raise ValueError("text bytes do not match the observed version digest")
    words = re.findall(r"[^\W_]+", content.decode("utf-8").casefold())
    if not words:
        raise ValueError("no text tokens")
    values = [0.] * bins
    for word in words:
        digest = hashlib.sha256(word.encode("utf-8")).digest()
        index = int.from_bytes(digest[:8], "little") % bins
        values[index] += 1. if digest[8] & 1 else -1.
    norm = math.hypot(*values)
    if norm == 0:
        raise ValueError("text hash collisions canceled every bin")
    return TextFeature(version, ready_at, tuple(v / norm for v in values))


def news_text_at(versions, features, *, origin, entity, max_age, bins=64):
    """Aggregate ready text features from latest eligible article versions.

    Deduplicate identical bytes, not semantic events. No observed text yields
    an all-false mask, not neutral sentiment. Counts describe the supplied
    eligible records and do not establish completeness of news coverage.
    """
    _bins(bins)
    origin = _utc(origin)
    versions = tuple(versions)
    visible = news_at(versions, origin=origin, entity=entity, max_age=max_age)
    by_key = {(v.source, v.article_id, v.version_id): v for v in versions}
    lookup = {}
    for feature in features:
        if not isinstance(feature, TextFeature) or len(feature.values) != bins:
            raise ValueError("incompatible text feature dimensions")
        v = feature.version
        key = (v.source, v.article_id, v.version_id)
        if key in lookup or by_key.get(key) != v:
            raise ValueError("duplicate text feature or unbound article version")
        lookup[key] = feature
    selected, missing = {}, 0
    for v in visible:
        key = (v.source, v.article_id, v.version_id)
        feature = lookup.get(key)
        if feature is None or feature.ready_at > origin:
            missing += 1
            continue
        old = selected.get(v.content_sha256)
        if old is not None and old.values != feature.values:
            raise ValueError("inconsistent hashed features for identical bytes")
        selected[v.content_sha256] = feature
    hashes = sorted(selected)
    values = np.mean([selected[h].values for h in hashes], axis=0) if hashes else np.zeros(bins)
    return {"values": values, "observed": np.full(bins, bool(hashes), dtype=bool),
            "eligible_versions": len(visible), "missing_text_versions": missing,
            "content_sha256": hashes, "encoder_id": f"signed-sha256-unigrams-v1:{bins}"}
