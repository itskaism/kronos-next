from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib

import numpy as np
import pytest

from kronos_ops.news_context import NewsVersion
from kronos_ops.news_features import encode_news_text, news_text_at


T = datetime(2025, 1, 1, tzinfo=timezone.utc)
H = timedelta(hours=1)
TEXT = b"central bank raises rate by 25 basis points"


def version(content=TEXT, **kwargs):
    row = NewsVersion("wire", "a", "v1", hashlib.sha256(content).hexdigest(), "synthetic fixture",
                      T, T + H, T + 2 * H, "fixture-v1", ("EURUSD",), "macro", .2)
    return replace(row, **kwargs)


def at(versions, features, hour):
    return news_text_at(versions, features, origin=T + hour * H, entity="EURUSD", max_age=24 * H)


def test_text_is_deterministic_and_never_ready_early():
    v = version()
    f = encode_news_text(v, TEXT, ready_at=T + 3 * H)
    assert f == encode_news_text(v, TEXT, ready_at=T + 3 * H)
    early = at([v], [f], 2)
    assert early['missing_text_versions'] == 1 and not early['observed'].any()
    late = at([v], [f], 3)
    assert late['observed'].all() and np.linalg.norm(late['values']) == pytest.approx(1)


def test_identical_bytes_deduplicated_and_future_correction_is_causal():
    v = version()
    other = version(source="wire2")
    new = version(b"bank corrects statement", version_id="v2", first_seen_at=T + 4 * H,
                  features_ready_at=T + 5 * H)
    fs = [encode_news_text(r, TEXT, ready_at=T + 3 * H) for r in (v, other)]
    out = at([v, other, new], fs, 3)
    assert out['eligible_versions'] == 2 and len(out['content_sha256']) == 1
    np.testing.assert_array_equal(out['values'], at([v], fs[:1], 3)['values'])
    assert not at([v, new], fs[:1], 4)['observed'].any()


def test_unknown_and_retracted_article_are_masked():
    v = version()
    f = encode_news_text(v, TEXT, ready_at=T + 3 * H)
    retract = version(version_id="v2", first_seen_at=T + 4 * H, features_ready_at=None,
                      extractor_id=None, entities=(), event_type=None, sentiment=None, retracted=True)
    assert not at([v, retract], [f], 4)['observed'].any()
    assert not at([], [], 8)['observed'].any()


@pytest.mark.parametrize('kind', ['hash', 'early', 'bins', 'empty', 'utf8'])
def test_invalid_text_rejected(kind):
    v, text, ready, bins = version(), TEXT, T + 2 * H, 64
    if kind == 'hash':
        text = b"wrong version"
    elif kind == 'early':
        ready = T
    elif kind == 'bins':
        bins = 0
    elif kind == 'empty':
        text = b"!!!"
        v = version(text)
    else:
        text = b"\xff"
        v = version(text)
    with pytest.raises(ValueError):
        encode_news_text(v, text, ready_at=ready, bins=bins)


def test_duplicate_or_wrong_binding_rejected():
    v = version()
    f = encode_news_text(v, TEXT, ready_at=T + 3 * H)
    for versions, fs in (([v], [f, f]), ([version(source="other")], [f])):
        with pytest.raises(ValueError):
            at(versions, fs, 3)


def test_conflicting_duplicate_features_rejected():
    v, other = version(), version(source="other")
    f = encode_news_text(v, TEXT, ready_at=T + 3 * H)
    bad = replace(f, version=other, values=tuple(-x for x in f.values))
    with pytest.raises(ValueError, match="inconsistent"):
        at([v, other], [f, bad], 3)
