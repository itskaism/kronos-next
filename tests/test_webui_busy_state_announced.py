"""The page tells a screen reader that it is busy, not only that the model status changed.

Seen in the fork pull request demolized/Kronos-small #1, which marks both the model status and the loading
container.
"""
import re
from pathlib import Path

PAGE = (Path(__file__).resolve().parents[1] / "webui" / "templates" / "index.html").read_text(encoding="utf-8")


def attributes_of(element_id: str) -> dict:
    tags = re.findall(r"<[a-zA-Z]+\b[^>]*\bid=\"%s\"[^>]*>" % re.escape(element_id), PAGE)
    assert len(tags) == 1, f"expected one element with id {element_id}, found {len(tags)}"
    return dict(re.findall(r"([a-zA-Z\-]+)=\"([^\"]*)\"", tags[0]))


def test_the_model_status_is_announced():
    attributes = attributes_of("model-status")
    assert attributes.get("role") == "status" and attributes.get("aria-live") == "polite"


def test_the_busy_state_is_announced():
    attributes = attributes_of("loading")
    assert attributes.get("role") == "status" and attributes.get("aria-live") == "polite"
    assert "loading" in attributes.get("class", "").split()  # the styles that show and hide it still apply
