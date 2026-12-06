"""Immutable revision pins for the released, advertised checkpoint pairs.

Pins identify upstream files; they do not imply forecast quality or byte
verification at import time. The evidence manifests and their separate CI
receipts provide that distinction. Custom local checkpoints remain supported.
"""

from types import MappingProxyType


PINNED_HUB_REVISIONS = MappingProxyType({
    "NeoQuasar/Kronos-mini": "f4e68697d9d5aed55cef5c96aabc3376bcad9f81",
    "NeoQuasar/Kronos-small": "901c26c1332695a2a8f243eb2f37243a37bea320",
    "NeoQuasar/Kronos-base": "2b554741eca47781b64468546e77fef3e85130e6",
    "NeoQuasar/Kronos-Tokenizer-2k": "26966d0035065a0cae0ebad7af8ece35bc1fb51c",
    "NeoQuasar/Kronos-Tokenizer-base": "0e0117387f39004a9016484a186a908917e22426",
})

# Paths relative to the source checkout. Evidence is not loaded on import and
# is not a required package-data dependency of the inference wheel.
RELEASED_PAIR_MANIFESTS = MappingProxyType({
    "Kronos-mini": "evidence/checkpoint-manifest-mini.json",
    "Kronos-small": "evidence/checkpoint-manifest.json",
    "Kronos-base": "evidence/checkpoint-manifest-base.json",
})

__all__ = ["PINNED_HUB_REVISIONS", "RELEASED_PAIR_MANIFESTS"]
