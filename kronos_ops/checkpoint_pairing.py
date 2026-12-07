"""Refuse a predictor and a tokenizer that do not belong together.

A Kronos predictor reads the tokens of the tokenizer it was trained with.  The released pairs are
Kronos-mini with Kronos-Tokenizer-2k, and Kronos-small and Kronos-base with Kronos-Tokenizer-base.
The predictor checks token widths at construction. The project artificial-hedge/dipcatcher reports Kronos-small
loaded with Tokenizer-2k as 2.5 to 6 times worse on its distribution score, with no error and no
warning (their figure, not reproduced here).

Two checks, both cheap and both incomplete on purpose:

* structure: the tokenizer's ``s1_bits`` and ``s2_bits`` must equal the predictor's.  It cannot tell
  two tokenizers with equal bit widths apart.
* released names: when both sources name released NeoQuasar repositories (a hub id or a hub cache
  path), they must be a released pair.  A fine-tuned or renamed checkpoint is not judged.
"""
from __future__ import annotations

import re

PUBLISHED_PAIRS = {
    "Kronos-mini": "Kronos-Tokenizer-2k",
    "Kronos-small": "Kronos-Tokenizer-base",
    "Kronos-base": "Kronos-Tokenizer-base",
}
_PUBLISHED = re.compile(r"(?:^|[/\\])(?:models--)?NeoQuasar(?:/|--)(Kronos-[A-Za-z0-9-]+?)(?=$|[/\\])")


def published_name(source) -> str | None:
    """The released NeoQuasar repository that ``source`` names (hub id or hub cache path), else None."""
    if source is None:
        return None
    match = _PUBLISHED.search(str(source))
    return match.group(1) if match else None


def published_pair_problem(model_source, tokenizer_source) -> str | None:
    """Why the two sources are not a released pair; None when they are, or when either is not a released name."""
    model_name, tokenizer_name = published_name(model_source), published_name(tokenizer_source)
    expected = PUBLISHED_PAIRS.get(model_name)
    if expected is None or tokenizer_name not in set(PUBLISHED_PAIRS.values()) or tokenizer_name == expected:
        return None
    return (f"{model_name} was released with {expected}, not with {tokenizer_name}: "
            "a predictor reads only the tokens of its own tokenizer")


def require_pair(model, tokenizer, *, model_source=None, tokenizer_source=None) -> None:
    """Raise ``ValueError`` when the predictor and the tokenizer cannot or should not be used together."""
    model_bits = (int(model.s1_bits), int(model.s2_bits))
    tokenizer_bits = (int(tokenizer.s1_bits), int(tokenizer.s2_bits))
    if model_bits != tokenizer_bits:
        raise ValueError(
            "The predictor and the tokenizer use different token widths "
            f"(s1_bits {model_bits[0]} against {tokenizer_bits[0]}, "
            f"s2_bits {model_bits[1]} against {tokenizer_bits[1]}): they were not trained together")
    problem = published_pair_problem(model_source, tokenizer_source)
    if problem:
        raise ValueError(problem)
