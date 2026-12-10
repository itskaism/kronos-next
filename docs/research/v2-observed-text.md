# Observed text baseline for news ablations

This research slice continues the [observed news contract](observed-news.md) and [cross-market pilot](v2-cross-market-training.md). It supplies a deterministic signed hashed unigram encoder with no fitted vocabulary, pretrained knowledge, network access, external tokenizer, or provider dependency. It is a lexical control, not a semantic, financial-sentiment or entity extraction model.

```python
from kronos_ops.news_features import encode_news_text, news_text_at

feature = encode_news_text(version, exact_utf8_article_bytes,
                           ready_at=recorded_completion, bins=64)
context = news_text_at(versions, text_features, origin=decision_time,
                       entity="EURUSD", max_age=age_limit, bins=64)
# context["values"] and context["observed"] can be included in the
# pilot's auxiliary numeric channels with a fixed feature schema.
```

The version hash must identify the exact UTF-8 text bytes passed to the encoder. An original HTML document hash is not interchangeable with a derived text hash; retain the original and extraction lineage separately. The caller records when the version was delivered, entity/event extraction became ready and text encoding finished. All those clocks are required by the as-of selection. The function cannot authenticate historical arrival times or the provenance of caller-supplied feature records. Its deterministic recipe does not make a retrospective collection prospective.

The aggregation uses the latest observed article versions, excludes pending or retracted versions, and deduplicates exact content hashes among available encodings. This is not cross-provider semantic event clustering: different wire rewrites may still count as separate texts. Missing/late text is recorded; no usable text produces a false mask rather than neutral sentiment. Counts describe supplied records and do not prove complete coverage. Freeze the encoder identity, dimension, source/rights and entity extraction before the pilot. Run technical-only, event-presence, numeric-event and hashed-text arms with delayed, shuffled and held-event controls. Compare any later semantic encoder against this baseline; record its version and cutoff uncertainty. No market-quality, licensing or deployment claim.

Local CPU command: `OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_news_features.py` — 10 passed. The local news-context dependency was reproduced with the exact blob from #88. Python 3.13.5, NumPy 2.3.5, pytest 9.0.2. Synthetic text fixtures only.
