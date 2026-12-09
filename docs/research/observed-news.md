# Observed news versions (research input contract)

This is a deliberately provider-independent input to the news workstream in [Discussion #76](https://github.com/itskaism/kronos-next/discussions/76). It is not a news feed, an LLM, or an extraction-quality or predictive-skill claim.

Supply a frozen `NewsVersion` for each distinct article version, recording a stable provider identity, version identity, content digest, source rights declaration, the version publication time, its first observed delivery time, and the availability of the extracted features. All clocks are timezone-aware. Missing extraction is not neutral sentiment. A historical article retrieved now is not evidence that its exact text or extracted features were available at the historical origin.

```python
from datetime import timedelta
from kronos_ops.news_context import news_at

visible = news_at(records, origin=decision_time, entity="EURUSD",
                  max_age=timedelta(hours=24))
```

The selection is latest-observed per source/article, before entity and feature filters. A newer observed version invalidates old features even while extraction is pending; a retraction removes the article. The age limit is measured from publication of that version. Observation order must be unambiguous. Identical hashes from different sources remain separate source records and must not be counted as independent market events. Source versioning and cross-provider event deduplication remain separate tasks.

This interface accepts records from an external collector; it does not authenticate timestamps, verify rights, validate an extractor's knowledge cutoff, or archive text. For a real pilot freeze the source/version store, extractor and model identities, evaluation origins, and event deduplication policy. Compare technical-only, event-presence, structured-event and text-embedding arms. Record arrival and extraction delays and use prospective collection rather than invent historical clocks. Hold out entire event clusters. Report extraction correctness separately from forecast quality. Do not connect the output to a live strategy before independent evidence.

Local command: `python -m pytest -q tests/test_news_context.py` (17 passed; Python 3.13.5, pytest 9.0.2). No paid data, network, GPU or new dependencies are required.
