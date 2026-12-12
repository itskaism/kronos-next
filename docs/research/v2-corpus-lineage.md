# Corpus shard lineage for market research

A storage-independent manifest complements the [byte-pinned prepared input](v2-context-snapshot.md). It deliberately does not add a Parquet reader, Arrow dependency, database, download or object-storage client. The actual financial corpus still has to be acquired, licensed, parsed and validated.

The exact manifest JSON contains schema_version 1 and a bounded list of shards. Each shard has a logical id (not a path), layer (bronze/raw, silver/validated, gold/training-ready), format (csv/json/parquet/arrow), sha256, size_bytes, instrument, domain, timeframe, source, rights_reference, kind (market/synthetic), availability_basis (observed/assumed/synthetic), captured_at (UTC epoch seconds), and parents (logical IDs in the preceding layer). Record transformations and timestamp semantics independently in the source manifests. Bronze has no parents; derived artifacts must name parents in the preceding layer. A derived artifact cannot claim observed availability if a parent is only assumed; synthetic and market lineage cannot be silently interchanged. Duplicate IDs and exact payload digests within a manifest are rejected to make accidental repeated shards explicit.

```python
from kronos_ops.research_corpus import decode_corpus_manifest, verify_corpus_shard
manifest = decode_corpus_manifest(raw_manifest_bytes, expected_sha256=registered_manifest_hash)
receipt = verify_corpus_shard(manifest, "gold-eurusd-h1", exact_shard_bytes)
```

Use the decoded manifest with one shard at a time; no implicit storage paths or bulk load. Call the existing no-follow reader for bounded local files, and parse the exact verified payload with the applicable source contract. A manifest digest can be used as source_manifest_sha256 in prepared context snapshots, but merely declaring it there does not verify the upstream corpus. Check all required parents/payloads before training, and bind dataset/split/protocol/model identities in the existing evaluation evidence. Hashes do not establish data rights, source truth, first availability, calendar correctness, or absence of leakage. The receipt always marks rights and semantics unverified.

Local isolated tests: `python -m pytest -q tests/test_research_corpus.py` — 15 passed on Python 3.13.5/pytest 9.0.2 with the existing strict JSON parser copied verbatim. Fixture bytes deliberately do not represent real Parquet or market data. Full repository CI is separate.
