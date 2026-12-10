# Byte-pinned context research input

Run the [cross-market return-quantile pilot](v2-cross-market-training.md) from a source checkout using bounded, local UTF-8 JSON. This small interchange format is for an experimental pilot, not a replacement for an immutable Arrow/Parquet market-data lake. The runner does not download data, rent GPUs, fit a tokenizer or authenticate a source's rights.

The snapshot has exactly three top-level keys: `schema_version` (integer 1), `metadata` and `rows`. Metadata contains `kind` (market or synthetic), source and rights_reference (nonempty declarations), source_manifest_sha256 (declared upstream manifest identity), and ordered unique stream_ids, feature_names, horizon_ids and auxiliary_names. Rows are the fields accepted by the existing context pilot: instrument/domain arrays, integer UTC epoch-second origin, label_end and label_ready clocks, return_target, values and observed masks; optional auxiliary and auxiliary_observed must occur together. Use null for missing numeric values and explicit false masks for unavailable features. Null selected targets are refused by the pilot. Array shapes and exact field sets are checked; source data construction, causality, units and rights remain caller responsibilities. The prepared snapshot is limited to 32 MiB, not a compressed or executable archive.

Freeze a separate protocol JSON containing train_end, test_end, score_as_of, quotas, holdout_domains, holdout_instruments, seed, steps and device (cpu or cuda). All are required. Retain the exact source commit and environment lock separately. Compute and preregister both artifact digests before evaluation, not after selecting a favorable run.

```bash
python -m examples.v2_context_pilot \
  --snapshot prepared.json --snapshot-sha256 "$SNAPSHOT_SHA256" \
  --protocol protocol.json --protocol-sha256 "$PROTOCOL_SHA256" > report.json
```

Both files are read once using the existing no-follow stable-file reader. The parser checks the digest of those exact bytes before parsing. The report includes both digests and the snapshot metadata. No license verification or promotion is implied. A digest is an integrity identity, not evidence that an origin was observed or that the evaluation was preregistered. Keep source manifests and acquisition evidence independently. The protocol must be reviewed against the research decision before an actual market run.

Local isolated tests: 13 parser cases passed, using the existing strict JSON parsing function reproduced verbatim; CLI syntax compiled. The actual CLI integration test is included for locked CI and was not run locally because the full checkout is unavailable. Python 3.13.5, NumPy 2.3.5, pytest 9.0.2. All local examples are synthetic. No new dependencies.
