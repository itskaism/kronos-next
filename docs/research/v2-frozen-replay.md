# Frozen V2 candidate replay and outcome scoring

The [retained research candidate](v2-retained-weights.md) now binds the declared
ordered feature schema (stream, feature, horizon and auxiliary names, plus
market/synthetic kind) and trained instrument-to-domain assignments. The
byte-pinned training CLI also binds the original protocol digest in the bundle.
Older bundles without a feature schema are not eligible for this replay path.
Retrain or export a schema-bound candidate from the exact registered inputs; do
not invent a schema after the fact.

## Freeze inputs and predictions before outcomes

Select one neural arm in the registered training protocol, retain its
`research_checkpoint` from the training report as `bundle.json`, and independently
record its canonical `bundle_sha256` and the exact code/environment. Create a
separate input snapshot using the same metadata and row schema described in
[v2-context-snapshot.md](v2-context-snapshot.md), **omitting both** `return_target`
and `label_ready`. The `label_end` field is the planned target clock, not an
observed outcome. Keep the full intended decision cohort and all input masks.
The forecast decoder rejects the two outcome fields rather than ignoring them.

```bash
python -m examples.v2_context_replay forecast \
  --bundle bundle.json --bundle-sha256 "$BUNDLE_SHA256" \
  --snapshot future.json --snapshot-sha256 "$INPUT_SHA256" > forecast.json
```

The digest for the bundle is its canonical envelope identity, while the input
snapshot digest binds exact file bytes. Replay constructs only the known small
V2 pilot architecture, verifies safetensors and model specification, checks
feature order and future target clocks, requires all origins after training,
and applies the original training scaling and representation without refitting.
Never-trained domains use the shared-only route; never-observed training
channels remain masked. The primary context is required. CUDA is opt-in and
fails without an available device. This is an inference-only research path.

Register the exact forecast bytes/hash and decision/issuance time before
outcomes arrive. The output contains ordered instrument/origin keys, domains,
planned label ends and 0.1/0.5/0.9 return quantiles. It never reads outcomes.
Hashes do not prove that the forecast was actually issued at a historical time,
that a model's training corpus was clean, or that feature names describe the
same units/transformations. Independently review source versions, availability,
rights and feature generation; keep the exact training and inference code.

## Score separately delivered outcomes

An outcome JSON has exactly `schema_version` (integer 1),
`input_snapshot_sha256`, `keys`, `label_end`, `label_ready` and `actual`.
Preserve the exact key and target-end order of the frozen forecast. The last
two arrays are `[rows,horizons]`. For an unavailable outcome, use null in both.
For a delivered outcome, provide its finite return and actual delivery UTC
epoch-second clock, at or after the target end. Use original observed values,
not today's reconstructed version, if claiming prospective results.

```bash
python -m examples.v2_context_replay score \
  --forecast candidate forecast.json "$FORECAST_FILE_SHA256" \
  --forecast zero zero.json "$ZERO_FILE_SHA256" --baseline zero \
  --outcomes outcomes.json --outcomes-sha256 "$OUTCOME_SHA256" \
  --score-as-of "$SCORING_CUTOFF" > scores.json
```

The scorer accepts model-neutral receipts with the same fields as the replay
output; external baselines declare their own independently registered model
identity and runtime. Freeze the same 0.1/0.5/0.9 levels, input identity, feature
schema, decision keys, domains and horizon clocks for all arms. For example,
a zero-return baseline supplies three zero quantiles per planned row/horizon.
Its receipt must also be issued and frozen independently before outcome scoring.

No silent intersection or dropping of planned origins is permitted. Scores
are paired on the same delivered cells at the cutoff; missing and late cells
remain explicitly null. Reports include per-origin pinball, inclusive outer
interval coverage, interval width, per-horizon and per-domain averages, and
mean pinball difference against the named baseline. These are descriptive
scores, not a confidence interval, multiple-testing-adjusted selection result,
calibration guarantee or trading policy. Apply the existing paired-evidence
methods on suitable chronological cohorts and account for overlapping targets
and related markets. No model promotion is authorized.

Local CPU verification: 35 new core tests passed, including actual small V2
training/replay for a held-out domain and a hybrid input, plus cohort/hash,
missing/late-label and mutation controls. The focused local suite including
prior component tests passed 81 tests before adding the two CLI integration
cases; those cases exercise the existing stable no-follow reader in repository
CI. All fixtures are synthetic, not market observations. No GPU or real-market
skill claim.
