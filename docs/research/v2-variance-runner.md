# Registered realized-variance pilot

Experimental follow-up to the [V2 sequence](v2-sequence.md), not a released
model or market result. Run one instrument at a time with exact, rights-cleared
source snapshots and predeclared UTC cutoffs. Use identical cutoffs in separate
asset-class runs. These are retrospective complete-case diagnostics; never
interpret them as a prospective test or multi-domain neural training.

## Input

Two UTF-8 CSVs with these exact headers (UTC epoch seconds, integer):

```
open_at,close_at,decision_at
close_at,available_at,open,high,low,close
```

The first file declares contiguous scheduled sessions; the second contains
actual fixed-interval OHLC bars in increasing close-time order. Every scheduled
bar must be present for a session to contribute. A missing bar masks the entire
session; there is no filling or artificial OHLC. No overnight return is
included: RV is the sum of squared log changes from first open through bar
closes. This contract does not cover signed prices, non-contiguous sessions,
corporate-action adjustment, contract rolls or live publication reconstruction.
Validate those separately rather than implying support from a metadata string.

The JSON manifest requires exactly these fields:

- `instrument_id`, `asset_class`, `calendar_id`, `source`, `rights_reference`,
  `price_basis` (nonempty strings).
- `availability_basis`: `observed` or `assumed`; an observed declaration is not
  independently authenticated. `data_kind`: `market` or `synthetic`.
- `interval_seconds`, `aggregation_delay_seconds` (integers).
- `zero_policy`: `reject` or `missing` (never a silent epsilon).
- `sessions_sha256`, `bars_sha256`: SHA-256 of the exact input bytes.

Retain source versions, date definitions, feed semantics and rights review.
Hashing bytes establishes identity, not data quality or legal clearance.

## Run

The four UTC cutoffs and all trial settings must be registered before inspecting
holdout results. With the locked project environment:

```bash
python -m examples.v2_variance_pilot --manifest manifest.json \
  --sessions sessions.csv --bars bars.csv \
  --baseline-end "$ANCHOR_END" --train-end "$TRAIN_END" \
  --test-end "$TEST_END" --score-as-of "$SCORE_AS_OF" \
  --horizons 1 5 22 --seed 651 --steps 100 --device cpu > pilot.json
```

The early Log-HAR anchor is fitted only on delivered labels at `baseline-end`.
Residual models train on later decisions whose targets arrive by `train-end`;
all test decisions occur after that cutoff. Refit OLS and WLS on the full
permitted training partition as stronger controls (WLS uses inverse trailing
22-session variance; exponentiation has no bias adjustment). All eight arms
are reported: RV persistence, fixed HAR anchor, refit HAR OLS/WLS, ridge
technical residual, random frozen encoder with trained head, trainable continuous
encoder, and shuffled log-residual control. Neural arms share initialization,
fixed update count and sampling schedule; parameter counts differ and the
report does not claim matched compute. Use explicit CUDA only on a verified
GPU. CPU repeatability tests do not establish bitwise CUDA reproducibility.

`score_variance_candidates` accepts independent candidate arrays with exactly
matched origin/label-end keys and returns all QLIKE and MSE losses. There is no
silent row intersection or ranking by the best test trial. The report keeps
planned and unscored test origins, partition origins, configuration and exact
input identities. Use existing `paired_evidence` for per-horizon block intervals,
and the model research decision for MCS/DM and incremental tests. Do not pool
related dates as independent market events. A real-data protocol must also add
pretrained Kronos/alternative models and OHLC features; this first continuous
pilot uses log RV only. No promotion or final holdout claim follows from this
runner. No market data or weights are distributed here.
