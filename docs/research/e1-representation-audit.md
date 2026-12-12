# E1: frozen weekly representation audit

E1 asks where Kronos loses information about next-week risk. It compares the
continuous projection with its signs, measures rank across transformer blocks
and checks whether adding each representation to the same statistical baseline
reduces forecast loss. This is a protocol, with no real-data results attached.

## Inputs and replay

Use the [P1 daily archives](../README.md#frozen-weekly-price-pilot) and the three
released pairs in the local Hugging Face cache. The runner checks both archive
SHA-256 hashes, validates each [checkpoint manifest](../checkpoint-evidence.md)
and verifies the pinned `config.json` and `model.safetensors` before loading.
It never downloads weights. From the repository root:

```bash
HF_HUB_OFFLINE=1 python -m examples.weekly_representation_audit \
  --eurusd fx.csv --brent brent.csv --device cpu --out e1.json
```

`--device cuda` requires CUDA. Omit `--out` for JSON on stdout. A summary goes
to stderr. The report includes input, code and manifest hashes, environment,
ordered origin and target dates, exclusions, targets, validation and audit
predictions and per-origin losses, diagnostics and paired comparisons. It
refuses to overwrite a report.

`--eurusd` keeps the P1 argument name. The Euro series in `fx.csv` is **EUR per
USD**, the local currency per US dollar. The runner does not invert it. Brent
uses the published spot price series. Weekly first/high/low/last are aggregates
of reference marks, not tradable OHLC. The dates do not establish when a mark
was published or whether it was subsequently revised.

## Clock and targets

Only marks from 2010-01-01 through 2025-12-31 enter the study. **2026 stays
sealed**, including any partial week whose Friday falls in 2026. Origin `t`
is the Friday ending a 32-week P1 window. Every input week needs at least two
positive daily marks. Volume and amount are absent, with zero sentinels.
Features use marks through `t`; all labels come from the week ending `t+1`.

| Target Friday | Use |
| --- | --- |
| 2011–2019 | Fit standardization, PCA, probes, rank diagnostics and the reconstruction threshold. |
| 2020–2022 | Select a single pair and transformer block. |
| 2023–2025 | Consumed descriptive audit cohort. No refit or model selection. |

At each boundary, drop earlier labels ending on or after the first origin of
the next partition. The four targets share one cohort. For positive daily
marks `P` within a Friday-ending week, define:

- `V = sum((log P[j] - log P[j-1])²)` for consecutive marks within the week.
  Exclude weeks with fewer than three marks or nonpositive `V`, counting each
  reason separately. The primary target is `log(V)`. This is a daily-mark
  proxy for variance, without overnight moves between weeks.
- `log_range = max(log(high / low), 1e-12)`.
- `log_return = R = log(last / first)` for that same week.
- `downside_event = 1[R[t+1] < -1.645 sqrt(EWMA[t])]`. Initialize the EWMA
  with the first valid weekly `V`. Each valid update retains 0.94 of the prior
  estimate and adds 0.06 of the new observation. Missing weeks skip the update.

The technical HAR baseline uses current `log(V)`, its trailing 4- and 16-week
means, current log range and close-to-close log returns over 1, 4 and 16 weeks.
Require all 16 variance observations. The separate scale controls add mean
close and population standard deviation divided by mean close over 32 weeks.

## Probes and controls

Mini uses Tokenizer-2k. Small and Base use Tokenizer-base and must agree on
every S1 and S2 ID. They do not provide independent tokenizer replications.
The runner takes the final position of each window at these stages:

- predictor-normalized, clipped OHLC and zero sentinels;
- raw quantizer projection, L2-normalized pre-sign vector and scaled bipolar bits;
- initial token plus calendar embedding, every transformer block before final
  RMSNorm, and the post-RMSNorm context.

Each probe uses HAR alone or HAR plus one stage. Standardize each column on
training rows with a standard deviation floor of `1e-6`. For stages wider than
16, project onto the first 16 training right singular vectors and report their
share of training variance. Fit ridge or binary logistic regression with L2
penalty 10 and an unpenalized intercept. Logistic Newton steps stop below
`1e-9` in maximum absolute change, with a 50-step limit.

Score log variance with QLIKE (`V / forecast - log(V / forecast) - 1`) and
log-MSE, clipping predicted log variance to `[-30, 30]`. Score log range and
log return with MAE and MSE. Score events with Brier loss and log loss, clipping
probabilities to `[1e-6, 1 - 1e-6]` for log loss only.

Compare Small's last pre-RMSNorm block against no calendar stamps, calendar
stamps shifted forward 13 weeks, a freshly initialized frozen Small with the
released tokenizer, shuffled training labels and the full 512-dimensional
P1-style probe. The scale controls use HAR alone and HAR plus this block. The
random model and training permutation use seed 651. Controls do not enter
selection.

## Diagnostics and decisions

Codebook entropy in nats, perplexity, top-ten mass, bit rates, clipping and
invalid OHLC frequencies pool all window positions. Overlapping weeks count
repeatedly. Reconstruction metrics instead compare just the final bar and its
previous close per origin, before and after OHLC repair. Report log-range MAE,
close-to-close log-return energy ratio, Spearman correlation with average ranks
and recall above the training 90th percentile of absolute raw moves. A decoded
nonpositive final price or previous close excludes that row from log metrics
and counts as a miss for a raw tail event. Undefined metrics are JSON `null`.

Training effective rank is the exponential entropy of centered covariance
eigenvalues above `1e-12` times the maximum. Report the leading component's
share too. A constant matrix has rank and leading share zero.

- **BSQ bottleneck, per pair:** pre-sign QLIKE must be at least 2% lower than
  post-sign QLIKE in both domains, on validation and audit separately. Each
  95% paired moving-block interval for pre-sign minus post-sign must end below
  zero. Use 2,000 non-wrapping draws of eight origins, seed 651, sharing draws
  across pairs within each domain and partition.
- **Layer collapse, per pair:** in both domains the last block's rank must fall
  at least 50% from the highest earlier training rank. The same earlier block
  must beat the last block by at least 2% on validation QLIKE in both domains.
- **Validation winner:** minimize the equal-weight mean of the two domain
  ratios of block QLIKE to HAR QLIKE. Break ties by Mini, Small, Base, then
  earlier block. Only transformer blocks compete. The winner need not beat HAR.

The intervals are exploratory, without adjustment for multiple comparisons.
Pretraining exposure is unknown. Neither a mechanism flag nor the validation
winner establishes out-of-sample skill. `selection_claim` and
`promotion_authorized` remain false.
