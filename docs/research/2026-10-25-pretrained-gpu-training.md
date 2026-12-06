# Pretrained GPU training dashboard

Maintainer research record from the private development phase, dated
2026-10-24 and 2026-10-25 and moved from the README on 2026-12-06. Evidence
files named below are local to the maintainers and are not distributed.

The local `/training` workspace adapts an existing, pinned Kronos checkpoint;
it does not train a new model from scratch. Full predictor fine-tuning is the
default, LoRA is optional, and the pretrained tokenizer stays frozen. Both modes
require CUDA; there is no CPU training fallback.

Select one published M1 or tick generation and choose from M1, M5, M15, M30,
H1, H4, D1, W1 and MN1; all nine are selected by default. One predictor and one
learned timeframe embedding produce one checkpoint; LoRA uses one shared adapter.
Each window belongs to one timeframe: this is not simultaneous cross-timeframe
attention. Training uses OHLC only, with timestamp/timeframe identity as
structural metadata; no indicators, news or fundamental features are added.

Intraday aggregation requires complete M1 constituents. D1/W1/MN1 aggregate
observed, closed UTC calendar periods; W1 starts Monday and MN1 uses real month
boundaries. Gaps are not filled and calendar bars do not imply complete exchange
coverage. Absent volume/amount remain zero sentinels; raw ticks never enter the
bar model.

Training quotas are maxima, not required equal draw counts. New jobs draw each
unique window at most once per epoch by default, rotate coverage deterministically,
and disclose actual unique/replay counts. Sparse timeframes therefore receive
fewer draws. Overlapping starts and repeated epochs are not independent evidence.
W1 context is capped at 52 bars and MN1 at 12.

New schema3 selections use `validation-price-v2`. Validation is frozen separately
from training quota, replay cap, training seed and learning rate. The
`validation_origins_per_timeframe` default is 256 (bounds 32–1024); available
history can yield fewer origins. Each origin uses T=0.6, top_p=0.9 and 10 sampled
paths to form a mean terminal-close forecast. Per-origin absolute errors are
compared with untouched pretrained weights and last-close persistence using
paired bootstrap CI95 (2,000 resamples) over ISO-week blocks shared by every
timeframe, so weeks that move all timeframes together widen the interval instead
of averaging out.

The macro ratio is the equal mean over scored timeframes with at least 32 origins;
timeframes below that count are exploratory, report-only. In the 2025 cohort,
W1/MN1 are exploratory, report-only (8 and 2 origins). Eligibility requires the macro ratio versus
pretrained to be below 1 with its CI95 upper bound below 1, and no scored
timeframe whose CI95 lower bound exceeds `1 + max_validation_regression`
(default 1.05). `beats_persistence` separately requires the macro persistence
ratio and its CI95 upper bound to be below 1; acceptance against pretrained
alone does not establish this. Teacher-forced token CE is diagnostic only.
Private fit CSVs exclude test labels; forecast inputs include future timestamps,
never future prices.

Peak learning rate, `lr_schedule` (`onecycle`: 3% warmup then cosine decay;
`constant`: 3% warmup then hold the peak), `validation_interval_steps` (0 means
epoch end only; otherwise every N optimizer steps also scores a candidate that
may be selected while early-stop patience still counts completed epochs),
`trainable_layers` (0 trains the full model; N keeps only the top N transformer
blocks, final norm, dependency layer, heads and temporal/timeframe embeddings
trainable; full mode only) and early-stop patience are explicit controls. The
default peak learning rate is 0.00001. The untouched pretrained forecast for an
identical cohort, weights and decoding is cached under the private training
state (`baseline-cache/`, digest-checked) so repeated jobs skip recomputing it.
The first qualifying candidate must beat the baseline; later replacements must
exceed the minimum improvement over the selected checkpoint. Exact resume
preserves sampling, optimizer/RNG state, selection history and the original
scheduler horizon.
Without a qualifying candidate, the job ends as rejected; it does not export
a fake trained baseline or register a model.
An accepted checkpoint records its own epoch/step separately from the final
optimizer cursor. Held-out reporting is optional and off for development.
Historical schema1/2 jobs remain listed with `approved=false` and
`price_gate="not_applied"`; only an accepted schema3 `validation-price-v2`
selection is approved. Registered models expose `gate_policy`,
`pretrained_ratio_macro`, `persistence_ratio_macro` and `beats_persistence`;
historical models have no v2 metrics. Nothing automatically promotes or loads a
model, and validation acceptance is not a trading claim.

Source and checkpoint identities are local and auditable. The upstream paper
[reports pretraining through June 2024](https://arxiv.org/html/2508.02739v1);
exact XAUUSD corpus membership is not known. “Later temporal holdout” must not be
relabelled “never pretrained on XAUUSD.”
See [training configuration and operating limits](../../webui/README.md#managed-pretrained-gpu-training).

## Why the training policy changed

A completed ten-epoch, full-weight CUDA run used 737,280 draws across all nine
timeframes and selected epoch 1 by the historical CE policy:

| Diagnostic | Epoch 1 | Epoch 10 |
|---|---:|---:|
| Training token loss | 1.8381 | 1.3841 |
| Equal-timeframe validation token CE | 1.6372 | 2.0469 |

Six intraday validation losses improved slightly; W1 and MN1 accounted for 98.2%
of the net macro increase. Across that run, 81,920 MN1 draws reused only 241
overlapping window starts. Monthly validation contained just two target windows.
Fixed-input GPU controls confirmed that stochastic validation noise did not
explain the large coarse-timeframe regression. These observations motivate capped
replay and price-based guards; they do not establish that learning rate alone
caused the problem. New teacher-forced CE is not directly comparable with the
historical sampled-S1 diagnostic above. Previously used 2026 data remains
report-only, never a fresh holdout or a tuning target.

## Recipe experiments with the v2 gate (2026-10-25)

Same 1,554-origin development cohort, decoding T=0.6/top_p=0.9/10 paths, one
RTX 4090, 256 training windows per timeframe (72 optimizer steps per epoch),
batch 32, seed 17 unless stated. Scores are macro MAE ratios against untouched
Kronos-small (lower is better); pretrained itself scores 1.078 against
last-close persistence on this cohort.

| Arm | Change | Best macro vs pretrained (CI95) | Same checkpoint vs last-close (CI95) | Outcome |
|---|---|---:|---:|---|
| E1 | peak LR 1e-5, 8 epochs | 0.949 at epoch 1 (0.927–0.975) | 1.021 (0.993–1.056) | accepted at epoch 1 |
| E2 | peak LR 4e-5 | 0.975 (0.931–1.031) | 1.051 (1.003–1.111) | rejected: CI95 upper ≥ 1 |
| E3 | 1,024 windows per timeframe, 4 epochs | 0.970 (0.929–1.024) | 1.047 (1.000–1.104) | rejected: CI95 upper ≥ 1 |
| E4 | E1 with seed 18 | 0.948 at epoch 1 (0.925–0.974) | 1.020 (0.992–1.055) | accepted at epoch 1 |

The first 72 optimizer steps at peak 1e-5 gave the strongest, seed-stable
improvement; later epochs drifted back to 0.975–0.985. No arm beat last-close
persistence significantly, so no forecast-useful model exists yet. Accepted jobs
are listed for manual selection only. Evidence:
`recipe-summary.json` in the maintainers' local 2026-10-25 audit report, which is not distributed.

A second batch used the constant schedule with a validation every 24 optimizer
steps (3 epochs of 72 steps). Best candidate per arm, same cohort and decoding;
the pretrained reference scored 1.074 against last-close here because larger
forecast chunks changed the sampling seeds:

| Arm | Change | Best step | Macro vs pretrained (CI95) | Same checkpoint vs last-close (CI95) |
|---|---|---:|---:|---:|
| F1 | constant peak 1e-5, full model | 72 | 0.957 (0.929–0.991) | 1.027 (0.996–1.064) |
| F2 | constant peak 5e-6 | 120 | 0.955 (0.930–0.985) | 1.025 (0.995–1.060) |
| F3 | constant peak 2e-6 | 216 | 0.961 (0.940–0.986) | 1.031 (1.003–1.065) |
| F4 | top 2 blocks trainable | 192 | 0.952 (0.925–0.985) | 1.022 (0.988–1.060) |
| F5 | LoRA rank 8, peak 1e-4 | 120 | 0.958 (0.934–0.987) | 1.029 (0.996–1.065) |

Every recipe converges to 0.95–0.96 against pretrained and 1.02–1.03 against
last-close. Post-hoc checks on the E1/E4 checkpoints (same cohort): averaging
paths beats taking their median in every configuration; 20 sampled paths instead
of 10 improve E1 to 0.949 (1.019 against last-close, CI95 0.990–1.053); a
weight soup of the two seeds gives 0.955, no gain over either checkpoint; and
shrinking the E1 forecast toward last-close with a weight chosen on the first
half of 2025 (0.2 on the model) scores 1.001 (CI95 0.996–1.006) against
last-close on the second half. For six-bar terminal-close point forecasts the
model's deviation from last-close therefore carries no exploitable signal in
MAE; the next lever is the target, not the recipe. Evidence:
`recipe-summary-f.json`, `decoding-soup-shrinkage.json` and
`literature-review.md` in the same directory.

## Target study (2026-10-25)

Same 2025 development cohort, horizons 6/24/48 bars, pretrained small and the
E4 fine-tune, each target scored against its own naive baseline with ISO-week
block bootstrap CI95. Direction: P(up) AUC 0.46–0.58 over 36 cells, no CI above
0.5; the Brier score is worse than the training-period up-rate in 33/36 cells.
Quantiles: with the model's own sampling distribution (T=1, top_p=1) the
q10/q50/q90 pinball loss is 1.12–1.54 times the unconditional historical return
quantiles and the nominal 80% interval covers 25–56% of outcomes; paper point
decoding (T=0.6, top_p=0.9) under-disperses path variance by 3–15x. Volatility
is the only target with signal: at T=1 the path variance ranks realized variance
at least as well as the best of trailing, lookback-scaled and EWMA estimators,
significantly better in 5/36 cells (M5 at 24/48 bars, M15/M30 at 6 bars) and
worse in 9/36 (mostly M1); QLIKE beats the EWMA baseline only on M5 at 24/48
bars (0.71–0.97). Tick-count volume as an input channel, aggregated from the
736,809,682 published ticks (7,972,764 M1 bars, exact match with the production
aggregator), does not help the pretrained model: paired MAE ratio against the
zero-sentinel arm has a median of 1.036 over 13 cells, two cells significantly
worse (M15 and H1 at 24 bars), none significantly better. For stop/target
placement the relevant benchmark is a conditional risk model: filtered
historical simulation on an EWMA volatility (train-fitted residual quantiles
times the current EWMA sigma). On the second half of 2025, with a dispersion
scale fitted on the first half, the best Kronos variant (zero drift, scaled
path std) ties that benchmark (pinball ratio 0.97–1.07 over 16 cells) and the
drift-including variants are 8–35% worse, so the trading layer uses the EWMA/FHS
risk model and treats Kronos as a research component until a change beats it.
Evidence: `target-study*.json`, `target-study-volcontrol*.json`,
`tick-volume-experiment.json`, `quantile-calibration.json` and
`target-study-summary.json` in the same directory.

## Trading-agent foundation (2026-10-25)

The trading-layer code measured in this section is not part of kronos-next;
the measurements are kept as a historical record. It held the first three
pieces of an XAUUSD trading agent;
none of them forecasts prices or trades live. `costs.py` fits a 168-bucket
hour-of-week spread profile on train minutes only and prices fills at ask/bid
with slippage and 21:00 UTC rollover swaps (Wednesday triple). On the published
tick generation, 2025 spread at the minute close is 0.580/0.777/1.204 USD
(p50/p90/p99 over 354,435 minutes); the hour-of-week profile beats a constant
median by only 0.003 USD MAE (CI95 excludes zero), and the adverse mid move 250
ms after a minute close is 0/0.10/0.38 USD (p50/p90/p99). Swap rates are
broker parameters, default zero, UNVERIFIED. `regime.py` computes causal
features (realized variance and its trailing percentile, OLS trend t-statistic,
EMA gap, range position, UTC session) and labels nine volatility × trend
regimes with train-fitted terciles. On 2025 H1 bars the regimes separate
volatility (forward six-bar realized variance high/low ratio 3.0, CI95
2.3–3.9; shuffled-label controls never reach the observed separation in 200
shuffles) and persist (83–94% same label next bar versus 2–20% shuffled) but do
not separate direction (up-minus-down mean log return CI95 spans zero).
`backtest.py` runs policies on closed decision bars with fills at the next M1
open, M1-resolved stops and targets (stop first on ties), time and trailing
stops, risk-fraction sizing, a UTC daily loss limit, walk-forward folds and a
causal random-entry control. Planted synthetic events reproduce PnL and costs
exactly. The 2025 H1 baseline with spread costs only: `always_flat` 0 USD; a
six-bar momentum policy with ±1 ATR brackets made 1,962 trades, −35.1% return,
costs 7.4% of gross; the 32-seed random-entry control has a median return of
−39.1% (P05–P95 −51.9% to −16.6%). Turnover, not forecast error, is the first
enemy: at H1 with one-ATR brackets each round trip costs about 5% of the risk
taken. Evidence and reproduction scripts are in the maintainers' local trading report, which is not distributed.

`features.py` and `evaluation.py` add the causal decision-bar features every
playbook reads (ATR, EWMA sigma, EMAs, previous-day and Asia-session anchors,
the regime columns) and a walk-forward harness: rolling yearly folds, regime
thresholds and playbook parameters fitted on the fit window only (`FitContext`
lets a playbook backtest at most a small candidate grid in-sample), the
32-seed causal random-entry control per fold, and a `trials` count so later
selection can be discounted. Orders carry an optional absolute `deadline`
because Dukascopy XAUUSD has no quotes during the daily 21:00–22:00 UTC
maintenance break (22:00–23:00 in winter), so a bar-count time stop can skip
past it.

Three explicit playbooks were evaluated
on H1 over 11 yearly folds (test years 2015–2025, five fit years each, spread
profile plus 0.10 USD slippage, zero swaps, four candidates per fold):

| Playbook | Pooled Sharpe | Control median | Folds above control | 2025 Sharpe / control | Trades per year | Cost fraction |
|---|---|---|---|---|---|---|
| Trend pullback (EMA pullback in trending regimes) | −0.73 | −0.60 | 5/11 | 0.86 / −0.10 | 27–141 | 6.4% |
| London breakout (Asia range, flat by 20:50 UTC) | −0.34 | −0.59 | 5/11 | −1.29 / −0.64 | 114 | 7.7% |
| Range reversion (deviation from EMA in flat regimes) | −1.53 | −0.71 | 2/11 | −1.41 / −0.47 | 86–136 | 11.2% |

None is supported: no playbook beats its own random-entry control in more than
half the folds, and the one encouraging 2025 number (trend pullback, 6/32
controls at or above it) sits on a development year with ten weaker years
behind it. These are the measured starting points for the next step, not
strategies. Evidence: the `playbooks/` directory of the same local report.

`engine.py` is the live-side counterpart of the batch pipeline: it ingests one
closed bar at a time, keeps O(window) state per feature (the trailing
volatility percentile keeps a sorted window), classifies the regime and
consults the policy only while flat. On the real 2025 H1 bars (5,876 rows,
warmed up on 2003–2024 in 3 s) every feature matches `decision_features`
within 1e-12 relative, regime labels match on 5,876/5,876 rows, the trend
pullback policy emits the same 524 orders as the batch prefix calls, and
`on_bar` takes 0.52 ms median / 1.24 ms p99 including the policy. One
Kronos-small forecast for a single origin (128-bar context, 6 steps, 10 paths)
costs 146 ms median on the RTX 4090 and 771 ms on CPU, so a model-in-the-loop
decision stays well inside an hourly bar but is not a tick-level primitive.

Whether the Kronos distribution adds anything on top of a playbook was
measured directly: pretrained Kronos-small paths were precomputed for all
91,389 H1 bars 2010–2025 (T=1, 10 paths, horizon 6) and attached to the
trend-pullback recipe with fixed parameters, one change per variant, every
threshold fitted on the fit window (evidence: the `kronos/` directory of the same local report):

| Variant | Pooled Sharpe | Trades | Folds better than base | Folds above own control |
|---|---|---|---|---|
| Base recipe (1.5 ATR stop, 2R, 24 bars) | −0.56 | 1,035 | — | 5/11 |
| Skip when Kronos variance / EWMA variance is high | −0.53 | 818 | 5/11 | 5/11 |
| Skip when that ratio is low | −0.52 | 850 | 5/11 | 5/11 |
| Require a path to reach the target before the stop | −0.66 | 426 | 6/11 | 3/11 |
| Stop sized by calibrated Kronos 6-bar sigma | −0.36 | 969 | 8/11 | 6/11 |
| Stop sized by EWMA 6-bar sigma (comparator) | −0.38 | 996 | 9/11 | 5/11 |

Volatility gates and the barrier probability do not help; sizing the stop by a
conditional volatility estimate does (median fold gain about +0.2 Sharpe), but
the cheap EWMA estimate delivers the same gain as Kronos (Kronos minus EWMA per
fold: 5/11 positive, median −0.11). The trading layer therefore keeps the
EWMA/FHS risk model; Kronos remains a research component until a change beats
that comparator on these folds.

## Historical v1 replay-capped study: no checkpoint accepted

Three full-weight Kronos-small runs used the same 2025 validation cohort and
identical measured pretrained baseline on one RTX 4090. All nine timeframes
remained enabled: batch 32, maximum lookback 128, horizon six, seed 17, training
quota 8,192 and replay cap one. The fixed forecast cohort contained 66 origins:
eight per timeframe except MN1, which had two; each origin sampled eight paths.
Training ended in 2024. Schema3 tuning did not use 2026 forecasts or metrics.
However, four historical schema1/2 jobs evaluated 2026 using 788, 799, 232 and
232 origins, respectively, and the dashboard displays those results. The 2026
partition is therefore not an unseen holdout.

| Run | Peak learning rate | Stop patience | Completed epochs | Optimizer steps | Best candidate macro score | Outcome |
|---|---:|---:|---:|---:|---:|---|
| A | 0.00004 | Off | 3 | 5,355 | 1.0541 | Rejected |
| B | 0.00001 | Off | 3 | 5,355 | 1.0281 | Rejected |
| C | 0.00001 | 1 epoch | 1 | 1,785 | 1.0281 | Early-stopped; rejected |

Baseline score is 1; lower is better. The first two runs changed only learning
rate. Run C retained B's three-epoch scheduler horizon and changed only patience.
The lower rate reduced the observed regression but did not pass the macro
improvement or per-timeframe guards. Early stopping avoided the remaining 3,570
updates without publishing an unqualified model. All three jobs ended normally
as rejected, with no selected checkpoint and no held-out report. The pretrained
baseline remains the default; the 5% guards were not relaxed to obtain a pass.
This single-seed development comparison does not establish generalization.

B and C had identical scheduler/RNG/cursor states and per-timeframe price metrics
at step 1,785, but their independently trained weights were not bitwise identical:
the largest absolute difference was 4.77e-7. The numerical cause was not isolated.
Exact state restoration must not be read as a guarantee of bitwise-identical
full-size CUDA execution.

## What the audit found

The 2026-10-25 audit compared untouched Kronos-small with last-close persistence
on the 2025 validation partition at horizon six observed bars, across 1,554
origins. Under the audited T=1.0/top_p=0.9/eight-path decoding, small had higher
terminal-close MAE on 9/9 timeframes:

| Timeframe | Origins | Small / persistence MAE |
|---|---:|---:|
| M1 | 256 | 1.106 |
| M5 | 256 | 1.080 |
| M15 | 256 | 1.047 |
| M30 | 256 | 1.096 |
| H1 | 256 | 1.114 |
| H4 | 212 | 1.127 |
| D1 | 52 | 1.305 |
| W1 | 8 | 1.469 |
| MN1 | 2 | 1.361 |

The descriptive equal-nine-timeframe macro ratio was 1.189 for small and 1.145
for base on the same 1,554 origins. These are not the v2 scored-timeframe macro
or results under v2 decoding. A larger checkpoint or more sampled paths does
not by itself establish accuracy. This was one seed per model on previously used
development data, not an unseen test or a trading-profit evaluation.

In 4,000 resampled comparisons per timeframe across M1–D1 (7 timeframes),
two disjoint eight-origin subsets of the same model's errors produced an
apparent >5% regression in 45.25–46.35% of comparisons. This diagnoses small-cohort
instability, not a measured false-rejection rate for identical models evaluated
on the same paired cohort. It motivates larger frozen cohorts and uncertainty
reporting rather than relaxing a point threshold to get a pass.

The sampler rotation bug is fixed in this change. The trainer still calls
`set_epoch_seed(epoch * EPOCH_SEED_STRIDE)`; `finetune_csv/multitimeframe.py`
now recovers the ordinal epoch from that stride for schema3 rotation and rejects
other values. Before the fix the raw multiple of 10,000 aliased width-two strata,
so 4,120/8,192 H4 window starts repeated across epochs in the audit. Historical
schema2 seeding is unchanged. This fixes coverage rotation, not demonstrated
forecast quality; the historical rejected runs above remain rejected.

## Local shared-model XAUUSD result: baseline retained

On 2026-10-25, one pretrained Kronos-small LoRA job completed all nine timeframes
on an RTX 4090: one epoch, batch 32, seed 17, 2,048 windows per timeframe,
maximum context 128 and horizon six observed bars. The tokenizer stayed frozen.
The worker paused at optimizer step 184 and resumed the same job to step 576,
even after the browser's new-job draft was changed. Independent CUDA regression
also matched uninterrupted/resumed weights, optimizer, scheduler, RNG and best
checkpoint. All nine private fit files contained zero held-out labels.

The source was the existing 7,982,920-row M1 generation, not a merge with ticks.
Training ended in 2024, validation in 2025, and testing used available 2026 bars
through 2026-10-23 21:00 UTC. Each model sampled eight paths per origin; the table
counts paired origins, not sampled paths. MAE is terminal-close error in USD per
troy ounce; horizons span different elapsed durations and are not pooled.

| Timeframe | Paired origins | Baseline MAE | Shared-model MAE | MAE change |
|---|---:|---:|---:|---:|
| M1 | 32 | 3.771 | 3.996 | +5.95% |
| M5 | 32 | 8.242 | 7.939 | -3.68% |
| M15 | 32 | 15.729 | 15.635 | -0.60% |
| M30 | 32 | 22.062 | 21.471 | -2.68% |
| H1 | 32 | 33.760 | 32.240 | -4.50% |
| H4 | 32 | 90.756 | 92.096 | +1.48% |
| D1 | 32 | 154.183 | 145.864 | -5.40% |
| W1 | 7 | 398.930 | 451.319 | +13.13% |
| MN1 | 1 | 829.858 | 887.397 | +6.93% |

Five timeframe samples improved and four worsened. W1/MN1 evidence is especially
sparse: training sampled 1,072/241 unique windows and replayed 976/1,807 windows
respectively. The previously consumed 2026 holdout is report-only, not a tuning
set or fresh generalization claim. The untouched baseline remains the default.

Combined checkpoint SHA-256:
`927fe8b1c76db0b2ea6aaee06a2e3b7309c848db31797b66313f21a6f933d6f3`.
Its single 9×512 timeframe embedding learned nonzero rows for all nine IDs.
All nine real dashboard forecasts returned HTTP 200 from that same loaded
checkpoint, including MN1's 12-bar context and real calendar-month targets.
Weights, market data and private evidence remain outside Git.

## Local XAUUSD result: baseline retained

On 2026-10-24, the managed workflow completed one pretrained Kronos-small LoRA
run on an RTX 4090: rank/alpha 8, one epoch, batch 32, context 128, horizon 6,
seed 17, and 3,178 optimizer steps. The frozen tokenizer was not retrained.
The 7,982,920-row M1 source yielded 112,465 eligible H1 bars: 101,858 training
bars through 2024, 5,877 validation bars in 2025, and 4,730 held-out bars in
2026. Missing/incomplete bins were excluded, not filled; horizons count eligible
bars rather than elapsed hours. The trainer input contained no 2026 labels.

A second run curated the complete tick generation into 112,209 eligible H1
bars: 101,538 training, 5,876 validation and 4,795 test bars, with the same UTC
year boundaries and unchanged preset hyperparameters. It paused after one CUDA
optimizer step, resumed exactly, and completed all 3,168 steps. Its trainer CSV
also contained no 2026 labels. This was source-path acceptance, not a parameter
search using the first run's holdout.

Each source has its own paired cohort: 788 M1-derived origins or 799 tick-derived
origins, with eight sampled paths per origin per model. Compare baseline versus
LoRA within a source, not scores across these different cohorts:

| Source / held-out metric | Untouched pretrained baseline | LoRA adaptation |
|---|---:|---:|
| M1-derived H1: MAE, USD per troy ounce | 32.1168 | 33.9411 |
| M1-derived H1: RMSE, USD per troy ounce | 48.0401 | 50.4843 |
| M1-derived H1: direction accuracy | 50.1269% | 50.7614% |
| Tick-derived H1: MAE, USD per troy ounce | 32.0158 | 34.0358 |
| Tick-derived H1: RMSE, USD per troy ounce | 47.2673 | 49.6195 |
| Tick-derived H1: direction accuracy | 49.3116% | 50.5632% |

LoRA MAE was **5.68% worse on M1-derived bars and 6.31% worse on tick-derived
bars**. The pretrained baseline remains the recommendation; trained models are
available only for explicit research selection. These single-seed results are
not calibrated and include no spread/cost or trading profitability claim.
Neither consumed holdout may become a tuning set.

Actual checks exercised pause/resume, a parent-only dashboard restart while
workers continued, paired evaluation, registered-checkpoint handoff, and a
400-context/120-target CUDA forecast. The latter was a separate integration
smoke, not the six-bar holdout evaluation. The offline suite passed 3,562 tests
(31 deselected, 54 visible warnings); the final Web UI boundary check passed
89 tests. Training/results views were exercised at 320, 375, and 1,440 px.
An intermittent cross-process receipt-cap failure found by CI was corrected by
removing unlocked bootstrap-marker writes. The regression fails before the
fix; ten four-writer process controls now produce exactly one saved receipt
and three capacity refusals each, without eviction.

A later PR run exposed an intermittent native Gloo shutdown abort in a CPU
mathematical control, consistent with the
[open upstream shutdown race](https://github.com/pytorch/pytorch/issues/179238).
These controls now use one native Gloo work queue and a final tensor-free
barrier, retaining two ranks and all gradient/weight comparisons. PyTorch 2.13
ignores `pg_options` for its built-in Gloo constructor, so the test-only backend
factory sets the native option explicitly. Nine targeted tests and eight
two-rank process jobs passed; runtime observation confirmed one Gloo worker per
rank. This does not enable CPU model training or claim a general PyTorch fix.
