# Model Research Decision

Status: active research decision, not promotion authorization

Decision date: 2026-08-08

This document is the canonical home for the current model and target decision
made from the August 2026 Kronos audit. It owns four questions:

1. whether the tested zero-shot Kronos configurations may be treated as default
   forecasting models;
2. which baselines are mandatory for price-level and volatility research;
3. how probabilistic paths must be aggregated for each target; and
4. what evidence is required to reopen the decision.

It complements [`checkpoint-evidence.md`](./checkpoint-evidence.md). In
particular, this is a research decision record, not a checkpoint promotion,
redistribution clearance, leakage claim, profitability claim, or trading
authorization.

## Decision

1. **Keep Kronos as a research candidate and integration target,
   not as the default forecaster.** The pretrained model loads, executes on CUDA,
   produces finite forecasts, and reacts to temporal input. Those facts prove
   integration, not forecast skill.
2. **Do not promote the tested zero-shot Kronos-small configurations for daily
   FX point forecasting or crypto volatility forecasting.** Both evaluated
   configurations lose to the required simple baselines. The scope is exactly
   the configurations and data described below; it is not a universal claim
   against a fine-tuned model, a larger checkpoint, different data, or a
   different target.
3. **Use persistence / random walk as the mandatory price-level point-forecast
   baseline.** A price-level result that omits it is incomplete. A directional
   claim additionally needs an explicit sign/hit-rate metric; MAE alone does not
   measure direction.
4. **Use Log-HAR as the mandatory volatility baseline.** QLIKE is the primary
   ranking loss and MSE is secondary. Model Confidence Set and a HAC-aware
   Diebold-Mariano comparison are required for comparative claims.
5. **Do not derive volatility from an averaged price path.** For point forecasts,
   aggregating probabilistic paths can reduce decoder variance. For volatility,
   compute dispersion across paths or realized variance within each path first,
   then aggregate those volatility estimates. Averaging paths first smooths the
   process and biases risk downward.
6. **Do not spend another evaluation budget on the same zero-shot hypothesis.**
   The next admissible model hypothesis is a pre-registered fine-tuning or
   frozen-representation experiment against the same mandatory baselines.
   Merely selecting another seed, one favorable window, or a new decoder sample
   does not reopen this decision.

## What was established before testing skill

Kronos-small and its tokenizer were loaded from the pinned checkpoint revisions
and executed on CUDA. The model has 24,741,376 parameters and the tokenizer has
3,958,042 parameters. A temporal-shuffle control changed the forecast, which
shows that the model consumes temporal input rather than returning a fixed
constant.

The checkpoint parity gate passed under both `torch==2.11.0` and
`torch==2.13.0` (4/4 pinned tests in each arm). This establishes parity for the
four pinned fixtures at the repository's recorded tolerance; it does not prove
bit-identical behavior for every stochastic path or rerun the full volatility
benchmark. It also does not change the authorization state
in [`checkpoint-evidence.md`](./checkpoint-evidence.md):
`research_use_only=true`, `checkpoint_promotion_authorized=false`,
`redistribution_authorized=false`, and `no_leakage_claim=false`.

## Price-level point-forecast diagnostic

### Design

- Instrument set: EUR/USD, EUR/GBP, EUR/JPY, and EUR/CHF daily rates.
- Data source: 2,965 Frankfurter / ECB close-rate observations, 2014-12-31
  through 2026-07-31.
- Evaluation: 24 windows per pair, 96 total; 200-observation context; five-day
  horizon; Kronos-small; seed 0; one decoder sample per origin.
- Required controls: last-value persistence and a 20-day drift baseline.
- Loss: MAE within each pair/window, plus a scale-free model-to-persistence
  ratio and a Wilson interval for the per-window win rate.

### Result

Kronos beat persistence in 24/96 windows (25.0%), with a nominal Wilson 95%
interval [17.4%, 34.5%]. The interval calculation treats pair/window rows as
independent; shared dates and a common EUR base create cross-pair dependence,
so it is descriptive rather than a clustered significance result. Mean
model-to-persistence MAE ratios were above one for every pair: 2.026 (EUR/CHF),
2.105 (EUR/GBP),
2.382 (EUR/JPY), and 2.131 (EUR/USD). A pooled raw-MAE ratio of 1.801 was also
observed, but it is not the primary cross-pair statistic because raw price units
give the JPY series disproportionate weight.

One earlier single-window observation favored Kronos at 0.886 times the
persistence MAE. Expanding to 96 windows reversed that result. The single window
therefore carries no decision weight.

### Scope limit

This is a negative integration diagnostic, not a full FX benchmark. The source
has reliable closes but no full OHLCV bars, so the probe supplied a narrow
synthetic high/low envelope and constant volume/amount. It also used one seed,
one checkpoint size, one horizon, and one decoder sample. There was no
transaction-cost model, Model Confidence Set, purged cross-validation, or
fine-tuning. The decision is consequently: **the tested zero-shot setup is not
eligible for promotion and every future price-level test must beat persistence**.
The evidence does not generalize to all Kronos checkpoints, targets, or
fine-tuned configurations.

## Volatility experiment

### Data and design

The original plan used daily FX OHLC. It was rejected after integrity checks:
Yahoo FX opens were stale relative to closes, 2.04% to 5.78% of closes fell
outside reported high/low ranges depending on the pair, and the Garman-Klass
proxy had near-zero correlation with squared returns for most pairs.
Frankfurter / ECB closes were internally consistent but could not supply valid
OHLCV. Degenerate bars were not accepted as promotion evidence.

The experiment therefore used Binance spot BTCUSDT and ETHUSDT:

- 3,119 daily observations per symbol, 2018-01-02 through 2026-07-31;
- daily OHLCV as model input;
- realized variance from 288 five-minute returns per day as the primary target;
- horizons 1, 5, and 22 days;
- two Kronos estimators: cross-path dispersion and mean within-path realized
  variance;
- 999 out-of-sample origins per symbol/horizon cell, 2021-01-18 through
  2026-07-09; Log-HAR was refit at every origin while the pretrained Kronos
  checkpoint remained frozen and was re-evaluated on each origin;
- Log-HAR OLS/WLS, EWMA(0.94), MA(22), random-walk volatility, and constant
  forecasts as real baselines;
- QLIKE primary, MSE secondary, block-bootstrap MCS at 90% with B=2,000, and
  Diebold-Mariano tests with Newey-West HAC correction.

In this historical experiment, Kronos price paths were obtained separately
rather than through the then-public `predict(sample_count=S)` point-forecast
result, which averaged the S price paths before returning them.
In a measured control, standard deviation of log
price changes fell from 0.0320 at S=1 to 0.0080 at S=30 while historical input
volatility was 0.0354. Computing volatility after that average would understate
risk by about 4.4 times in this case. The experiment instead used 40 raw paths
per origin and derived volatility before aggregation.

Current API note (2026-12-06): `KronosPredictor.forecast` returns
`ForecastResult` with individual sampled paths; `model/kronos.py` preserves
those paths through generation and denormalization. `KronosPredictor.predict`
returns their repaired mean as a DataFrame, as upstream Kronos does, so
pathwise risk statistics must use `forecast`, not `predict`.
The historical measurement and negative research decision above are unchanged;
availability of paths is not evidence of calibrated volatility.

### Result

Across two symbols, three horizons, and two Kronos volatility estimators:

- Kronos lost to Log-HAR on QLIKE in 12/12 cells.
- Raw Kronos/Log-HAR QLIKE ratios ranged from 2.04 to 19.25.
- A Kronos estimator entered the realistic (no-oracle) MCS-90% in 0/12 cells.
- Per-window Kronos win rates ranged from 17.3% to 44.0%; nominal Wilson
  intervals excluded 50%, but those intervals ignore serial dependence and are
  descriptive only. The dependence-aware MCS/DM results carry the inference.
- An oracle positive control was best in every cell, and Log-HAR beat the
  constant negative control in every cell. Some Kronos variants did not beat
  the constant, which is evidence that the harness did not assume every
  candidate was useful.

The forecasts were not rank-independent of the target: Spearman correlation
between log Kronos forecast and log realized volatility was positive in all 12
cells, ranging from 0.009 to 0.486. This is descriptive association, not by
itself evidence of incremental information. Expanding-window Mincer-Zarnowitz
calibration reduced Kronos QLIKE substantially, but calibrated
Kronos/Log-HAR ratios remained 1.19 to 1.68 in every cell. Adding Kronos to HAR
did not significantly improve on HAR alone (HAC DM p-values 0.148 to 0.905
across the 12 comparisons).

The precise conclusion is: **the tested zero-shot Kronos configurations show
some volatility-related rank association, but no incremental predictive value
over Log-HAR was detected in these BTC/ETH cells.** Failure to reject the
HAR-plus-Kronos null is not proof that incremental value is mathematically
absent; combined with uniformly worse QLIKE and MCS exclusion, it is sufficient
to reject promotion of the tested setup. The negative promotion result survived
a secondary evaluation against noisy daily squared returns: Kronos entered the
MCS-90% in 0/12 cells there as well.

### Harness controls

The evaluation library passed 14 synthetic self-tests before the real result
was accepted. They included:

- QLIKE minimized at the true variance;
- approximately 6.8% empirical DM rejection under a nominal 5% null and 100%
  power in the chosen alternative simulation;
- MCS removal of a dominated model while retaining equivalent models;
- recovery of a persistent HAR data-generating process; and
- a no-look-ahead harness control where multiplying all observations after the
  forecast origin by 100 left the HAR forecast unchanged.

These controls show that the harness can distinguish an oracle, a useful
baseline, an equivalent model, and a dominated candidate. The no-look-ahead
control checks the HAR implementation only; it does not establish checkpoint
corpus leakage clearance, which remains ungranted. The controls do not convert
this exploratory audit into promotion evidence.

### Scope limit

The volatility result covers one asset family (crypto), two symbols, one seed,
Kronos-small, zero-shot inference, and origins sampled every two days. Horizons
5 and 22 overlap; HAC and block bootstrap address the dependence but do not add
new independent observations. Realized five-minute variance is a much better
proxy than one daily squared return, but it remains a proxy. No conclusion is
made about a fine-tuned model, a larger checkpoint, another asset class, or a
materially different representation objective.

## Architecture consequences

- Kronos remains a research substrate. A working pretrained model is valuable
  even when a simple baseline beats its zero-shot forecasts.
- Log-HAR is the mandatory volatility benchmark baseline, not a temporary
  placeholder or ground truth.
- Persistence / random walk is the mandatory price-level point-forecast
  benchmark baseline, not ground truth.
- Zero-shot Kronos is not a default forecaster on the present evidence and must
  not be described as promotion-ready.
- Fine-tuning, frozen-representation features, or another checkpoint may be
  tested only as a new hypothesis, not as a reinterpretation of these negative
  results.

## Reopening criteria

A proposal may reopen the model decision only when it pre-registers and records:

1. a materially different hypothesis (for example, fine-tuning or frozen
   representation features), configuration, seeds, and trial count;
2. point-in-time data with valid OHLCV/range invariants and an explicit target
   construction; no synthetic bars used as promotion evidence;
3. at least two asset classes;
4. persistence for price-level work, an explicit sign metric for directional
   claims, and Log-HAR OLS/WLS for volatility;
5. QLIKE as the primary volatility loss, MSE as secondary, uncertainty,
   MCS/DM, and an incremental-value test over HAR;
6. per-path volatility construction before aggregation;
7. leakage, oracle, dominated-model, and mutation controls that can falsify the
   result;
8. recorded data, split, config, code, artifact, and trial-ledger hashes; and
9. the independent legal, corpus, redistribution, and leakage reviews required
   by [`checkpoint-evidence.md`](./checkpoint-evidence.md).

An external fine-tuning script, benchmark, report, or model claim does not
reopen this decision until the candidate also satisfies every criterion above
with clean, exact-head evidence.

A lucky window, one selected seed, a result without the mandatory baseline, or
an improvement that disappears after multiple-testing adjustment does not meet
this gate.

## Evidence provenance and limitations

The underlying market data, checkpoints, raw paths, and reports remain
untracked research artifacts and are not redistributed by this repository. The
following SHA-256 values identify the local audit artifacts from which this
decision was transcribed; hashes identify bytes but do not make an external
artifact durable or promotable:

| Artifact | SHA-256 |
| --- | --- |
| volatility report | `277238d32f92615a2ce371e46382016d94211ae50cd01bcfc7cb4bfe694bba46` |
| volatility result matrix | `900d45846055a19b3e9561c6ad9768a2b6acba46bfb841b4fef990e43ee143b7` |
| rolling calibration/encompassing results | `a861e1d033f8cece5f6ce80d6e60f9711e468b56c3ff1886cc2cb3176e58acef` |
| crypto data integrity report | `9027f7b1c45279a4c7bd079cefce07418c4b0c14361fac605497292f436a0996` |
| rejected FX data audit | `af987277d7c7b7d768100075c21dca59d7c7c686f211bab878f081155b90ec64` |
| raw-path API benchmark | `daf74eb235a0583ed1f25053849c60c46d2f512fe36a91a1d0ffd381e96993f9` |
| volatility harness self-test | `c382b7be0b8dabf6174913c0f32d48d2e1ce5b6ee35208129097eb77eeb18a70` |
| volatility evaluation library | `08d49b3b8dbd6fb172a8f06dfe6c91d0cf19be700ffbbde57e3579bfa02a5a19` |
| volatility analysis script | `277625a7859b485893a82985d1c62dc01fbbee2fd832607ef5fb1eae2ed93906` |
| volatility report generator | `27b1373a9113f36e0179fb3132d5f4aec902e75deb1d5b4fea2a7e581c519fb8` |
| price-level persistence probe | `35b09af222c91a2b278ad6e53f8cb0dc1b18ba66edb3dcee2954c61c8734e293` |

The price-level probe and volatility paths were produced in an audit worktree
that also contained unrelated uncommitted checkpoint-evidence edits. The
`model/` inference code itself was unchanged, and pinned checkpoint parity was
later reproduced from a clean committed worktree. This provenance limitation
is one reason the results are architecture decisions and research exclusions,
not reproducible result bundles.
