# Documentation

Start with the [project README](../README.md) for installation and a first
forecast.

## Using the model

- [Making forecasts](forecasting.md): `predict`, `forecast`, batching, seeds,
  provenance, timeframe-conditioned checkpoints and the KV cache.
- [Migrating from upstream Kronos](migrating-from-upstream.md): what stays the
  same and what behaves differently.
- [Loading checkpoints](loading-checkpoints.md): repository id or local
  folder, offline cache, mirrors, web UI pins and loading errors.
- [Time-embedding coverage](time-embedding-coverage.md): which hour, minute
  and weekday embedding rows of the released checkpoints look trained.
- [Optional ONNX inference](onnx.md): exporting a checkpoint and running it on
  CPU.
- [Package contract](package-contract.md): what the built wheel contains.
- [Web UI](../webui/README.md): the local browser interface.

For a first forecast in a running GPU session, use the [one-command GPU quick start](../README.md#run-a-forecast-on-a-cloud-gpu).

## Fine-tuning

- [CSV fine-tuning](../finetune_csv/README.md) for your own bars, with exact
  resume and predictor LoRA.
- [Fine-tuning with Qlib](finetune-qlib.md): the upstream Chinese A-share
  demonstration with a top-K backtest.
- [CUDA preflight and Vast.ai rentals](cloud-gpu-vast.md): check each visible
  GPU. The rental and cleanup steps still need a live Vast run.

## Data

- [Data and evaluation integrity](data-integrity.md): point-in-time checks,
  purged splits, paired evaluation and train-only calibration in `kronos_ops`.
- [Scoped residual calibration](scoped-calibration.md): empirical intervals
  per instrument, timeframe and horizon, with optional volatility scaling.
- [Dukascopy acquisition and import](data-dukascopy.md): the optional
  `kronos-dukascopy` connector.
- [QDM historical-data dashboard](data-qdm.md): the web UI workspace for an
  externally installed QuantDataManager.
- [Data taxonomy](data-taxonomy.md): asset classes, required metadata and the
  no-leakage rule.

## Research records

- [E4 non-OHLC signals protocol](research/e4-non-ohlc-signals.md): test dealer quotes and crypto market data against price-only risk forecasts and compare perpetual portfolios after funding and costs.

- [E3 scale-free intraday variance protocol](research/e3-intraday-rv-scale-free.md): compare a sequence forecast with statistical and neural baselines on familiar instruments, unseen instruments and held-out crypto.

- [E2 cross-market FX risk protocol](research/v2-fx-cross-market-risk.md): test whether peer currencies and lagged Brent improve daily variance forecasts on familiar and held-out currencies.

- [E1 frozen weekly representation audit](research/e1-representation-audit.md): compare Kronos before and after quantization and across transformer blocks on the P1 reference marks.

- [Causal regime-conditioned interval reliability](research/v2-regime-reliability.md): train-only volatility filtering paired with chronological conformal interval calibration, fallback/abstention and paired block-bootstrap scoring.

- [Multi-task and fusion ablation pilot](research/v2-multitask-fusion.md): `concat` stream fusion and matched-budget single-head vs multi-task ablations across return quantiles, variance and binary events.

- [Experimental V2 compute and precision benchmark](research/v2-compute-benchmark.md): synthetic FP32 vs BF16-encoder/FP32-head training-step latency, memory and replay benchmark.

- [Frozen V2 replay](research/v2-frozen-replay.md): retained candidate inference without labels and exact-cohort scoring.

- [Retained research candidate](research/v2-retained-weights.md): opt-in fixed-arm weight export and strict restoration.

- [Causal volatility regime](research/v2-regime-filter.md): train-only two-state baseline and forward filtering.

- [Corpus shard lineage](research/v2-corpus-lineage.md): byte identities and declared bronze/silver/gold lineage.

- [Matched representation ablation](research/v2-representation-ablation.md): three equal-capacity continuous/scalar/hybrid inputs.

- [Byte-pinned context inputs](research/v2-context-snapshot.md): bounded local snapshots and exact-byte protocol binding.

- [Direct interval reliability](research/v2-interval-reliability.md): separate chronological calibration, interval scores and research fallback.

- [Observed text baseline](research/v2-observed-text.md): deterministic text features with exact version and availability binding.

- [Joint return scenario baseline](research/v2-joint-scenarios.md): past-issued residual correlation and multivariate empirical scores.

- [Cross-market return-quantile pilot](research/v2-cross-market-training.md): shared cutoff, quota sampling, and held-out domain controls.

- [Experimental multi-context encoder](research/v2-context-fusion.md): masked fusion, shared/domain ablations and direct task heads.

- [Registered realized-variance pilot](research/v2-variance-runner.md): explicit intraday sessions, delivered labels and eight matched retrospective controls.

- [Experimental V2 research sequence](research/v2-sequence.md): staged implementation, evidence gates and a proposed real-data protocol.
- [Experimental direct variance residual head](research/v2-residual-pilot.md): continuous patches, missingness and a baseline-initialized multi-horizon head.
- [Observed news versions](research/observed-news.md): publication, delivery and feature clocks.
- [Shared realized-variance cohorts](research/variance-cohorts.md): delivery-aware windows and Log-HAR baselines.
- [As-of multi-resolution context](research/asof-context.md): completed-bar history alignment and observed masks.

Dated measurements by the maintainers. The evidence files they cite are local
and not distributed.

- [Verification scope, 2026-10-24 and 2026-10-25](research/2026-10-24-verification-scope.md)
- [Pretrained GPU training and evaluation, 2026-10-25](research/2026-10-25-pretrained-gpu-training.md):
  the persistence comparison, recipe experiments, target study, trading-layer
  baselines and two XAUUSD fine-tuning results.
- [Multi-timeframe XAUUSD research workflow](research/multi-timeframe-xauusd.md):
  the `kronos-research` study runner.
- [Model research decision](model-research-decision.md): the volatility
  benchmark against Log-HAR.

### Weekly policy-rate pilot

With the same two price archives as the [weekly-price pilot](#frozen-weekly-price-pilot),
run `python -m examples.weekly_macro --eurusd fx.csv --brent brent.csv`.
It tests technical-only, US policy-rate-only, and combined models against zero
return. Each fit uses only earlier completed targets. The [statement snapshot](../evidence/benchmarks/fomc-statements-2021-25.json)
lists the adopted ranges, source URLs and downloaded document hashes for the
40 meetings in 2021–25. It excludes the strategy review, not an unfavorable result.
No consensus, guidance or intraday delivery time is inferred.

To audit extraction, save the [Board calendar](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm)
as `index.html` and each linked statement in the snapshot (including the excluded
document) under its original filename in the same directory, then run
`python -m examples.fomc_statements DIRECTORY`. Later edits to the Board's pages
can change the hashes; the stored snapshot fixes this experiment's inputs.
Statement date plus eight calendar days at 00:00 UTC is a simulated delivery lag.
Today's archived pages are not proof of what a historical feed delivered.

### Frozen weekly-price pilot

[Pilot P1](https://github.com/itskaism/kronos-next/issues/65#issuecomment-7550852852)
compares technical features, frozen Small features and their combination against
a weekly random walk on EUR/USD and Brent. Each year is scored with a model fitted
only on past weekly labels. The inputs are daily reference marks aggregated to
weekly first/high/low/last, not tradable OHLC or point-in-time publication vintages.
There is no turnover, execution or return-on-capital estimate.

With the pinned Small/base-tokenizer pair in your local Hub cache, run from the
repository root:

```bash
curl -qfsS https://raw.githubusercontent.com/datasets/exchange-rates/187f9428eab77b2bd169663fe877a77205a65130/data/daily.csv -o fx.csv
curl -qfsS https://raw.githubusercontent.com/datasets/oil-prices/275c829f1d29d3dc5cad26a1b09eed8560c55107/data/brent-daily.csv -o brent.csv
HF_HUB_OFFLINE=1 python -m examples.frozen_pilot --eurusd fx.csv --brent brent.csv --device cuda --out p1.json
```

The script checks the input and checkpoint hashes before use. `--device cpu`
also supports inference. The local JSON contains all origins and trial arms,
fold boundaries, error and direction metrics, paired intervals, controls and
source hashes. The untrained random walk predicts no change, so its sign agrees
only with an unchanged mark. The test periods overlap previous research and
pretraining exposure is not known. Data: Federal Reserve H.10 and U.S. Energy
Information Administration spot prices, via the pinned Data Packages above.

In the [registered run](../evidence/benchmarks/frozen-weekly-p1.json), adding
frozen features increased mean error relative to both technical features alone
and the random walk on each instrument (156 weekly forecasts per instrument).
This candidate did not pass the registered criterion.

For an uncertainty baseline on the same archives, run
`python -m examples.weekly_distribution --eurusd fx.csv --brent brent.csv`.
It compares a point mass at zero return with the empirical returns of the
preceding 32 weekly closes. Results are grouped by instrument and target year:
CRPS, central 90% interval score, coverage and width. These are historical
reference marks, not verified delivery times, calibrated probabilities or trades.

For the multi-position cash-book diagnostic, run
`python -m examples.weekly_cash_book --eurusd fx.csv --brent brent.csv`.
It values two synthetic spot holdings plus cash and compares no trades with
three declared fee levels. `kronos_ops.cash_portfolio` replays already settled
fills, actual currency conversions, splits and signed cash flows. Quotes and
FX marks have separate observation and availability times; no rate is inferred.
Use unadjusted post-action marks and externally determined cash entitlements.
It does not simulate execution, short margin, derivative expiry or tax rules.

## Evidence and security

- [Checkpoint evidence](checkpoint-evidence.md): the pinned checkpoint and
  tokenizer manifest and its verifier.
- [Dependency security exceptions](security-exceptions.md): reviewed,
  time-bounded exceptions checked in CI.
