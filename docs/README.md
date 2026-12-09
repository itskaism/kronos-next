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

## Fine-tuning

- [CSV fine-tuning](../finetune_csv/README.md) for your own bars, with exact
  resume and predictor LoRA.
- [Fine-tuning with Qlib](finetune-qlib.md): the upstream Chinese A-share
  demonstration with a top-K backtest.
- [GPU instances on Vast.ai](cloud-gpu-vast.md): rent with the official CLI,
  check CUDA execution, run a pinned checkout and export results before cleanup.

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

## Evidence and security

- [Checkpoint evidence](checkpoint-evidence.md): the pinned checkpoint and
  tokenizer manifest and its verifier.
- [Dependency security exceptions](security-exceptions.md): reviewed,
  time-bounded exceptions checked in CI.
