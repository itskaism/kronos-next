# Changelog

All notable changes to kronos-next are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

Entries are relative to upstream
[shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) at `67b630e`
(2026-04-13). "Upstream #N" refers to an issue or pull request in that
repository.

## [Unreleased]

### Added

- [E4 non-OHLC signals study](docs/research/e4-non-ohlc-signals.md) with offline replay, a joint test of variance forecasts and net perpetual returns, and an audit ledger.

- [E3 intraday variance study](docs/research/e3-intraday-rv-scale-free.md) with an offline replay command, scale-equivariance checks and separate audits for held-out instruments and crypto.

- [E2 cross-market FX risk experiment](docs/research/v2-fx-cross-market-risk.md) with 14 matched-budget neural arms, statistical baselines and a separate audit on held-out currencies.

- [E1 weekly representation audit](docs/research/e1-representation-audit.md) for Mini, Small and Base, with reconstruction diagnostics, train-only linear probes and paired comparisons against the quantized representation.

- Drop-in `NativeKronosPredictor` in `kronos_ops/native_engine.py` matching `KronosPredictor`'s `predict`, `predict_batch`, `forecast`, `forecast_batch`, `pin_checkpoint_identity`, and `unpin_checkpoint_identity` APIs over an evidence-enabled `NativeForecastEngine` (with `from_engine`, whole-second timezone preservation, and multi-series schema-v1 batching).

- Native CLI/Web/CI parity: `kronos-rs forecast`/`bench` now accept `--generator splitmix64|torch-multinomial` and `--chunk-size N`, `NativeWebPredictor.forecast` accepts validated `top_k`, `seed`, `use_cache`, and `generator` kwargs, `kronos-forecast` verifies checkpoint manifest SHA-256 hashes on `--backend native` and exposes `--device cpu|cuda` plus sampling/cache flags, and Rust CI gates `Kronos-mini` + `Kronos-Tokenizer-2k` CPU parity alongside `Kronos-small`.

- Native Rust forecast checks (`repair_report`, `agreement_report`) and receipt summary (`summarize_forecast`) in `kronos_engine::checks`, on `ForecastOutput`, and via `_kronos_native` PyO3 JSON bindings.

- Experimental causal volatility-regime-conditioned conformal interval calibration, four-arm fallback/abstention evaluation (`kronos_ops.regime_reliability`) and reproducible weekly reference-mark CLI (`examples/weekly_calibrated_intervals.py`).

- Experimental `"concat"` fusion mode in `MultiContextForecaster` and matched-budget single-head vs multi-task and fusion ablation pilot (`kronos_ops.context_multitask`) across return quantiles, variance QLIKE and binary event scores with paired moving-block bootstrap differences.

- Experimental V2 compute and precision benchmark (`scripts/bench_v2_compute.py`) profiling `ResidualVolatilityModel` and `MultiContextForecaster` under `fp32` vs `bf16_encoder_fp32_head` autocast with FP32 risk-head assertions and deterministic replay checks.

- Experimental label-free V2 candidate replay and frozen paired outcome scoring with declared feature schema binding.
- Optional predeclared neural research-arm weight retention with safetensors, exact identity and strict restore.

- Experimental causal two-state volatility regime baseline fitted on delivered training observations.

- Experimental corpus shard manifests with exact-byte verification, layer lineage and explicit availability declarations.

- Optional matched continuous/scalar-quantized/hybrid research ablation and per-channel representation diagnostics.

- Experimental byte-pinned local snapshot and protocol CLI for the cross-market return research pilot.

- Experimental chronological direct-quantile interval expansion, empirical interval scoring and explicit research fallback/abstention.

- Experimental deterministic observed-text baseline with version-bound text hashes and availability masks.

- Experimental shrunk residual-correlation joint return scenarios and empirical energy/variogram scores.

- Experimental fixed-budget cross-market return-quantile ablation with unique cohort quotas, explicit epoch draws and held-out domain evaluation.

- Experimental shared multi-stream encoder, masked numeric context, small domain adapters and direct marginal forecasting heads.

- Experimental exact-byte intraday realized-variance runner, with delivery-aware fixed-budget residual learning and eight matched candidate arms.

- Experimental continuous patch encoder and direct bounded variance residual head for research-only QLIKE experiments; existing checkpoint and inference paths are unchanged.
- Experimental observed-only news version and feature-availability join, including delayed extraction, corrections and retractions.
- Experimental common-origin realized-variance cohort with delivery-aware training boundaries and direct Log-HAR baselines.
- Experimental as-of multi-resolution context assembly with explicit delayed and missing feature masks.

- `scripts/gpu_preflight.py` checks the requested GPU count and verifies a CUDA matrix multiplication on every visible device. The accompanying Vast.ai rental guide has not been tested on a rented host ([#66](https://github.com/itskaism/kronos-next/issues/66)).
- `kronos-forecast` runs a real forecast on an existing NVIDIA GPU with no provider setup. Start with synthetic bars or supply your own CSV and forecast schedule.
- Score empirical forecast distributions in Rust against aligned observations. A [weekly benchmark](docs/README.md#frozen-weekly-price-pilot) reports the same CRPS and interval metrics for EUR/USD and Brent baselines.
- A predictor-based tokenizer audit reports per-channel reconstruction, clipping, repair rates and code usage using the same normalization as forecasting, with explicit data provenance and missing-channel declarations.
- Opt-in per-layer hidden states from native `decode_s1(..., output_hidden_states=True)` for feature extraction; the default returns the same pair of tensors and ONNX explicitly refuses the option (issue #2; reference: josephway/Kronos).
- Ordinary forecasts can stream checked path chunks and population moments without retaining previous chunks. Collection preallocates its final arrays; the output cap is opt-in and remains unbounded by default.
- Rust can stream bounded sample chunks from one loaded engine. The JSON client can collect them with reproducible chunk seeds and offsets.
- Native builds can reuse the application's torch 2.13.0 installation on CPU or CUDA; a second libtorch installation is no longer required.
- Optional ordinary-forecast stage profiling separates tokenization, initial prefill, subsequent decoding and detokenization in an additional instrumented run; uninstrumented latency samples and setup costs remain separate.
- Native predictors can prepare one validated history/token snapshot for repeated draws, reusing the first prefill when caching is enabled. Contexts reference unchanged caller-owned models without copying weights or adding global locks.
- A stdlib Rust process client runs independent forecast series in one native invocation and model load, with real-worker CI for batch results, optional channels, failures and cache transitions. Repeated calls reload checkpoints; this explicit offline interface does not replace `KronosPredictor`.

- Rust `forecast-json` accepts bounded batches of OHLC/OHLCV/OHLCVA series and returns raw/repaired paths and the existing mean with one model load. It reuses engine validation and imputation; allocation bounds use overflow-safe arithmetic.

- Rust `forecast --quantiles` exposes linearly interpolated pointwise empirical quantiles, computed on raw paths by default with an explicit repaired-path option and checked against NumPy golden paths.
- The Rust library can measure volatility, first barrier hits and favorable/adverse excursions separately on every raw or repaired forecast path.
- A weekly macro pilot compares US policy-rate and price features on EUR/USD and Brent, with a versioned statement snapshot and a declared delivery lag.
- Add paired moving-block bootstrap loss comparisons with shared chronological draws.
- Add probabilities, Monte Carlo standard errors and Wilson intervals for boolean path events.
- Document paired predictor-training ablations using existing configurations and ordinary run logs.

- Add aligned raw, reversal-surrogate and residual-forecast information coefficients for evaluation.
- A runnable weekly EUR/USD and Brent research pilot compares frozen features with technical features and the last observed price on the same forecast origins.

- Pool explicitly declared CSV instruments in both trainers with per-symbol windows, normalization and complete source identity checks.
- Both CSV trainers accept exact training-window quotas and replay caps per pooled instrument without changing the validation cohort.

- Share training DataLoader and sampler construction between the CSV and Qlib pipelines while preserving batch, seed and validation ownership rules.

- Reuse RNG initialization and duration formatting across training pipelines while retaining each pipeline's rank-seeding policy.
- A manual two-GPU benchmark compares tokenizer gradient accumulation with and without deferred synchronization, checking gradients and counting reductions before timing.

- Support Python 3.13 with a separately pinned NumPy/pandas pair; retain the 3.11/3.12 numerical stack and audit/test bounded ancillary dependency minimums alongside the exact lock.
- Export and consume local model/tokenizer state and configuration pairing declarations, including merged LoRA exports, without changing training resume identities.
- Optional ModelScope loader for released pairs, refusing config or safetensors bytes that differ from the pinned Hugging Face artifacts.

- Rust engine and the CLI `forecast`/`bench` commands support explicit canonical timeframe conditioning (`--timeframe`, `InferenceOptions`), including quantile output; `forecast-json` refuses `--timeframe` and conditioned checkpoints. Synthetic CPU/CUDA parity fixtures cover sampled and greedy forecasts, cache transitions and identity controls; required-CUDA mode fails instead of silently skipping unavailable GPU coverage.

- CSV fine-tuning on instruments other than XAUUSD (forex, crypto, futures, equities, ETFs) through an opt-in version-2 data contract backed by `InstrumentSpec`; quote, unit, calendar, roll/adjustment and missing-channel semantics must be declared. The XAUUSD contract is unchanged.
- Opt-in `s1_conditioning: teacher_forced` for predictor training in the CSV and Qlib trainers: S2 is conditioned on the true S1 token instead of a sampled one. The default `sampled` objective, validation and resume of earlier runs are unchanged; the policy is written to `training_options.json` beside exported weights.
- Opt-in `predictor_precision: bf16` for predictor training: CUDA autocast of the predictor forward pass and loss only, refused on devices without native BF16. The tokenizer, parameters, optimizer state and validation stay FP32; the default `fp32` is unchanged and bound into exact resume only when changed.
- Optional `adapter_targets` and `adapter_layers` choose which LoRA projections and which predictor transformer blocks are adapted; they are validated before the model is changed and recorded in adapter lineage. Leaving them out keeps the previous target set.
- Rust engine: the optional append-only KV cache of the Python engine (`use_cache`, `--use-cache`), checked against Python goldens including a case whose window slides past `max_context`.
- CI builds, audits and tests the Rust engine on a CPU-only libtorch and runs its parity tests against Python goldens written on the same runner.
- Opt-in residual calibration scoped by instrument, timeframe and horizon (`kronos_ops.scoped_calibration`), with explicit label/scale availability, one target per scoped origin, provenance checks, volatility-scaled residuals and empirical distribution scoring. Legacy calibration APIs remain unchanged.
- Immutable revision pins and separate evidence manifests for every advertised released checkpoint pair. Additional CI verification downloads and hashes the mini/2k and base/base-tokenizer artifacts before issuing integrity receipts; source observations distinguish small-file bytes from publisher-declared weight hashes.
- A stable `kronos_next` import facade aliases existing core classes without changing legacy imports or checkpoint identities. Wheel contents and isolated import smoke checks include the facade.
- The opt-in Python KV path also caches dependency-layer key/value projections, shares their first prefill across paths and discards them when the context slides. The cached projections round differently in the last bits, so a cached request can, rarely, sample a different token than before.

### Changed

- Training on CSV bars builds each dataset item from arrays made once, about 17 times faster in the maintainers' measurement; items and dataset identities are bit-identical, so earlier runs still resume.
- Rust engine: with `use_cache` the dependency layer's keys and values are cached as well, projected once for the history and then only for appended rows. In the maintainers' measurement the cached CPU forecast of the README benchmark request took about half the time over 60 bars, with no change on the GPU. Its S2 logits differ from Python's by up to 7e-6 (float rounding); the sampled tokens of every parity golden stay equal.
- Matplotlib and Pillow are explicit `plotting` extras instead of mandatory core dependencies; `--all-extras` retains the same locked development packages.

### Fixed

- `KronosPredictor` refuses model/tokenizer token-width mismatches at construction, before either module moves to a device.
- Rust builds remove upstream `zip` and its compression dependencies through a dependency-free archive-rejecting compatibility crate; the seven advisory exceptions are removed. `serde_json` is upgraded to 1.0.157 for RUSTSEC-2026-0649/0650. Engine safetensors loading is unchanged; tch NPZ and automatic libtorch archive extraction are unsupported.

- Chunked forecasting sizes requests from the history actually consumed by the predictor, capped at `max_context`. Older rows no longer reduce chunk capacity or cause false workspace/token-slot rejections. Corrected chunk partitions can change sampled paths for the same seed on long inputs.
- Rust CLI: CSV timestamps with impossible dates (February 30 rolled into March), nonzero fractional seconds (truncated) or a nonzero UTC offset (dropped) are now rejected with an error; a file must use one clock (naive, or UTC marked `Z`/`+00:00`), UTC output keeps its `Z`, and timestamp extension checks for overflow. Files with such timestamps that ran before now fail.
- The web UI now pins Kronos-mini, Kronos-base and Tokenizer-2k as well as the existing small/base-tokenizer pair, so advertised model loads no longer follow a moving default branch.

## [0.1.0] - 2026-12-06

### Added

- `KronosPredictor.forecast` and `forecast_batch` return a `ForecastResult` with raw and repaired sample paths, means, empirical quantiles and per-path volatility, first-touch and excursion statistics (upstream #5, #24, #125, #375).
- `seed` argument that gives each forecast request its own sampling stream (upstream #38).
- Opt-in KV cache for inference with `use_cache=True`; off by default (upstream #217, #230).
- Forecast metadata recording the effective seed, checkpoint and data hashes, normalisation and timestamps.
- Support for timeframe-conditioned checkpoints through the `timeframe` and `timeframes` arguments.
- ONNX export (`scripts/export_onnx.py`) and an optional ONNX CPU inference backend (`model/onnx_backend.py`).
- `docs/loading-checkpoints.md`: loading checkpoints from a local folder, from the Hugging Face cache offline and through a mirror, with each loading error explained (upstream #11, #17, #47, #62, #103, #113, #122, #123, #146, #164, #165, #180, #195, #240).
- The ONNX exporter accepts Hugging Face cache snapshot folders; links that leave the cache repository are still refused.
- Exact resume (`--resume-from`, `--checkpoint-interval`, `--stop-after-step`), selected-best export recovery and predictor LoRA for the Qlib and CSV trainers.
- Evaluation and data-integrity helpers in `kronos_ops`: point-in-time checks, purged splits, paired evaluation, train-only calibration and recoverable evaluation cohorts.
- Optional `kronos-dukascopy` connector and the `kronos-research` multi-timeframe study runner.
- Web UI workspaces for QDM historical data, managed GPU fine-tuning, forecast receipts and read-only research reports.
- Contributing guide, code of conduct, security policy, issue forms, pull request template, `CITATION.cff`, a documentation index and a migration guide from upstream.
- `docs/time-embedding-coverage.md`: which hour, minute and weekday embedding rows of Kronos-small and Kronos-base look trained (first reported in the fork hexonal/Kronos).
- The kronos-next mark, a letter K built from price bars, with a small-size cut, one-colour versions, README hero images, a social preview card and usage notes in `assets/brand/`.
- `kronos_ops.forecast_chunks.forecast_in_chunks` draws any number of sample paths for one series in several calls under the request bounds; chunk seeds derive from the request seed and are recorded (ideas from the forks zhizhixia/Kronos-Decision and posbright/Kronos). `python -m examples.prediction_example --samples 100` uses it.
- `kronos_ops.forecast_checks`: a repair report (sampled bars that were not valid candles, by reason, and prices at or below zero) and an agreement report with a `degenerate` flag; the web UI records both with each forecast (motivated by the fork Chen1303005809/Kronos).
- Gzip storage for QDM ticks with an unchanged canonical identity, and a verified migration command for existing stores.
- The web UI preselects the accelerator the machine has: CUDA, then MPS, then CPU (upstream #384).
- A Rust inference engine in `rust/`: the `kronos-engine` crate on libtorch through `tch` and the `kronos-rs` command, reproducing `KronosPredictor.forecast` for one series on the pinned checkpoints, with a parity harness against the Python engine. It is not built in CI yet.
- `scripts/bench_forecast.py`: a forecast latency benchmark that runs offline on cached checkpoints or with randomly initialised models.

### Changed

- The distribution is named `kronos-next`; the import packages `model`, `kronos_ops` and `finetune_csv` are unchanged.
- `predict` and `predict_batch` average the sample paths after repairing each one, so the returned high and low enclose open and close and volume is not negative (upstream #130).
- A history longer than `max_context` is cut to its last `max_context` rows before normalisation and tokenisation, so rows the model never sees no longer move the forecast (upstream #229).
- The shipped CSV fine-tuning default `lookback_window` is 463, down from 512, so that `lookback_window + predict_window + 1` fits the 512-bar context.
- Both tokenizer trainers pass the configured AdamW betas (0.9 and 0.95 by default) instead of PyTorch's defaults. This changes tokenizer retraining (documented in the fork ian-p-johnson/rusty_kronos).
- Fine-tuning entry points require CUDA and fail instead of falling back to CPU.
- The single-file CSV trainer gives validation and test windows up to `lookback_window` rows from before the split boundary as context; those rows are excluded from the loss. Validation numbers are not comparable with earlier runs, and a run started before this change cannot be resumed after it. The dataset argument `boundary_context=False` keeps the old split (idea from the fork UnicornLee/Kronos).
- Checkpoints are loaded with `strict=True` at every call site, so a checkpoint that does not fit the model class fails to load.
- Breaking: Qlib dataset and prediction files are data-only NumPy `.npz` archives instead of pickle; old `.pkl` files are refused, and the opt-in `python -m finetune.convert_legacy_dataset` converts files you created yourself (upstream #216, #377).
- Tokenizer gradient accumulation under DDP all-reduces once per optimizer step instead of once per micro-batch (idea from the fork ian-p-johnson/rusty_kronos).
- Cached decoding is faster with bit-identical results: rotary tables are built once per length range instead of every step, and a single decoding query skips the all-visible attention mask. In the maintainers' measurement a Kronos-small forecast with `use_cache=True` went from 1.82 s to 1.18 s on an RTX 4090 and from 6.08 s to 4.54 s on six CPU threads.
- Multi-GPU process groups are created with a two-hour collective timeout instead of PyTorch's ten minutes for NCCL; `KRONOS_DDP_TIMEOUT_MINUTES` sets another value.
- `webui/start.sh` no longer installs packages; it names the install command and stops.
- The stock-specific AKShare, stock GUI and stock backtest scripts are removed; `examples/` holds local XAUUSD examples.
- The README is rewritten for new users; the maintainers' research records and detailed references moved to `docs/`.
- Documentation is maintained in English only; the Chinese translation of the CSV fine-tuning guide (`finetune_csv/README_CN.md`) is removed.

### Fixed

- Inference runs in eval mode and restores each submodule's previous mode afterwards (upstream #415, #55).
- Top-k and top-p both apply when both are set, `None` disables a filter, and filtering no longer modifies the caller's logits (upstream #262, #431, #351, #238, #244).
- Dependency-layer cross-attention is causal in eval mode as well as training mode (upstream #199).
- A single query in `decode_s2` takes the rotary positions of the key suffix (upstream #423).
- `key_padding_mask` is converted to the allow-mask that scaled dot-product attention expects (upstream #427).
- The BSQ quantizer computes token indices before scaling, returns the right number of gradients and defines `avg_prob` on every path (upstream #295).
- The rotary cos/sin cache is rebuilt after the model moves to another device (upstream #410).
- CSV fine-tuning normalises each window with lookback statistics only, so targets no longer leak into the inputs (upstream #84, #227, #228).
- The Qlib backtest signal uses de-normalised returns over the forecast horizon (upstream #28, #85).
- Malformed forecast requests raise `ValueError` before inference (upstream #31, #153).
- An existing `amount` column is kept when `volume` is missing (upstream #229).
- `comet_ml` is imported only when Comet logging is enabled (upstream #390).
- A checkpoint whose `config.json` is not found (a folder without it, a Hub id that was never downloaded, the other class's checkpoint) raises `FileNotFoundError` naming it, instead of "missing 16 required positional arguments" (upstream #11, #17, #47, #62, #103, #113, #122, #123, #146, #164, #165, #180, #195, #240).
- `calc_time_stamps` accepts a `DatetimeIndex` (upstream #412, #431).
- Importing `model.kronos` no longer appends `"../"` to `sys.path` (upstream #245).
- Qlib preprocessing takes one instrument at a time instead of building a dense matrix of the whole universe (upstream #161, #361).
- The Qlib backtest raises a clear error when the test split holds no complete window (upstream #107, #158).
- The CSV trainer's automatic tokenizer path follows `base_save_path` and `tokenizer_save_name` (upstream #413).
- CSV configs are refused when `lookback_window + predict_window + 1` exceeds `max_context` (following the fork meshkini/Kronos, upstream #358).
- "Total Training Time" counts from the start of training (upstream #402), and the model-size label no longer prints `1000.0K` (upstream #430).
- A failed multi-GPU sequential run exits instead of waiting at a barrier (reported in the fork promax-mafker/Kronos).
- Web UI future bars skip weekdays and times of day at which the loaded series never trades (upstream #80, #342).
- The rotary cache hands each caller the table of its own length, so concurrent forecasts of different lengths no longer read each other's table (reported in the forks mybasket-jack/Kronos and kisalayk-source/Kronos).
- A predictor and a tokenizer with different token widths, or a released pair that does not belong together (for example Kronos-small with Tokenizer-2k), are refused where they are loaded.
- A `--config` save location reaches the derived Qlib checkpoint paths (upstream #225).
- The Qlib tokenizer trainer logs the batch that one optimizer step sees.
- The web UI passes at most `max_context` context rows to the model and says so (upstream #229), never shows a forecast under another dataset, and announces its busy state to screen readers.
- The web UI launcher exits with status 1 when it cannot start.

### Security

- The web UI binds to `127.0.0.1` with Flask debug mode off, enables CORS only for configured origins and keeps file access inside its data directory (upstream #378). It still has no authentication.
- Exact-resume state and ONNX export load PyTorch state with `weights_only=True`.
- filelock is raised from 4.2.4 to 4.3.0, which clears the 30 advisories published on 2026-12-04.
- The web UI loads Kronos-small and Tokenizer-base at the full Hub revisions recorded in `evidence/checkpoint-manifest.json` (idea from the fork Avantageux/Kronos).
