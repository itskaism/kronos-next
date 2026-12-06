# Kronos Web UI

Web user interface for Kronos financial prediction model, providing intuitive graphical operation interface.

## Features

- **Multi-format data support**: Supports CSV, Feather and other financial data formats
- **Forecast modes**: Latest forecasts after the final observed bar; historical compares a past window with observed targets
- **Real model prediction**: Integrated real Kronos model, supports multiple model sizes
- **Sampling controls**: Adjustable temperature, nucleus sampling and sample count, without an accuracy guarantee
- **Multi-device support**: Supports CPU, CUDA, MPS and other computing devices
- **Comparison analysis**: Detailed comparison between prediction results and actual data
- **K-line chart display**: Professional financial K-line chart display

## Quick start

### Method 1: Start with Python script
```bash
cd webui
python run.py
```

### Method 2: Start with Shell script
```bash
cd webui
chmod +x start.sh
./start.sh
```

`start.sh` checks the dependencies and installs nothing; like `run.py`, it stops
with an error status when one is missing or the server cannot start. Install
`webui/requirements.txt` into the environment you chose.

### Method 3: Start Flask application directly
```bash
cd webui
python app.py
```

After successful startup, visit http://127.0.0.1:7070

By default the server binds to `127.0.0.1` with Flask debug mode disabled. To expose it on a trusted network, set `KRONOS_WEBUI_HOST=0.0.0.0` explicitly. Do not expose this demo UI to the public internet without adding authentication, rate limiting, and stricter deployment controls.

## QDM historical-data management

Open `/data` to manage XAUUSD M1 bars and real bid/ask ticks. This integration requires Linux/WSL and
your own legitimately activated QuantDataManager installation. Activate or renew
QDM through its official application first; the dashboard neither supplies a
license nor bypasses activation. QDM, its credentials, and acquired market data
remain outside this repository and its MIT licensing scope.

Set these server-side variables before starting `app.py`:

| Variable | Meaning |
|---|---|
| `KRONOS_QDM_RUNTIME` | Required absolute path to the activated QDM installation containing `qdmcli` |
| `KRONOS_QDM_TICK_RUNTIME` | Separate activated runtime with XAUUSD registered as native `TICK`; database, settings, history and temporary storage must not alias the primary runtime |
| `KRONOS_QDM_STATE_DIR` | Required private, durable directory for managed job state |
| `KRONOS_DATA_DIR` | Dataset root; use an external directory with room for full-history snapshots instead of the default repository `data` directory |
| `KRONOS_QDM_PARALLELISM` | Optional default per native download pool; default `4`, accepted range `1`–`10` |

No activation codes, arbitrary commands, or server paths are accepted from the
browser. Native CLI children run without inherited X11/Wayland display variables;
official GUI activation remains a separate operation. An unconfigured or busy
runtime is shown explicitly and cannot start a managed job.

- **Update and publish** invokes QDM's native update, then exports, validates, and
  publishes. Updates request provider-available history; there is no invented
  date-bounded acquisition guarantee.
- **Publish cached history** exports and publishes bars already present in QDM;
  it does not acquire new bars.
- **Cancel job** stops only the managed process group. Before commit, the previous
  published dataset remains selected; cancellation arriving after commit reports
  completion. Interrupted-state recovery warns when publication may have finished.
- **Refresh status** reconnects after a request failure. Active polling is
  single-flight, pauses in hidden tabs, and stops at terminal states.
- **Use in forecast** selects the exact published file ID and loads its metadata.
  It does not load a model, start prediction or training, or place an order.
- **Acquire full tick history** requires explicit acknowledgement in the dashboard.
  It requests all provider-available ticks, not a date-bounded download. Export
  date filters are not acquisition bounds. Cached tick publication needs no new download.
- **Prepare bars in Training** selects the exact tick generation in `/training`;
  raw tick files are not selectable as OHLC forecast inputs.

Only one native job can own the primary/tick runtime pair at a time. Detached workers and durable job
receipts let the browser reconnect without cancelling work. Parent-only server restarts
preserve workers; a supervisor stop that kills the whole process tree does not. External QDM activity
is not terminated. Keep runtime, state, and data directories private to the trusted
server account. Same-origin checks and bounded strict JSON protect mutations;
they are not authentication and do not make this a public service.

| Endpoint | Contract |
|---|---|
| `GET /api/qdm/status` | Configuration, ownership, active/latest job, M1 `dataset` and separate `tick_dataset`; corrupt publication is an explicit recoverable dataset error |
| `POST /api/qdm/jobs` | JSON `{"action":"download","symbol":"XAUUSD","parallelism":4,"timeframe":"M1"}`; timeframe `"tick"` selects the isolated runtime, `"publish"` selects cached history; returns `202` and the job ID |
| `GET /api/qdm/jobs/<id>` | Read a specific durable receipt rather than relying on the mutable latest-job pointer |
| `POST /api/qdm/jobs/<id>/cancel` | Same-origin JSON `{}`; cancel only an owned job |
| `GET /api/qdm/ticks?limit=20` | Bounded real-tick preview; limit `1`–`100`, no acquisition side effect |

Native exit status alone is insufficient: acquisition needs its completion
marker, and publication checks the exported row count against QDM metadata.
The complete stream must have ordered, unique UTC minute timestamps, finite
positive OHLC with valid price bounds, and valid raw volume. A failed validation
cannot replace the current generation.

Each immutable generation retains the raw export, canonical UTC OHLC CSV, source
and canonical hashes, and a sparse SQLite index. Source volume has an unknown
unit and is therefore omitted from canonical input, not passed off as measured
trade volume. The predictor's existing missing-feature imputation remains explicit
in forecast metadata. Gaps are preserved, not filled; price-side identity and
full-calendar completeness are not established for the entire historical series.
Publication does not establish training eligibility.

An atomic manifest selects the current generation. Only its canonical CSV is
selectable; raw exports, staging files, and archived generations are not exposed
through file selection. Metadata reads and bounded forecast windows use the index
instead of rereading millions of rows. Identical raw bytes reuse the verified
generation while still checking native row-count completeness. Changed raw volume
requires a new generation even when canonical OHLC is unchanged.

Tick publication stores native canonical `timestamps,bid,ask` bytes in deterministic
`XAUUSD-tick.csv.gz` (gzip level 6, one member, zero mtime, no filename header).
The decompressed bytes retain the original source/canonical SHA-256; `storage_sha256`
identifies the compressed artifact separately, and `bytes` reports its disk size
(`canonical_bytes` reports the uncompressed size). Storage digests are checked on
first access per immutable file identity; subsequent reads still check file identity.
Old uncompressed generations remain readable. Streaming iteration preserves exact
timestamp strings and float conversion, including ordered equal-millisecond events,
and refuses timestamps that go backwards. Unknown side sizes are returned as `null`,
not invented volume. Ticks must have finite positive prices and `ask >= bid`. Owned
scratch exports are removed only after the compressed publication commits; external
exports are never deleted.
A 512 MiB free-space reserve is checked before launch, throughout acquisition/export,
and during publication. Low space stops the owned operation without replacing the
previous publication; native cache remains available. This is a reserve, not a
guarantee that the full tick history fits.

To migrate an existing uncompressed tick generation, use the locked runtime environment:

```bash
python -m kronos_ops.qdm_ticks --migrate-gzip "$KRONOS_DATA_DIR" \
  --tick-runtime "$KRONOS_QDM_TICK_RUNTIME" \
  --reference-parquet /absolute/path/to/tick-count-m1.parquet --prepare-only
```

Preparation retains the live CSV and manifest, compares every decompressed byte,
checks the canonical SHA-256 and row count, and, with `--reference-parquet`,
exercises the actual training bid-M1 aggregation against that audit artifact
(timestamps and every OHLC value). Reading a Parquet audit requires an installed
pandas Parquet engine; gzip publication and iteration use only the standard library.
Stop old dashboard processes before cutover, then repeat without `--prepare-only`
and restart them on the updated code. The tick runtime lock excludes active native
tick jobs. The manifest switches atomically only after verification; only then is
the replaced CSV deleted. Interrupted compression restarts its partial file;
completed candidates and unchanged audit results are reusable. Repeating after
commit is idempotent and finishes interrupted CSV cleanup. The private
`.qdm-ticks-gzip-migration/receipt.json` retains verification evidence.

Successful older generations are retained on disk, not automatically deleted.
Plan capacity accordingly: the locally verified 7,982,920-row corpus occupies
about 461 MB raw plus 487 MB canonical per distinct generation, before indexes.
Download progress is phase-specific; 100% acquisition is not completed
publication. The displayed write rate measures materialized output, not network
goodput. Native benchmarks did not establish a stable advantage for 10 over 4
connections per pool. See the [local measured results](../docs/data-qdm.md).

Focused regressions are in `tests/test_qdm_jobs.py`, `tests/test_qdm_routes.py`,
`tests/test_qdm_dataset.py`, and `tests/test_webui_routes.py`. Real native downloads,
browser interactions, indexed large-corpus measurements, and CUDA inference are
separate acceptance evidence, not simulated by those tests.

## Managed pretrained GPU training

Open `/training` after publishing an eligible source. This is pretrained LoRA
(rank/alpha 8) or full predictor fine-tuning, with the tokenizer frozen and CUDA
required. It is not scratch training. Model downloads are disabled for this workflow.

| Server variable | Contract |
|---|---|
| `KRONOS_TRAINING_STATE_DIR` | Private durable job/checkpoint directory outside `KRONOS_DATA_DIR`; default `~/.local/state/kronos-training` |
| `KRONOS_TRAINING_TOKENIZER` | Local pinned pretrained tokenizer directory with `config.json` and `model.safetensors` |
| `KRONOS_TRAINING_PREDICTOR` | Local pinned pretrained predictor directory with those same required files |
| `KRONOS_TRAINING_SOURCE_CONTRACT` | Private JSON file documenting the selected XAUUSD source |

The source contract follows [CSV feed semantics](../finetune_csv/README.md), plus
nonempty `source`, `rights_reference`, and `evidence_reference`. Managed input is
UTC M1 with volume/amount explicitly absent and `missing_feature_encoding:
zero_sentinel`; M1 bar-open metadata must match the declaration. Optional
`expected_sha256` pins one exact source generation and rejects all mismatches.
When switching between registered M1 and tick generations, use a contract
appropriate to that source. A hash pinned to M1 intentionally rejects ticks.
Without an optional source hash pin, each submitted job still freezes the
selected registered generation and records its exact source hash; removing a
pin is an operator decision, not an automatic retry or fallback.
Use public references or opaque evidence hashes, not private paths, in metadata.
Provider/client-declared quote semantics are not an independent all-history audit.

Choose one M1 or tick generation and a nonempty `timeframes` array from
`M1,M5,M15,M30,H1,H4,D1,W1,MN1` (all nine by default). New requests reject the old
scalar `timeframe` field. One job trains shared pretrained weights, one LoRA
adapter in LoRA mode, and one timeframe embedding. This is OHLC-only,
timeframe-conditioned prediction, not simultaneous cross-timeframe attention.

New submissions use schema3 and default to full predictor fine-tuning. Choose UTC
train/validation/test cutoffs, mode, epochs, batch size, maximum lookback, horizon
and seed. Effective lookback is capped at 52 for W1 and 12 for MN1. The form
displays server-provided numeric bounds and sends numbers and a boolean, not
numeric strings. New quality controls are:

| Setting | Bounds; default | Meaning |
|---|---|---|
| `windows_per_timeframe` | 32–8,192; 2,048 | Maximum training draws per timeframe per epoch |
| `max_replays_per_window` | 1–4; 1 | Maximum draws of each unique window per epoch; 1 prevents within-epoch repeats |
| `validation_windows_per_timeframe` | 1–8,192; 2,048 | Independent budget for deterministic teacher-forced CE diagnostics |
| `validation_origins_per_timeframe` | 32–1024; 256 | Maximum origins per timeframe in the frozen autoregressive development cohort; at least 32 so a macro score exists |
| `learning_rate` | 0.0000001–0.001; 0.00001 | Schedule peak, not a constant learning rate |
| `lr_schedule` | `onecycle` or `constant`; `onecycle` | OneCycle: 3% warmup then cosine decay; constant: 3% warmup then hold the peak |
| `validation_interval_steps` | 0–100,000; 0 | 0 scores candidates at epoch ends only; N also scores every N optimizer steps (selectable, patience unaffected) |
| `trainable_layers` | 0–64; 0 | 0 trains the full model; N keeps only the top N transformer blocks, norm, heads and temporal/timeframe embeddings trainable; full mode only |
| `early_stopping_patience` | 0–20; 3 | Completed epochs without an accepted improvement; 0 disables stopping |
| `early_stopping_min_delta` | 0–1; 0 | Required improvement in selected normalized macro score |
| `max_validation_regression` | 0–1; 0.05 | Reject when a scored timeframe's pretrained MAE-ratio CI95 lower bound exceeds 1 plus this limit |
| `evaluate_test` | boolean; `false` | Optional report-only held-out comparison after selection |
| `evaluation_origins_per_timeframe` | 1–256; 32 | Maximum origins for the optional held-out report |

Training uses deterministic homogeneous-timeframe batches. Actual draws are
`min(windows_per_timeframe, unique_windows * max_replays_per_window)` per
timeframe; scarce histories are not forced to meet an equal quota. Unique/replay
counts remain explicit. Distinct overlapping windows are not independent
evidence, and a replay cap does not make repeated epochs independent.

Validation CE uses non-overlapping targets without replay and does not select
schema3 checkpoints. New selections use `validation-price-v2`: the frozen
forecast cohort is independent of training quota, replay cap, learning rate and
training seed. Each origin uses T=0.6, top_p=0.9 and 10 sampled paths, averaged
into one terminal-close forecast. Available history can yield fewer origins
than the configured maximum.

Per-origin terminal-close absolute errors feed paired bootstrap CI95
(2,000 resamples) over ISO-week blocks shared by all timeframes, for MAE ratios
versus untouched pretrained and last-close persistence. The macro ratio is the
equal mean over scored timeframes with at least 32 origins; timeframes below that
count are exploratory, not acceptance voters. In the 2025 cohort, W1/MN1 are exploratory, report-only.
Eligibility requires the pretrained macro ratio and its CI95 upper bound below
1, with no scored timeframe whose CI95 lower bound exceeds
`1 + max_validation_regression`. `beats_persistence` is a separate flag requiring
the persistence macro ratio and its CI95 upper bound below 1; improving on
pretrained alone need not beat persistence.

An eligible candidate replaces the selected checkpoint only when its score
improvement is strictly greater than `early_stopping_min_delta`. CE remains a
separate diagnostic. The dashboard shows accepted/rejected epoch decisions,
constraint reasons, sparse evidence, selected epoch/step versus the final
optimization cursor, and early stopping. Patience does not change the configured
OneCycle schedule horizon.

No eligible candidate is a terminal validation rejection, not a training crash.
It registers no trained model and never substitutes the pretrained baseline.
An accepted checkpoint can be registered with `evaluate_test=false`; its test
report explicitly says `not_run`, not missing or failed. Schema3 tuning excludes
2026, but historical schema1/2 jobs evaluated it and their results are displayed;
it is not an unseen holdout. No automatic promotion or trading is enabled.

Completed-model entries expose `approved`, `price_gate`, `gate_policy`,
`pretrained_ratio_macro`, `persistence_ratio_macro` and `beats_persistence`.
Only an accepted schema3 `validation-price-v2` selection is approved.
Historical schema1/2 checkpoints stay listed as `approved=false`,
`price_gate="not_applied"`, with null v2 policy/metrics rather than an approval
badge. The audit measurements and their limits are in
[What the audit found](../docs/research/2026-10-25-pretrained-gpu-training.md#what-the-audit-found).

M1 retains observed closed bars. Intraday aggregation requires complete M1
constituents. D1/W1/MN1 aggregate observed closed UTC calendar bins, with Monday
week boundaries and actual month starts. Partial edges are excluded; internal
gaps are unfilled, not proof of exchange-calendar completeness. Tick curation
also excludes ambiguous boundary minutes and cannot prove complete event capture.
Horizons count observed bars, not elapsed clock hours.

One detached worker reserves CUDA through process teardown. Explicit CPU/MPS
forecasting remains separate; conflicting CUDA load/inference receives `409`.
The server releases its loaded CUDA forecast model before starting training.
Browser disconnects and parent-only server restarts do not cancel training.
A whole-process-tree supervisor stop can interrupt it; resume uses the last
committed exact checkpoint, never a stored PID to kill or adopt a process.

Pause is cooperative at a safe optimizer checkpoint. Resume keeps immutable
settings and source/weight identities; it does not use newly edited form values.
Evaluation pause resumes the completed training checkpoint and deterministically
repeats evaluation, without training on test labels. No automatic model promotion
occurs. “Use trained model” only selects a verified registered checkpoint and its
curated dataset; loading and prediction remain explicit.

If explicitly enabled, the held-out report compares MAE/RMSE/directional accuracy
per timeframe using baseline and selected-checkpoint mean terminal-close
forecasts at identical frozen origins. It runs after selection and cannot affect
selection or early stopping. Eight paths per origin per model are sampled;
origins, not paths, are the metric denominator. Bounded evaluation is not
exhaustive. W1/MN1 may have very few independent origins, and one-seed
uncalibrated results do not establish general superiority, profitability, or
absence of XAUUSD from pretraining. Keep development experiments on the
train/validation split: do not tune on the previously consumed 2026 holdout,
even if its optional report looks better.

The [shared-model local comparison](../docs/research/2026-10-25-pretrained-gpu-training.md#local-shared-model-xauusd-result-baseline-retained)
improved five timeframe samples and worsened four; its 2026 holdout was already
consumed by earlier studies and remains report-only. The
[earlier single-timeframe comparison](../docs/research/2026-10-25-pretrained-gpu-training.md#local-xauusd-result-baseline-retained)
also retained the baseline. Keep the untouched pretrained default unless a
separately declared, uncontaminated evaluation supports a change.

| Endpoint | Contract |
|---|---|
| `GET /api/training/status` | Readiness, bounded settings, eligible sources, active/latest job, completed models |
| `POST /api/training/jobs` | Same-origin strict JSON with source, `timeframes[]` and bounded settings; returns `202` with one job ID |
| `GET /api/training/jobs/<id>` | Durable progress, selected checkpoint, validation selection report and optional held-out evaluation identity |
| `POST /api/training/jobs/<id>/cancel` | Same-origin `{}`; request safe pause, or cancellation before preparation |
| `POST /api/training/jobs/<id>/resume` | Same-origin `{}`; resume a paused/interrupted exact checkpoint |

New public bars live at `training/<job-id>/<canonical-timeframe>/bars.csv`.
Schema3 binds each frame, summary and sparse byte index to one parent manifest
and records an independent validation-cohort identity. Historical schema1
`training/<job-id>/bars.csv` and schema2 multi-timeframe publications, reports
and resumable jobs retain their frozen settings and original selection
semantics; they are not relabeled as price-validation selections. There is no
legacy alias for new training requests. Partial, modified, symlinked or
mismatched publications are refused. Private fit partitions, checkpoints and
diagnostics stay outside the data root; no market data or weights belong in Git.

One registered model exposes its timeframe datasets. Selecting a model/dataset
does not load either or start inference. After explicit data loading, the
forecast workspace takes the effective context/horizon from verified provenance,
including 12+6 for the local MN1 study. The native slider works with keyboard
and touch; displayed start dates are approximate, while forecast receipts record
the actual consumed timestamps. Conditioning comes from verified provenance,
not inferred timestamp spacing.
The forecast chart resizes with the viewport; its legend sits below the plot
so labels do not squeeze the price history on narrow screens.

### Bounded-data reads

Schema2 metadata and prediction windows use one complete, descriptor-pinned
SHA-256 scan of the same bytes, retaining only the indexed window instead of
materializing the entire M1 dataset. Ancestor/file no-follow checks, hard-link
rejection and namespace/metadata revalidation remain in force.

Local instrumented warm-cache measurements on the 485,044,624-byte,
7,982,920-row curated M1 file:

| Operation | Elapsed | Complete CSV scans | Peak traced Python heap |
|---|---:|---:|---:|
| Actual `/api/load-data` handler | 0.485 s | 1 | 3,695,470 bytes |
| Indexed prediction-window reader | 0.552 s | 1 | 3,699,792 bytes |

The window retained 507,923 bytes and parsed 8,192 rows. These are local
handler/reader measurements, not download throughput or whole-process RSS.
Typed aware timestamp normalization also avoids per-row Python objects; a
500,000-row UTC-equivalent microbenchmark retained identical output bytes:

| Parser | Elapsed | Peak traced Python heap |
|---|---:|---:|
| Before typed fast path | 6.069 s | 136,341,175 bytes |
| Typed fast path | 0.0024 s | 4,006,133 bytes |

This microbenchmark is not an end-to-end training speedup claim. Focused
regressions cover data/calendar contracts, hash/index tampering, CUDA unified
exact resume, unequal-target DDP gradients, routes, and legacy model loading.


## Read-only XAUUSD research

Open `/research` from the forecast workspace to inspect locally generated research
reports. Set `KRONOS_RESEARCH_REPORT_DIR` before starting the server to the directory
containing canonical `<report_hash>.json` files produced by
`kronos_ops.research_reports.write_research_report`. No directory is configured by
default. This research-report page never creates this directory, uploads reports,
starts training, downloads models or places orders. Training is an explicit,
separate `/training` workflow.

The report store validates schema version 1, strict JSON types, UTC creation time,
unique trial/fold identities, selected-trial references and the full content hash.
Reads reject symlinks in any path component, hard-linked files and unstable file
identities. Writes use the existing atomic no-clobber local-I/O primitives; retrying
an identical report does not rewrite it. Hashes establish integrity, not trusted
authorship, source rights or predictive validity.

Read-only endpoints:

- `GET /api/research/reports`: verified metadata, newest first. A missing directory
  is an empty store; an unconfigured directory or corrupt/unsafe hash-named report
  returns an explicit `503` instead of pretending the store is empty.
- `GET /api/research/reports/<report_hash>`: a verified report display projection.
  Invalid identifiers or failed integrity return `400`, absent reports `404`, and
  unsafe/unreadable files `503`. Errors do not disclose local paths.

Local paths and credential-bearing fields are redacted from HTTP projections.
The retained report hash refers to the original stored payload, not the redacted
JSON. Keep secrets out of research artifacts and keep this unauthenticated local UI
on a trusted interface.

Timeframe, strategy, adaptation mode and horizon filters apply to the trial table
and its evidence details. Comparison selections are cleared when filtered out;
filters do not change the frozen validation selection or final holdout. Paired
comparisons require complete trials with equal timeframe/horizon and identical
fold origin/target `cohort_hash` values (or `forecast_metrics.pair_hash`). Matching
fold numbers without cohort hashes remain explicitly unverified. Individual seed
results are shown without inventing aggregate performance or significance.

Fold details expose forecast/trading metrics, calibration, regimes, sessions,
decision/no-trade counts, recorded failures and GPU measurements. The final holdout
is displayed separately from validation selection; sealed/unavailable holdouts
cannot contain results. Unknown numeric values remain `null`, with limitations
shown rather than invented zeros. Rights, quality and missing-data evidence remain
available in the source-manifest section.

The research page uses native labelled controls, visible keyboard focus, live
loading/error/empty states, native disclosure elements and locally scrollable
evidence tables. It loads no third-party scripts. To exercise the storage, HTTP and
pure JavaScript comparison boundaries, run
`pytest tests/test_research_reports.py tests/test_research_webui.py`; JavaScript
semantic tests require Node. Real Chromium keyboard/action and responsive reviews
are separate from these unit tests.

## Usage steps

1. **Load data**: Select financial data file from data directory
2. **Load model**: Select Kronos model and computing device
3. **Set parameters**: Choose sampling settings; they are not accuracy guarantees
4. **Select forecast mode**: Latest uses the newest eligible context; historical uses a past window with observed targets for comparison
5. **Start prediction**: Click prediction button to generate results
6. **View results**: View prediction results in charts and tables

## Sampling Parameters

### Temperature (T)
- **Range**: 0.1 - 2.0
- **Effect**: Controls prediction randomness
- **Interpretation**: Higher temperature changes sampling dispersion; it does not establish better accuracy.

### Nucleus Sampling (top_p)
- **Range**: 0.1 - 1.0
- **Effect**: Controls prediction diversity
- **Recommendation**: 0.95-1.0 to consider more possibilities

### Sample Count
- **Range**: 1 - 5
- **Effect**: Generate multiple prediction samples
- **Interpretation**: More paths describe empirical dispersion, not guaranteed prediction quality.

### Request size and persistence

For unconditioned inputs the UI uses 400 context bars and a 120-bar horizon.
Verified curated inputs use their declared effective context/horizon instead.
Latest mode requires only the context rows and generates future timestamps after
the final observed bar; historical mode requires context plus observed target
rows (520 for the unconditioned window). Verified cadence covers curated
timeframes and QDM M1; unverified CSVs fall back to the last two bars' time gap.
Future timestamps follow the loaded series' own trading week: places in the week
(weekday and time of day) that the loaded rows passed without a bar are skipped,
so a series with no weekend bars continues on Monday. Rows that do not span a
closure (for example a few hours of M1 bars) cannot show one, and the stamps then
continue at the plain cadence. The observed week is not an exchange calendar and
knows no future holiday. Direct `/api/predict` requests use
these limits before loading data, allocating timestamps or invoking the model:

| Field | Accepted JSON integers |
|---|---|
| `lookback` | 1–2048 |
| `pred_len` | 1–4096 |
| `sample_count` | 1–5 |

The combined limit is `sample_count * (lookback + pred_len) <= 16384`.
Booleans, numeric strings, and values such as `1.0` are rejected for these
integer fields. Horizon is not capped to the model's context length.

Prediction receipts are opt-in through `KRONOS_SAVE_PREDICTIONS=true`.
`KRONOS_FORECAST_RECEIPTS_DIR` selects the local store (default:
`webui/prediction_results/receipts`). `KRONOS_PREDICTION_RESULTS_MAX_FILES`
sets a cap from 1 to 100. Each artifact is capped at 16 MiB and 500,000
raw path values; listing inspection is capped at 64 MiB. At capacity, new
writes fail instead of evicting immutable evidence. Write/configuration/cap
failures return HTTP 500, never a success response.
Concurrent writers acquire a cross-process directory lock before any receipt
file mutation or capacity snapshot. Initial directory creation uses the same
symlink-safe primitives as later writes; no unlocked bootstrap-marker file can
invalidate another writer's directory snapshot. A deterministic lock-ownership
regression and ten four-writer process controls exercised this boundary: one
saved receipt and three capacity refusals per control, with no eviction.

Each saved forecast's provenance also records `forecast_checks.repair`: how
many sampled bars and paths were not valid candles before the repair, by
reason, and how many hold a price at or below zero (an ordered candle the
repair leaves alone); and `forecast_checks.agreement`: whether the sampled
paths agree, measured against the context rows the model consumed, with a
`degenerate` flag whose agreement triggers are judged only from five paths on.
These are reports for the reader: nothing is filtered. When a request asks
for more context rows than the loaded model's context, only the last
`max_context` rows are passed to the model and `prediction_type` says so.

Receipts retain the complete canonical `ForecastResult`: raw and per-path
repaired `[batch, sample, target, six fields]` arrays, exact target timestamps,
model/tokenizer identities, sampling and normalization metadata, caller
provenance, actual observations and both representations' means and
q0.1/q0.5/q0.9. All quantiles are **uncalibrated**. Undefined volatility is
reported as unavailable, not zero. Historical chart rows remain the same
cleaned window supplied to the predictor. The main candlestick chart uses
the repaired mean; the receipt viewer exposes each raw/repaired path.

Live forecasts and saved replay use the same validated receipt presentation,
including content IDs, creation time, full metadata and quality issues; only
lifecycle and persistence status differ. An unsaved result still has a content
ID but is not retrievable from the store. Missing actual volume/amount is
`null`, distinct from observed zero. Client error metrics report zero-denominator,
overflow and incompatible-cohort causes separately, never numeric Infinity/NaN.

The existing page lists persisted evidence and provides batch, representation
and sample selectors. Read-only routes are `GET /api/forecast-receipts`,
`GET /api/forecast-receipts/<sha256>` and
`GET /api/forecast-receipts/compare?left=<sha256>&right=<sha256>`.
Receipt hashes detect content changes, not malicious replacement of the
entire store or source authenticity. Symlinks/hard links and unsafe ancestor
chains are rejected. Receipts grant no execution, provider or trading authority.

States remain distinct: **missing** (404), **invalid** (422), **replay**,
**partial** (unknown required identities), and **stale** (receipt creation
older than the explicitly displayed 86,400-second review policy, not a
market freshness guarantee). States may coexist. Comparison checks the computed
`metadata.series` data hashes and complete context/target timestamp sequences
in batch order, not caller-supplied data/origin labels. Instrument and calendar
labels must also be known and equal. Unknown computed identities or differences
return **incompatible** (409), never a truncated comparison. Unknown checkpoint
identities remain partial; malformed hashes, timestamp identities or checkpoint
structures are invalid. Ordinary CSV input does not establish an exchange
calendar or instrument identity, so these remain visibly unknown.


## Supported data formats

### Required Columns
- `open`: Opening price
- `high`: Highest price
- `low`: Lowest price
- `close`: Closing price

### Optional Columns
- `volume`: Trading volume; missing model inputs are zero-filled
- `amount`: Amount/turnover; missing model inputs are zero-filled

Unobserved realized volume/amount remains `null` in results, not an observed zero.

A `timestamps`, `timestamp` or `date` column is required; the UI does not
fabricate historical timestamps. Rows dropped during numeric/missing-value
cleaning are disclosed in both live and saved receipt quality issues.

## Model support

- **Kronos-mini**: 4.1M parameters
- **Kronos-small**: 24.7M parameters
- **Kronos-base**: 102.3M parameters

Parameter counts describe model capacity, not measured accuracy or speed on
your data. The selected model key must match the explicitly loaded checkpoint
before prediction; selecting a different model does not silently reuse loaded
weights. Historical training checkpoints without a v2 price gate are labelled
as such, not validation-approved.

Hub models load Kronos-small and Kronos-Tokenizer-base at the full revisions
that `PINNED_HUB_REVISIONS` in `webui/app.py` pins (the ones
`evidence/checkpoint-manifest.json` lists); Kronos-mini, Kronos-Tokenizer-2k
and Kronos-base load from the Hub's default branch. Every load is strict: a
checkpoint that does not fit the model class is refused instead of loading
with untrained weights. A predictor and a tokenizer are loaded only as a pair
with equal token widths, and two released repositories only as a released
pair (Kronos-mini with Kronos-Tokenizer-2k, Kronos-small and Kronos-base with
Kronos-Tokenizer-base). An offline start needs those snapshots in the local
Hub cache.

## GPU acceleration support

- **CPU**: General computing, best compatibility
- **CUDA**: NVIDIA GPU acceleration, best performance
- **MPS**: Apple Silicon GPU acceleration, recommended for Mac users

The device selector starts on the accelerator the server machine has: CUDA if
PyTorch sees one, otherwise MPS, otherwise CPU. A device chosen in the selector
is the one the model loads on.

## Notes

- File selection stays inside the configured data directory. Invalid or escaping symlinks are omitted from listings, not accepted for direct access.
- Latest mode needs context rows only; historical mode also needs observed horizon rows. Verified context/horizon overrides the unconditioned 400/120 defaults.
- Ensure data file contains sufficient historical data
- First model loading may require download, please be patient

## Comparison analysis

The system automatically provides comparison analysis between prediction results and actual data, including:
- Price difference statistics
- Error analysis
- Prediction quality assessment

## Technical architecture

- **Backend**: Flask + Python
- **Frontend**: HTML + CSS + JavaScript
- **Charts**: Plotly.js
- **Data processing**: Pandas + NumPy
- **Model**: Kronos checkpoints loaded through `huggingface_hub`

## Troubleshooting

### Common Issues
1. **Port occupied**: Set `KRONOS_WEBUI_PORT` to a free port
2. **Missing dependencies**: Run `pip install -r requirements.txt`
3. **Model loading failed**: Check network connection and model ID
4. **Data format error**: Ensure data column names and format are correct

### Log Viewing
Detailed runtime information will be displayed in the console at startup, including model status and error messages.

## License

The web UI is part of this repository and uses its [MIT License](../LICENSE).

## Contributing and support

See [CONTRIBUTING.md](../CONTRIBUTING.md). Ask usage questions in
[GitHub Discussions](https://github.com/itskaism/kronos-next/discussions) and
report security problems as described in [SECURITY.md](../SECURITY.md).
