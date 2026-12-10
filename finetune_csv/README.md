# XAUUSD CSV finetuning

This workflow trains Kronos on user-owned XAUUSD OTC spot or CFD bars. XAUUSD
is not exchange-traded GC futures. No market dataset or trained XAUUSD model
is distributed here. Historical local smoke checks used synthetic bars and
small initialized checkpoints; they are not evidence of XAUUSD forecast quality.

Use Python 3.11–3.12 and the repository's locked environment. Actual training
requires CUDA. CPU inference and dataset validation are allowed, but there is
no CPU training fallback. Run the commands below from the repository root.

## 1. Declare the input

Supply a local CSV with these required columns:

```text
timestamps,open,high,low,close
```

The primary configuration is `finetune_csv/configs/config_xauusd.yaml`. Copy it
to a private location and fill the null fields from the actual feed records.
There are no invented date boundaries, broker defaults, or fallback stock data.
Missing environment variables, files, metadata, and split boundaries are errors.

| `data.contract` field | Required meaning |
|---|---|
| `instrument` | `XAUUSD` |
| `market_type` | `otc_spot` or `cfd`; establish which instrument the source supplies |
| `feed` | Broker/provider and export identity; the symbol alone does not identify a feed |
| `quote_convention` | `bid`, `ask`, or `mid`, established from the source |
| `price_unit` | Source price unit, established from its specification |
| `timezone` | Documented IANA timezone used for timestamps and calendar features |
| `bar_timestamp` | `open` or `close`; the loader does not shift timestamps |
| `bar_interval` | Documented fixed duration, for example `5min`; do not infer it from a filename |
| `volume` | `absent`, `tick_count`, or `real_volume`; `real_volume` also requires `volume_unit` |
| `amount` | `absent` or `observed_turnover`; observed turnover requires `amount_unit` |
| `missing_feature_encoding` | `zero_sentinel` when either optional channel is absent |

Do not label a broker's server clock as UTC without evidence. Naive timestamps
are localized to the declared timezone; offset-aware timestamps are converted
to it. Ambiguous/nonexistent local times are rejected. Historical DST rules,
bar-close availability, and whether the last bar is complete must be established
outside this loader. A bar labelled by its open time is not available at that
instant: select closed bars and account for publication delay in evaluations.

For OHLC-only inputs, omit `volume` and `amount` from the CSV and keep both
contract fields `absent`. The six-channel model receives zero **sentinels**, not
observed zeros. Dataset provenance and exact-resume identity record the declared
absence. Tokenizer reconstruction loss excludes absent channels in both training
and validation; predictor training learns tokens from the same encoded inputs.
This does not add a missingness-aware model architecture or train a liquidity
forecast. Do not interpret decoded absent channels as volume or turnover.

If using tick counts, provide a `volume` column and declare `tick_count`. Counts
must be nonnegative integers. Tick counts are not traded units. A broker field
named `realVolume` containing zero does not establish observed trading volume.
Never calculate `amount` as OHLC times tick count. Retain observed turnover only
when its source and unit are documented. Declaring a column absent while still
supplying it is an error; remove the column explicitly when preparing the CSV.

The loader rejects missing/nonfinite values, duplicate or unordered timestamps,
invalid OHLC bounds, negative volume/amount, and nonpositive XAUUSD prices. It
does not silently sort, forward-fill, resample, deduplicate, or fill market gaps.
These checks do not establish data rights, completeness, feed accuracy, actual
bar resolution, or point-in-time availability. Keep private source captures and
market data outside the repository; establish permitted training use separately.

CSV loading uses `kronos_ops.data_contract.load_market_csv`, which validates and
hashes one stable byte snapshot and returns that same parsed frame. The content
hash and quality report travel with the DataFrame and dataset cohort identity;
training does not reopen the CSV after validation.
When `data.contract.expected_sha256` is supplied, a different source digest
is rejected before a training dataset is built, including otherwise valid OHLC
edits. Imported Dukascopy data supplies this binding automatically.
Without a supplied cutoff or availability column, closed-bar and availability
status remain `unknown`. Optional `data.contract.as_of` (a timestamp string)
and `data.contract.available_at_col` use the existing closed-bar/PIT checks.
The declared interval does not establish an exchange calendar: calendar coverage
remains `unknown`, and no synthetic schedule is generated for OTC trading.

### Integrated source: Dukascopy

The optional [`kronos-dukascopy` connector](../docs/data-dukascopy.md)
uses pinned `dukascopy-node` 1.51.0 and exposes its complete 1,499-instrument
catalog. Installation and acquisition are explicit; neither importing Python
modules nor starting training installs Node, launches a browser, or downloads
prices. The downloader's MIT license does not grant rights to provider data.
Establish written permission for the intended automated collection and ML use.

Capture `m1` bid/ask candles or ticks, then use the import command with an
explicit closed-bar cutoff. Its `bars.csv` and `data.json` preserve the feed
identity, quote basis, UTC open timestamps, source hashes and caller-declared
rights. Copy the emitted contract rather than guessing it from the symbol.
Larger upstream candle imports are rejected because their aggregation can
conceal filled gaps; the research workflow derives larger intervals locally.

The importer excludes and counts zero-quote-liquidity observations and partial
bars. Dukascopy quote liquidity is neither executed volume nor tick count;
it remains raw provenance, not a model volume feature. Both candle sides must
have identical windows and timestamps. Mid OHLC is derived only from
synchronous ticks, never by averaging bid/ask extrema. Calendar coverage and
provider-history completeness remain unknown. Other instrument imports retain
their provider IDs but cannot enter the XAUUSD training contract.

## 2. Configure paths and chronological splits

Set these variables to existing local inputs and a private output location, or
replace the corresponding YAML values with explicit paths:

```bash
export KRONOS_XAUUSD_CSV=/path/to/your/xauusd.csv
export KRONOS_TOKENIZER_PATH=/path/to/local/tokenizer
export KRONOS_PREDICTOR_PATH=/path/to/local/predictor
export KRONOS_OUTPUT_DIR=/path/to/private/training-output
```

The XAUUSD configuration accepts local checkpoint directories only. It does not
download weights or data. The tokenizer and predictor must have compatible
architectures. Choose pretrained or locally initialized weights deliberately;
a locally initialized checkpoint is not a pretrained model.

Set `data.train_end_time` and `data.val_end_time` from the actual available
history. `split_mode: time` is required for this contract:

- Train: `timestamp <= train_end_time`.
- Validation: `train_end_time < timestamp <= val_end_time`.
- Test: after `val_end_time`, optionally capped by `test_end_time`.

Boundaries use the declared timezone when no offset is supplied. Splits are
disjoint in what they score: validation and test windows also read up to
`lookback_window` rows from before their boundary as context, and those rows
are excluded from the loss, so every bar after a boundary can be scored with its
full lookback. The train split needs at least
`lookback_window + predict_window + 1` rows; validation needs that many rows
counting the borrowed context. The supplied 512/48 settings therefore require at
least 561 training rows and 49 validation rows after a long enough training split,
and training needs enough complete windows for the configured batch size on
each rank because incomplete training batches are dropped. Adjust windows and
batch size for a justified experiment, not to imply that a small sample supports
generalizable training. Select a separately held-out test range and evaluation
protocol; the training command does not report test-set accuracy.

`model_paths.exp_name` defaults to `xauusd`; use distinct names for different
feeds, bar definitions, or experiments. Outputs are placed under
`$KRONOS_OUTPUT_DIR/finetune_csv/<exp_name>/`.

## 3. Validate and train

Inspect both training cohorts without loading model weights or training:

```bash
uv run python -c 'from finetune_csv.config_loader import CustomFinetuneConfig; from finetune_csv.finetune_base_model import create_dataloaders; create_dataloaders(CustomFinetuneConfig("/path/to/your/xauusd.yaml"))'
```

Train both stages on CUDA:

```bash
uv run python -m finetune_csv.train_sequential --config /path/to/your/xauusd.yaml
```

The default configuration path, when `--config` is omitted, is
`finetune_csv/configs/config_xauusd.yaml`. Its unfilled contract and boundaries
intentionally block training.

For a single stage:

```bash
uv run python -m finetune_csv.finetune_tokenizer --config /path/to/your/xauusd.yaml
uv run python -m finetune_csv.finetune_base_model --config /path/to/your/xauusd.yaml
```

The predictor stage normally consumes the finetuned tokenizer at
`<base_save_path>/tokenizer/best_model`. Sequential training also supports
`--skip-tokenizer`, `--skip-basemodel`, and explicit `--skip-existing`.

For multi-GPU CUDA training, select your actual GPU count:

```bash
uv run torchrun --standalone --nproc_per_node=2 --module finetune_csv.train_sequential \
  --config /path/to/your/xauusd.yaml
```

A collective may wait two hours before the backend aborts the job (PyTorch's
default for NCCL is ten minutes, less than a long validation on rank 0);
`KRONOS_DDP_TIMEOUT_MINUTES` sets another positive number of minutes.

Checkpoints load strictly: one that does not fit the model class fails instead
of loading with untrained weights. The predictor and tokenizer must have equal
token widths, and a configuration whose `pretrained_tokenizer` and
`pretrained_predictor` name released NeoQuasar repositories that were not
released together is refused when it is loaded.

## Recovery and adapters

Epoch-end recovery checkpoints are always saved. `training.checkpoint_interval`
adds optimizer-step checkpoints; `training.stop_after_step` stops at an absolute
optimizer step. Resume accepts a committed checkpoint directory or its parent
`resume` directory. It requires the same source bytes, cohort, data contract,
model bases, semantic training settings, and world size.

```bash
uv run python -m finetune_csv.train_sequential \
  --config /path/to/your/xauusd.yaml \
  --resume-from /path/to/tokenizer-or-basemodel/resume
```

Recovery controls select one stage, not an automatic two-stage resume. Reset
`stop_after_step` to zero when continuing. `adapter_rank > 0` enables predictor
LoRA; `adapter_alpha` sets its scale. The exported predictor merges adapters for
inference; the resume checkpoint preserves the trainable state.

## Local inference

The primary examples read the same YAML contract, use local checkpoint paths,
and display only observed feature channels:

```bash
uv run python -m examples.prediction_wo_vol_example \
  --config /path/to/your/xauusd.yaml \
  --tokenizer /path/to/finetuned/tokenizer/best_model \
  --model /path/to/finetuned/basemodel/best_model \
  --lookback 400 --horizon 120 --device cpu
```

Use `examples.prediction_example` when observed volume or turnover is declared,
or `examples.prediction_batch_example` for two disjoint windows. These are
historical evaluation examples: future timestamps come from held-out CSV rows,
not a fabricated always-open trading calendar. Optional `--plot` displays close
prices. No command above establishes profitable trading or authorizes execution.

## Regression fixtures

Checkpoint regression tests use project-generated synthetic OHLCV bars and an
independent functional checkpoint reference. They do not distribute stock-market
CSV snapshots or compare against redistributed stock-derived golden outputs.
Synthetic tests are correctness checks, not XAUUSD training data or accuracy
benchmarks. Optional stock-provider examples elsewhere in the repository remain
separate tools and require their own data authorization.

CPU/Gloo reducer and recovery controls wait for submitted collectives on both
successful workers before destroying the process group, including expected
resume rejection. This does not prove completion of all native object cleanup.
No retry or skipped assertion substitutes for those controls; they are not
evidence of physical multi-GPU CUDA training.

## Managed shared-timeframe training

The local [training dashboard](../webui/README.md#managed-pretrained-gpu-training)
can derive all nine canonical XAUUSD timeframes from one registered M1 or tick
generation and train one pretrained predictor on CUDA. Full predictor training
is the default; optional LoRA uses one shared adapter. The tokenizer stays frozen,
with one learned timeframe embedding and no external or observed liquidity features.
This is separate from the direct single-CSV commands above and from the
research matrix below; it is not a collection of nine independent models.

New schema3 manifests freeze every fit digest, split, registry and effective
context. Training quota is a maximum; the default replay cap is one draw per
unique window per epoch. Deterministic rotations expand coverage, while sparse
timeframes receive fewer draws. Counts do not imply independent observations.

Validation CE windows and forecast origins have independent budgets and an
identity unaffected by training quota, replay cap, seed or learning rate.
New schema3 selections use `validation-price-v2`, with
`validation_origins_per_timeframe` default 256 and bounds 32–1024. Each origin
uses T=0.6, top_p=0.9 and 10 sampled paths, averaged into a terminal-close
forecast with fixed isolated sampling RNG and retained history through the
horizon. Per-origin absolute errors feed paired bootstrap CI95 (2,000 resamples)
over ISO-week blocks shared by all timeframes, for MAE ratios versus untouched
pretrained weights and last-close persistence.

The macro ratio is the equal mean over scored timeframes with at least 32
origins; timeframes below that count are exploratory. In the 2025 cohort,
W1/MN1 are exploratory, report-only. Eligibility requires the macro
pretrained ratio and its CI95 upper bound below 1, and no scored timeframe whose
CI95 lower bound exceeds `1 + max_validation_regression` (default 1.05).
`beats_persistence` separately requires the macro persistence ratio and its
CI95 upper bound below 1. Teacher-forced CE is diagnostic, not the checkpoint
criterion. Available history can yield fewer origins than the configured cap.

`selection.json` records baseline identity, per-timeframe errors, uncertainty,
candidate history, accepted epoch/step and early stopping. The same state lives
in exact-resume metrics. Patience does not change the configured OneCycle horizon;
resume after a committed early stop performs no further optimizer update.
No accepted candidate means no exported/registered trained model. Accepted jobs
can finish without the optional held-out report, which is off by default.
Historical schema1/2 sampling and selection semantics remain unchanged; these
checkpoints are listed with `approved=false` and `price_gate="not_applied"`,
not a v2 approval. Schema3 tuning excludes 2026, but historical jobs evaluated
that partition and display its results, so it is not an unseen holdout.

CUDA regression compares continuous and mid-epoch resumed execution, including
optimizer/scheduler/RNG and selection state. Two-rank Gloo controls compare
unequal-target and padding-only gradients with a global-batch oracle, and exercise
rank-zero selection/error broadcasts separately from the full trainer.

Each training window still contains one timeframe. Simultaneous cross-timeframe
context fusion and external factors are not implemented by this workflow.

## Multi-timeframe research studies

The separate `kronos-research` workflow compares M5/M15/H1/H4, multiple horizons,
pretrained/LoRA/full adaptation, seeds, and strategy families. Start from
[`configs/research_xauusd.yaml`](configs/research_xauusd.yaml) and the
[research commands and boundaries](../docs/research/multi-timeframe-xauusd.md).
This does not replace the direct training or exact-resume commands above.

Unlike the direct loader, research preparation shifts source open labels to
their actual bar-close timestamps, aggregates only complete bins, and supplies
the trainers with a derived UTC-close contract. Original source metadata and
hashes remain in the study manifest. Numeric factors and announced events are
joined point-in-time; they filter decisions rather than adding neural channels.
The study requires explicit source and rights references in addition to the
existing XAUUSD contract. A software license is not a market-data license.

Each adaptation fits only the outer fold's training region and selects its
checkpoint on an internal chronological validation partition. Later calibration
and outer validation cannot enter fitting. Final holdout runs only the selected
families, retaining every declared seed and the final fold's checkpoint and
calibration; it does not retrain on development validation. Reports distinguish
no optimizer execution in pretrained mode from measured CUDA work.

No authorized real XAUUSD corpus is bundled. Complete metadata, data rights,
and actual feed/cost evidence are still prerequisites for market research.

## Pool several instruments in one run

Use `data.sources` instead of `data.data_path` and `data.contract` to train either
stage on several instruments. Each entry supplies one existing file and its full
feed contract. Version-2 instrument contracts are described above; YAML anchors
can share feed details when they actually match:

```yaml
data:
  lookback_window: 463
  predict_window: 48
  max_context: 512
  split_mode: time
  train_end_time: "2025-12-31T23:55:00Z"
  val_end_time: "2026-03-31T23:55:00Z"
  sources:
    - data_path: /data/EURUSD.csv
      contract: &eur_contract
        schema_version: 2
        instrument: EURUSD
        market_type: otc_spot
        feed: your-provider-and-feed
        quote_convention: mid
        price_unit: USD per EUR
        price_domain: strictly_positive
        timezone: UTC
        bar_timestamp: close
        bar_interval: 5min
        volume: absent
        amount: absent
        missing_feature_encoding: zero_sentinel
        instrument_spec:
          instrument_id: EURUSD
          asset_class: forex
          calendar_id: your-provider-calendar
          metadata: {base_currency: EUR, quote_currency: USD, pair: EURUSD}
    - data_path: /data/GBPUSD.csv
      contract:
        <<: *eur_contract
        instrument: GBPUSD
        price_unit: USD per GBP
        instrument_spec:
          instrument_id: GBPUSD
          asset_class: forex
          calendar_id: your-provider-calendar
          metadata: {base_currency: GBP, quote_currency: USD, pair: GBPUSD}
```

Keep the usual local checkpoint, training and device sections. Supply actual feed
semantics rather than copying example declarations without checking them. Files
must represent distinct instruments with the same bar interval, timezone and
absent-channel pattern. Managed multi-timeframe training is a separate mode.
Every instrument uses the common chronological split boundaries independently;
each must have enough rows for complete train and validation windows.

The pool combines window indexes, never rows. No window crosses a file or symbol
boundary. Each window uses only its own historical lookback for normalization;
validation can borrow preceding context from the same instrument and excludes
those context rows from loss. The `lookback_window + predict_window + 1 <=
max_context` guard still applies. Larger files contribute more complete windows;
this mode does not implicitly equal-weight instruments. Exact resume binds every
source file's bytes, the declared order and each instrument's window cohort.
Changing the universe or source contents requires a new run. Single-file configs
and their resume identities retain their existing behavior.

For fixed per-instrument weights, set `data.pool_sampling`:

```yaml
pool_sampling:
  windows_per_instrument: {EURUSD: 128, GBPUSD: 128}
  max_replays_per_window: 1
```

Quotas are exact draws per training epoch. The cap (1–4) counts the first draw;
1 forbids repeats. A quota below the available count draws one start from
each chronological stratum, rotating by epoch. The trainer rejects impossible
quotas and totals not divisible by batch size times world size rather than
dropping a tail. `train_dataset.sampling_report` gives available, unique and
repeated windows by instrument. Validation still uses all its original windows;
changing a training quota or replay cap invalidates exact resume.

To budget the same instrument at several bar intervals, declare a separate
file and contract for each pair. Replace `windows_per_instrument` with:

```yaml
pool_sampling:
  windows_per_instrument_interval:
    EURUSD: {5min: 64, 1h: 32}
    BTCUSDT: {5min: 64, 1h: 32}
  max_replays_per_window: 1
```

Both trainers use the same explicit time cutoffs across all files. An open-labelled
bar belongs to a split only once it closes. A declared delivery later than close
is rejected, not treated as known at close. Without a delivery column the split
uses the declared close time; it is not evidence of vendor arrival. `sampling_report`
is keyed by instrument then interval in this mode. Windows stay within one file;
this does not add timeframe embeddings, fuse streams, or establish model skill.
