# Making forecasts

`KronosPredictor` handles normalization, sampling, and inverse normalization.
For Kronos-small and Kronos-base, set `max_context=512`; longer histories are
truncated to the consumed context. Select future timestamps using the actual
instrument calendar rather than assuming every wall-clock interval trades.

## 1. Load the tokenizer and model

Use existing local checkpoint directories for the offline XAUUSD workflow.
Set the environment variables to your own checkpoints first.

```python
import os
from model import Kronos, KronosTokenizer, KronosPredictor

tokenizer = KronosTokenizer.from_pretrained(os.environ["KRONOS_TOKENIZER_PATH"])
model = Kronos.from_pretrained(os.environ["KRONOS_PREDICTOR_PATH"])
```

## 2. Instantiate the predictor

Create an instance of `KronosPredictor`, passing the model, tokenizer, and desired device.

```python
# Initialize the predictor
predictor = KronosPredictor(model, tokenizer, max_context=512)
```

## 3. Prepare input data

The `predict` method requires three main inputs:
-   `df`: A pandas DataFrame containing the historical K-line data. It must include columns `['open', 'high', 'low', 'close']`. `volume` and `amount` are optional.
-   `x_timestamp`: A pandas Series of timestamps corresponding to the historical data in `df`.
-   `y_timestamp`: A pandas Series of timestamps for the future periods you want to predict.

The example below replays a historical window from your own CSV with at least
520 ordered rows. Complete `data.contract` in the XAUUSD configuration first.
For a live forecast, supply future timestamps from the documented feed calendar
instead of taking them from held-out rows.

```python
from finetune_csv.config_loader import ConfigLoader
from finetune_csv.preprocessing import load_csv_frame

config = ConfigLoader("/path/to/your/xauusd.yaml")
data = config.get_data_config()
df = load_csv_frame(data["data_path"], data["contract"])

# Define context window and prediction length
lookback = 400
pred_len = 120

# Prepare inputs for the predictor
x_df = df.loc[:lookback-1, ['open', 'high', 'low', 'close', 'volume', 'amount']]
x_timestamp = df.loc[:lookback-1, 'timestamps']
y_timestamp = df.loc[lookback:lookback+pred_len-1, 'timestamps']
```

## 4. Generate forecasts

Call the `predict` method to generate forecasts. You can control the sampling process with parameters like `T`, `top_p`, and `sample_count` for probabilistic forecasting.

```python
# Generate predictions
pred_df = predictor.predict(
    df=x_df,
    x_timestamp=x_timestamp,
    y_timestamp=y_timestamp,
    provenance=df.attrs,
    pred_len=pred_len,
    T=1.0,          # Temperature for sampling
    top_p=0.9,      # Nucleus sampling probability
    sample_count=8,
    seed=42,
)
pred_df = pred_df.drop(columns=df.attrs["absent_features"])

print("Forecasted Data Head:")
print(pred_df.head())
```

`predict` returns a pandas DataFrame and `predict_batch` a list of them, as in
upstream Kronos: columns `open`, `high`, `low`, `close`, `volume`, `amount`,
indexed by the forecast timestamps. Each frame is the mean over the sampled
paths after per-path repair, the same values as
`forecast(...).mean_frame(kind="repaired")` for the same seed.

To keep the individual paths, call `forecast` or `forecast_batch` with the same
arguments. Both return `ForecastResult`. `raw_paths` and `repaired_paths` have
shape `[B, N, H, 6]`, with columns `open`, `high`, `low`, `close`, `volume`,
`amount`. Repair applies to each path before aggregation. Use
`mean_frame(batch_index=0, kind="repaired")` for a point forecast, or
`quantile_frame(0.1, kind="raw")` for an empirical quantile. Quantiles are not
calibrated coverage guarantees.

```python
result = predictor.forecast(
    df=x_df, x_timestamp=x_timestamp, y_timestamp=y_timestamp,
    pred_len=pred_len, T=1.0, top_p=0.9, sample_count=8, seed=42,
)
lower = result.quantile_frame(0.1, kind="raw")
upper = result.quantile_frame(0.9, kind="raw")
```

A timeframe-conditioned checkpoint additionally requires `timeframe="H1"` in
`predict`, or one canonical name per series via `timeframes=["H1", "H4"]` in
`predict_batch`. The same arguments apply to `forecast` and `forecast_batch`.
Use names present in `model.timeframes`; missing or unsupported
identities are rejected. Pass normal datetime inputs, not manually extended
timestamp arrays. Legacy checkpoints retain their unconditioned API. Batched
series share weights but do not attend to one another. Conditioned checkpoints
currently require the PyTorch backend; ONNX export rejects them explicitly.

Every path contains exactly `pred_len` rows. For `H <= max_context`, decoding
uses the final context window. For `H > max_context`, each row is decoded from
its own rolling causal prefix, requiring one decoder pass per output row.

Inference temporarily puts the model and tokenizer in evaluation mode and
restores their previous submodule modes afterward, including on failure.
Corrected suffix-query RoPE positions can change forecasts from existing
weights; unchanged checkpoint keys do not imply bitwise forecast parity.

For efficient processing of multiple time series, Kronos provides a `predict_batch` method that enables parallel prediction on multiple datasets simultaneously. This is particularly useful when you need to forecast multiple assets or time periods at once.

```python
# Prepare multiple datasets for batch prediction
df_list = [df1, df2, df3]  # List of DataFrames
x_timestamp_list = [x_ts1, x_ts2, x_ts3]  # List of historical timestamps
y_timestamp_list = [y_ts1, y_ts2, y_ts3]  # List of future timestamps

# Generate batch predictions
pred_dfs = predictor.predict_batch(
    df_list=df_list,
    x_timestamp_list=x_timestamp_list,
    y_timestamp_list=y_timestamp_list,
    pred_len=pred_len,
    T=1.0,
    top_p=0.9,
    sample_count=8,
    seed=42,
    verbose=True
)

for i, pred_df in enumerate(pred_dfs):
    print(f"Predictions for series {i}:")
    print(pred_df.head())
```

**Important Requirements for Batch Prediction:**
- All series must have the same historical length (lookback window)
- All series must have the same prediction length (`pred_len`)
- Each DataFrame must contain the required columns: `['open', 'high', 'low', 'close']`
- The generic API imputes missing `volume` as zero and missing `amount` as `volume * mean(OHLC)`. Do not use that turnover proxy for XAUUSD tick counts. The local XAUUSD examples supply explicit absent-channel sentinels through `load_csv_frame`, preserve the declaration in provenance, and omit those channels from displayed forecasts.

The `predict_batch` method leverages GPU parallelism for efficient processing and automatically handles normalization and denormalization for each series independently.

## Local XAUUSD examples

After completing the [CSV configuration](../finetune_csv/README.md), run from
the repository root with your own CSV and checkpoint paths:

```bash
uv run python -m examples.prediction_example \
  --config /path/to/your/xauusd.yaml \
  --tokenizer "$KRONOS_TOKENIZER_PATH" --model "$KRONOS_PREDICTOR_PATH"
```

Use `examples.prediction_wo_vol_example` for explicitly OHLC-only data, or
`examples.prediction_batch_example` for two disjoint evaluation windows.
All three accept `--lookback`, `--horizon`, `--device`, and `--plot`. They load
local files only. CPU inference is supported; training is CUDA-only.

The former stock-specific AKShare, stock GUI and stock backtest scripts were
removed on 2026-10-25: the audit found no code consumer, synthetic-data
fallbacks, HTTP downloads and auto-installs. The repository now ships only the
local XAUUSD examples above; no stock data is a fallback for the XAUUSD
configuration.

## Paths, provenance, and inference controls

`volatility`, `first_touch`, and `excursions` evaluate each path before any
cross-path aggregation. Volatility uses simple close returns and requires
positive closes; fewer than two targets leaves it undefined. A bar touching
both barriers is reported as `both`, not assigned an invented intrabar order.
Excursions are long-direction fractions relative to the supplied reference.

`seed` owns a request-local sampling stream. Metadata records the effective
seed, model/tokenizer state identities, original and consumed data hashes,
normalization, ordered context/target timestamps, and backend. Caller-supplied
`provenance` labels remain separate from computed identities. `to_dict()` and
`ForecastResult.from_dict()` provide the versioned JSON contract.

Native inference shares tokenizer encoding across paths and projects only the
last s1 vocabulary row. `use_cache=False` is the default. Explicit
`use_cache=True` enables request-local append-only KV caching; it recomputes
after the context window slides. The dependency-aware `s2` head also retains
projected keys and values: its initial context is projected once per series,
then only appended rows are projected. Metadata records this as `dependency_kv`.
Both caches are discarded together at a slide; neither is reused across
different live market windows or normalization statistics.
Caching consumes additional memory. In the
maintainers' measurement (Kronos-small, 400 context bars, 60 forecast bars,
10 paths, on a busy machine) a forecast took about 1.2 s with the cache and
1.4 to 1.7 s without it on an RTX 4090, and about 4.5 s against about 100 s
on six CPU threads. A spot check on Kronos-small gave the same sampled paths
with and without the cache on both devices, but the cache computes the logits
along a different route, so that is not guaranteed for every request:
benchmark and compare your own checkpoint and workload before changing a
pinned setup (`python scripts/bench_forecast.py --help`). Requests are
bounded before tensor allocation; vendor workspace is not a guaranteed part
of that estimate.

For more paths than one request permits, use
`kronos_ops.forecast_chunks.forecast_in_chunks`. Its capacity calculation uses
at most `max_context` history rows, just like `forecast`; older rows do not
reduce the paths per chunk. The complete input still undergoes the predictor's
timestamp and length checks. Changing the chunk partition can change the sampled
paths even with the same request seed.

For the optional ONNX backend see [ONNX inference](onnx.md); for the
evaluation helpers in `kronos_ops` see
[Data and evaluation integrity](data-integrity.md).

### Per-layer predictor features

`Kronos.decode_s1(s1_ids, s2_ids, stamp, output_hidden_states=True)` returns
`(s1_logits, context, hidden_states)`. `hidden_states` is a tuple with one
`[batch, length, d_model]` tensor for each transformer block, in block order,
before the final RMSNorm. `context` is the final normalized representation;
`s1_logits` has shape `[batch, length, 2**s1_bits]`. The tuple excludes the
embedding input and dependency head. Tensors retain their ordinary gradient
history; use `model.eval()` and `torch.no_grad()` for frozen feature extraction.
The default `False` returns the original `(s1_logits, context)` pair, without
collecting intermediate tensors or changing arithmetic. Padding and timeframe
conditioning keep the same input contract. The ONNX backend raises
`NotImplementedError` when hidden states are requested.

This implements [issue #2](https://github.com/itskaism/kronos-next/issues/2),
with [josephway/Kronos](https://github.com/josephway/Kronos/commit/3438a2a37be5)
as the API reference. Downstream statistical heads can use existing libraries
such as scikit-learn; this option does not fit a probe or establish predictive
quality.

### Streaming path draws

`iter_forecast_chunks(predictor, df, x_timestamp, y_timestamp, pred_len,
sample_count=1000, chunk_size=16, seed=7)` yields `ForecastChunk` descriptors.
Their `forecast` is a normal `ForecastResult`; `index`, `sample_offset`,
`request_seed`, `total_samples` and `chunk_size` describe its location. Stopping
iteration stops further draws. The iterator checks the input, checkpoint,
normalization, sampling settings and ordering between chunks.

Pass that iterator to `collect_forecast_chunks` to retain all paths, or to
`summarize_forecast_chunks(chunks, kind="raw")` for a dictionary with float64
`mean` and population `variance` arrays `[batch, horizon, 6]`, `sample_count`,
`timestamps` and `metadata`. Set `kind="repaired"` for OHLC-repaired values.
The summary retains at most one chunk; it does not compute exact quantiles.

`forecast_in_chunks` uses the same iterator and preallocates its final arrays
instead of retaining every part and concatenating another copy. Its default
output limit remains **unbounded**. Set `max_output_bytes=...` on collection or
`forecast_in_chunks` to cap the combined raw/repaired output arrays. This cap
excludes temporary chunks, validation allocations and device workspace. A
single-chunk request preserves the ordinary forecast receipt. Changing chunk
size changes derived seeds and can change sampled paths.

### Measuring ordinary forecast stages

`python scripts/bench_forecast.py --device cpu --threads 1 --context 400
--horizon 60 --samples 10 --cache on --repeats 7 --profile --json` measures
the ordinary `KronosPredictor.forecast_batch` path. Specify local checkpoint
directories with `--model` and `--tokenizer` for offline use. `--random-init`
is an architecture-only smoke measurement, not trained-checkpoint evidence.

The report keeps every uninstrumented latency sample, median/p95 and repeat
count, model-loading setup time, checkpoint identities, source revision,
hardware/framework details and process/device memory scope. `--profile` adds
one separate synchronized diagnostic request: `tokenize`, first trunk
`prefill`, later trunk `decode`, `detokenize`, plus separate dependency-head,
sampling, hashing and candle-repair costs. `other_s` includes validation,
normalization, allocation, transfer and harness overhead; stage timings are
not mixed into the ordinary latency samples. CUDA synchronizes at stage
boundaries, so instrumentation changes scheduling. `--trace path.json` writes
a torch profiler trace for this additional request. Run the profiling harness
serially: temporary instrumentation is process-local.

### Repeated draws from one prepared input

`prepared = predictor.prepare(df, x_timestamp, y_timestamp, pred_len,
use_cache=True)` snapshots the validated input, normalization, timestamps and
tokenizer encoding. `predictor.prepare_batch` accepts the ordinary batch input
lists. Each `prepared.forecast(sample_count=..., seed=..., T=..., top_k=...,
top_p=...)` owns new output/generation buffers. `use_cache=True` also retains
one initial transformer/dependency prefill and copies only initialized prefix
rows for each draw. With caching off, the input and encoding are reused while
the ordinary uncached transformer route stays intact. Original input frames,
timestamps and returned arrays may be changed without changing the snapshot.

The context references the caller's original predictor; **keep its weights and
constructor configuration fixed** until the context is closed. Do not train,
mutate, or concurrently use its modules during preparation/draws. Ordinary
parameter updates, parameter replacement, dtype/device moves and predictor
context/clip/timeframe changes are checked and require a new preparation.
Arbitrary private edits, including `.data` writes, remain outside this fixed
state contract, as with `pin_checkpoint_identity()`. No weights are deep-copied
and no process-wide lock registry is added. Eval modes are temporary and each
submodule's original mode is restored. Draw workspace checks include retained
prepared tensor storage once, including full prefill capacities, before forking
new generation buffers. Use `with predictor.prepare(...) as
prepared:` or `prepared.close()` to release cached tensors. ONNX is explicitly
unsupported. New history, timestamps, horizon, timeframe or normalization
settings require a new context.

Checkpoint hashing and preparation are one-time setup costs. Compare with an
ordinary predictor using `pin_checkpoint_identity()` as well as the unpinned
API, so an encoding/prefill measurement does not attribute all hashing savings
to preparation. `scripts/bench_prepared_forecast.py` records full CPU draw
samples, setup separately, current weight hashes and exact raw-path/receipt
fingerprints against a specified source checkout. Its parity workloads include
short, sliding and truncated histories; actual checkpoint timing evidence is
recorded with every sample rather than generalized to GPUs or forecast quality.

A local CPU run on pinned Kronos-small/Tokenizer-base used 400 history rows,
16 forecast steps, four paths, one thread, one warmup and five timed draws
(PyTorch 2.13.0, Intel Xeon Platinum 8573C). Median draw latency in seconds:

| Mode | Cache off | Cache on | One-time setup, off / on |
|---|---:|---:|---:|
| Main ordinary | 17.080 | 1.054 | 0 / 0 |
| Revised ordinary | 15.755 | 0.849 | 0 / 0 |
| Main with identity pinned | 17.156 | 0.880 | 0.108 / 0.113 |
| Revised prepared input | 15.303 | 0.541 | 0.179 / 0.460 |

Both revised modes were rerun after the retained-storage budget fix.
These were sequential runs on a shared host while other CPU tests/builds ran.
The broad overlapping cache-off ranges prevent a causal speed claim; all raw
samples and loading/setup times are in
[`evidence/benchmarks/prepared-cpu.json`](../evidence/benchmarks/prepared-cpu.json).
For each cache mode, raw path bytes and complete serialized receipts matched
`main` for the measured request and six short/sliding/truncated-history cases:
42 comparisons across the three candidate modes. This establishes observed
parity on those inputs, not universal cache bit identity or forecast quality.
The evidence contains the exact command matrix and source/weight identities.

## 5. Example and visualization

For a complete, runnable script that includes data loading, prediction, and plotting, please see [`examples/prediction_example.py`](../examples/prediction_example.py).

Add `--plot` to the [local XAUUSD command](#local-xauusd-examples) to compare
observed and forecast closes from your own CSV. No bundled market plot is an
XAUUSD training result. The OHLC-only variant is
[`examples/prediction_wo_vol_example.py`](../examples/prediction_wo_vol_example.py).

## Tokenizer reconstruction audit

`kronos_ops.tokenizer_audit.audit_tokenizer(predictor, windows, timestamps,
provenance={"synthetic": False, "source": "...", "split": "train"})` accepts
raw `[windows, history, 6]` OHLCVA arrays and one ordered timestamp sequence per
window. It checks the model/tokenizer pair and calls the predictor's own
normalization helper after truncating to `max_context`. Both modules temporarily
enter eval mode; every submodule's prior mode is restored, including on failure.
Do not train or mutate their weights concurrently with this diagnostic.

The JSON-safe result records per-channel normalized/raw MAE and RMSE, clipping
and OHLC repair fractions, token frequencies/entropy, consumed-data hashes,
current checkpoint identities, and caller-declared provenance. Set
`absent_channels=("volume", "amount")` only for explicit zero sentinels; their
metrics describe missing-data placeholders. `batch_size` controls temporary
inference memory. Reconstruction on historical windows does not measure
forecasting skill, and overlapping windows repeat observations. Fit any later
representation or downstream model only on the designated training split.
