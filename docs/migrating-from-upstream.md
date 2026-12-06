# Migrating from upstream Kronos

kronos-next keeps the upstream import paths and forecasting API. Code written
for [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) should run
unchanged; this page lists where the results or the error behaviour differ.
Issue numbers refer to the upstream repository.

## What stays the same

- Imports: `from model import Kronos, KronosTokenizer, KronosPredictor`.
- Loading: `Kronos.from_pretrained(...)` and
  `KronosTokenizer.from_pretrained(...)` accept the same Hugging Face IDs and
  local directories. The checkpoints are the upstream ones.
- `KronosPredictor(model, tokenizer, device=None, max_context=512, clip=5)`.
- `predict(df, x_timestamp, y_timestamp, pred_len, T=1.0, top_k=0, top_p=0.9,
  sample_count=1, verbose=True)` returns a `pandas.DataFrame` with columns
  `open`, `high`, `low`, `close`, `volume`, `amount`, indexed by the forecast
  timestamps.
- `predict_batch(df_list, x_timestamp_list, y_timestamp_list, pred_len, ...)`
  returns a list of such DataFrames, one per series.
- Missing `volume` is filled with zeros, and missing `amount` with
  `volume * mean(OHLC)`.

Upstream snippets such as `pred_df = predictor.predict(...)` followed by
`pred_df["close"]` work as before.

## What differs

### New keyword arguments

`predict` and `predict_batch` also accept `seed`, `use_cache`, `provenance`
and, for timeframe-conditioned checkpoints, `timeframe` (or `timeframes` for a
batch). All have defaults, so existing calls are unaffected.

### Malformed input raises `ValueError`

Upstream passed many bad inputs through to PyTorch, where they failed deep in
the stack or produced numbers silently (#31, #153). kronos-next rejects them
before inference:

- `pred_len`, `sample_count` and `max_context` that are not positive integers;
  `T` that is not finite and positive; negative `top_k`; `top_p` outside
  `(0, 1]`.
- `df` with missing or duplicated price columns, or with NaN or infinite values.
- `x_timestamp` whose length differs from `df`, or `y_timestamp` whose length
  differs from `pred_len`.
- Timestamps that are not unique and increasing, forecast timestamps that do
  not start after the last context timestamp, or context and forecast
  timestamps in different timezones.
- Requests larger than 2,000,000 token slots, or above the estimated 1 GiB
  inference workspace.

If your code relied on any of these passing, fix the input.

### The mean is taken over repaired paths

Upstream averaged the raw sampled paths. kronos-next repairs each path first,
setting `high` to at least the larger of `open` and `close`, `low` to at most
the smaller, and clipping negative `volume` and `amount` to zero (#130). The
returned frame is the mean of those repaired paths, so its high and low
enclose its open and close, and its volume is not negative.

### An existing `amount` column is kept

When `volume` is missing but `amount` is present, upstream overwrote `amount`
(#229). kronos-next fills only the missing column.

### A long history is cut to `max_context`

Upstream computed the normalisation mean and standard deviation over every row
passed and tokenised every row, while the model attended only to the last
`max_context` tokens (#229). kronos-next keeps the last `max_context` rows of
each frame and its timestamps before anything is computed. A history within
`max_context` is unchanged.

### Checkpoint loading errors name the checkpoint

`from_pretrained` on a folder without `config.json`, on a Hub id that was never
downloaded, or with the config of the other class, failed upstream with
"`__init__()` missing 16 required positional arguments" (#11 and thirteen other
issues). It now raises `FileNotFoundError` naming the checkpoint and the
settings that were not found. A local path that does not exist is still
rejected by `huggingface_hub` as an invalid repository id.

### Checkpoints must fit the class and each other

The fine-tuning scripts, the examples and the web UI load checkpoints with
`strict=True`, so a checkpoint whose weights do not fit the model class fails
instead of loading partly initialised. They also refuse a predictor and a
tokenizer with different token widths, and a released pair that does not
belong together, such as Kronos-small with Kronos-Tokenizer-2k. Calling
`from_pretrained` yourself behaves as upstream does unless you pass
`strict=True`.

### Inference runs in eval mode

Upstream never called `.eval()`, so dropout could stay active during
forecasting depending on how the model was loaded (#415). kronos-next switches
the model and tokenizer to eval mode for each forecast and restores each
submodule's previous mode afterwards, including when the forecast fails.

### Sampling follows its arguments

- With both `top_k` and `top_p` set, upstream applied only top-k. Both filters
  now apply, top-k first (upstream PRs #262, #431).
- `top_k=None` or `top_p=None` disables that filter instead of raising.
- Filtering no longer modifies the logits tensor in place (upstream PR #244).
- `seed` gives the request its own random stream. Without it, a fresh seed is
  drawn for each request.

### Model corrections change outputs

The dependency-layer cross-attention is causal in eval mode (#199), a single
`decode_s2` query takes the rotary positions of the key suffix (#423), and
`key_padding_mask` follows the PyTorch convention (#427). These corrections can
change forecasts from the same weights, so do not expect output identical to
upstream even with the same random draws.

## Getting the sample paths

`predict` hides the individual paths behind their mean. `forecast` and
`forecast_batch` take the same arguments as `predict` and `predict_batch` and
return a [`ForecastResult`](../model/forecast.py):

```python
result = predictor.forecast(df=x_df, x_timestamp=x_timestamp, y_timestamp=y_timestamp,
                            pred_len=pred_len, sample_count=10, seed=7)

result.raw_paths                              # [series, path, step, 6] as sampled
result.repaired_paths                         # the same after per-path repair
result.mean_frame(kind="repaired")            # what predict returns for this seed
result.quantile_frame(0.9)                    # empirical 90% quantile of raw paths
result.volatility()                           # per-path volatility of close returns
result.first_touch(lower=1900.0, upper=2000.0)  # first bar to touch either level
result.metadata["sampling"]["seed"]           # the seed actually used
```

For a batch, pass `batch_index` to `mean_frame` and `quantile_frame`.
`to_dict()` and `ForecastResult.from_dict()` round-trip the result through
JSON. More in [Making forecasts](forecasting.md).
