<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/hero-dark.svg">
    <img alt="kronos-next" src="assets/brand/hero-light.svg" width="720">
  </picture>
</p>

<p align="center">
  Forecast financial candlestick (K-line) series with the Kronos foundation
  model, with corrected sampling, attention and fine-tuning code.
</p>

<p align="center">
  <a href="https://github.com/itskaism/kronos-next/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/itskaism/kronos-next/actions/workflows/tests.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-blue"></a>
  <img alt="Python 3.11, 3.12 and 3.13" src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue">
</p>

<p align="center">
  A community continuation of <a href="https://github.com/shiyu-coder/Kronos">Kronos</a>
  by Yu Shi, Zongliang Fu, Shuo Chen, Bohan Zhao, Wei Xu, Changshui Zhang and
  Jian Li (<a href="https://arxiv.org/abs/2508.02739">paper</a>).
  Not affiliated with the original authors.
</p>

> [!IMPORTANT]
> This is research software. Nothing here is investment advice or evidence of
> a profitable trading strategy. In the maintainers' own evaluation on XAUUSD
> (gold) bars, untouched Kronos-small forecasting six bars ahead had a higher
> terminal-close mean absolute error than a last-close (persistence) forecast
> on all nine timeframes from M1 to MN1, over 1,554 forecast origins in 2025.
> In later fine-tuning experiments on the same origins, the best variants
> reached 1.02 to 1.03 times the persistence error, and none beat persistence
> significantly. Details:
> [training and evaluation record](docs/research/2026-10-25-pretrained-gpu-training.md#what-the-audit-found).

## Why this repository exists

As of 2026-12-06, the last commit to
[shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) is from
2026-04-13, and 223 of its 311 issues and 79 of its 113 pull requests are open.
Several open issues report defects in sampling, attention and fine-tuning that
change forecasts or training results. Some open pull requests that claim to
fix bugs would introduce new ones, such as removing the causal mask from
training-time cross-attention.

This repository starts from upstream `master` with its full history, fixes
many of those defects, and accepts contributions. The model architecture,
the paper and the released checkpoints belong to the upstream authors. This
repository has not trained a new foundation model.

## Run a forecast on a cloud GPU

In a Linux terminal with an NVIDIA GPU enabled, a compatible CUDA driver and
[uv](https://docs.astral.sh/uv/) installed, run:

```bash
uvx --python 3.12 --from git+https://github.com/itskaism/kronos-next kronos-forecast
```

The first run downloads PyTorch and the public Kronos-small checkpoints. It
uses the GPU to forecast six hourly candles from **synthetic demo bars** and
prints them as CSV. No checkout or provider API key is needed. The command
does not rent a GPU, stop the machine or fall back to CPU.

For your own bars, append `--csv bars.csv --freq 1h --steps 6`. The CSV needs
`timestamps,open,high,low,close`; `volume` and `amount` are optional. For a
market with session breaks, use `--csv bars.csv --future sessions.csv` instead:
the `timestamps` column in that file lists the exact forecast times.

With the optional [native wheel](rust/README.md) installed in the same environment,
`kronos-forecast --backend native` runs the same greedy GPU forecast and writes
the same CSV columns. It uses the pinned Kronos-small pair and accepts the same
calendar arguments. Without the wheel it exits rather than switching engines.

## Install

Python 3.11, 3.12 or 3.13. The package is not on PyPI; install it from source with
[uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/itskaism/kronos-next.git
cd kronos-next
uv sync --frozen
```

`pip install .` in a virtual environment also works; `uv sync --frozen`
additionally pins every transitive dependency to the versions CI tests. Optional
extras: `uv sync --frozen --extra onnx` for the ONNX backend,
`--extra webui` for the web UI, `--extra plotting` for Matplotlib examples,
and `--all-extras` for development. Use `kronos_next` for the public model
imports; the existing `model`, `kronos_ops` and `finetune_csv` packages remain
available. See the [package contract](docs/package-contract.md).

Fine-tuning needs CUDA; follow the [CSV training guide](finetune_csv/README.md).
If you manage the rental yourself, the [Vast.ai guide](docs/cloud-gpu-vast.md)
covers starting and releasing an instance separately from running Kronos.

Inference runs on CPU, CUDA or Apple MPS. `from_pretrained` downloads weights
from Hugging Face when they are not cached. For offline use, local folders and
mirrors, see [Loading checkpoints](docs/loading-checkpoints.md).

## Quick start

`predict` takes the same arguments and returns the same DataFrame as upstream
Kronos: columns `open`, `high`, `low`, `close`, `volume`, `amount`, indexed by
the forecast timestamps. Bring your own bars; `volume` and `amount` are
optional.

```python
import pandas as pd
from model import Kronos, KronosTokenizer, KronosPredictor

tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
predictor = KronosPredictor(model, tokenizer, max_context=512)

df = pd.read_csv("your_bars.csv", parse_dates=["timestamps"])
lookback, pred_len = 400, 120
x_df = df.loc[:lookback - 1, ["open", "high", "low", "close", "volume", "amount"]]
x_timestamp = df.loc[:lookback - 1, "timestamps"]
y_timestamp = df.loc[lookback:lookback + pred_len - 1, "timestamps"]

pred_df = predictor.predict(df=x_df, x_timestamp=x_timestamp, y_timestamp=y_timestamp,
                            pred_len=pred_len, T=1.0, top_p=0.9, sample_count=1)
print(pred_df.head())
```

The returned frame is the mean over the sampled paths. To keep the paths,
call `forecast` with the same arguments. It returns a `ForecastResult`:

```python
result = predictor.forecast(df=x_df, x_timestamp=x_timestamp, y_timestamp=y_timestamp,
                            pred_len=pred_len, T=0.6, top_p=0.9, sample_count=10, seed=7)
print(result.raw_paths.shape)               # (1, 10, 120, 6): series, path, step, column
low = result.quantile_frame(0.1)            # empirical 10% quantile of the raw paths
high = result.quantile_frame(0.9)
point = result.mean_frame(kind="repaired")  # what predict returns for the same seed
```

`predict_batch` and `forecast_batch` do the same for a list of series of equal
length. Quantiles from the paths are empirical, not calibrated coverage.
[docs/forecasting.md](docs/forecasting.md) covers seeds, provenance metadata,
timeframe-conditioned checkpoints and the KV cache;
[docs/migrating-from-upstream.md](docs/migrating-from-upstream.md) lists what
behaves differently from upstream code.

## What changed from upstream

Issue and pull request numbers refer to
[shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos).

| Change | Upstream reports | Code |
|---|---|---|
| Inference runs in eval mode, so dropout is off; previous train/eval modes are restored afterwards | #415, #55; PRs #382, #407, #431, #433 | `model/kronos.py` |
| Top-k and top-p both apply when both are set; `None` disables a filter; the caller's logits are not modified | PRs #262, #431, #351, #238, #244 | `model/kronos.py` |
| Dependency-layer cross-attention is causal in eval mode as well as training mode | #199 | `model/module.py` |
| A single query in `decode_s2` takes the rotary positions of the key suffix instead of position 0 | #423 | `model/module.py` |
| `key_padding_mask` (True means padding) is converted to the allow-mask that SDPA expects | #427 | `model/module.py` |
| BSQ quantizer computes token indices before scaling and returns the right number of gradients | #295 | `model/module.py` |
| The rotary cos/sin cache is rebuilt after the model moves to another device | PR #410 | `model/module.py` |
| The rotary cache hands each caller the table of its own length, so concurrent forecasts of different lengths no longer share one | | `model/module.py` |
| CSV fine-tuning normalises each window with lookback statistics only (upstream fixed only the Qlib dataset) | #84, #227, #228; PR #263 | `finetune_csv/preprocessing.py` |
| The Qlib backtest signal uses de-normalised returns over the forecast horizon | #28, #85 | `finetune/qlib_signal.py` |
| Malformed requests raise `ValueError`: lengths, sampling parameters, timestamp order and timezone, NaN or infinite values | #31, #153 | `model/kronos.py` |
| An existing `amount` column is kept when `volume` is missing | #229 | `model/kronos.py` |
| A history longer than `max_context` is cut to its last `max_context` rows before normalisation and tokenisation | #229 | `model/kronos.py` |
| A checkpoint whose `config.json` is not found (a folder without it, a Hub id that was never downloaded, the other class's checkpoint) raises `FileNotFoundError` naming it, instead of "missing 16 required positional arguments" | #11, #17, #47, #62, #103, #113, #122, #123, #146, #164, #165, #180, #195, #240 | `model/kronos.py` |
| Checkpoints load strictly, so one that does not fit the model class fails instead of loading with random weights; a predictor and a tokenizer with different token widths, or a released pair that does not belong together, are refused | | `kronos_ops/checkpoint_pairing.py` |
| `calc_time_stamps` accepts a `DatetimeIndex` | PRs #412, #431 | `model/kronos.py` |
| Importing `model.kronos` no longer appends `"../"` to `sys.path` | PR #245 | `model/kronos.py` |
| Each sampled path is repaired before averaging: high and low enclose open and close, volume and amount are not negative; raw paths stay available | #130 | `model/kronos.py` |
| Sample paths, quantiles and per-path statistics through `forecast` and `ForecastResult` | #5, #24, #125, #375 | `model/forecast.py` |
| Any number of sample paths for one series, drawn in chunks under the memory bound with recorded chunk seeds | | `kronos_ops/forecast_chunks.py` |
| A forecast's checks report how many sampled bars were not valid candles, how many prices were at or below zero, and whether the paths agree | #130 | `kronos_ops/forecast_checks.py` |
| A `seed` argument gives each request its own sampling stream | #38 | `model/kronos.py` |
| Opt-in KV cache (`use_cache=True`), off by default | #217, #230 | `model/kronos.py` |
| Faster cached decoding with unchanged results: rotary tables are no longer rebuilt every step, and a single decoding query skips the all-visible mask | | `model/module.py` |
| Comet is imported only when `use_comet` is set | PR #390 | `finetune/train_predictor.py` |
| Qlib datasets and predictions are stored as data-only `.npz` files instead of pickle; old `.pkl` files are refused | #216, #377; PR #249 | `finetune/qlib_frames.py` |
| Tokenizer gradient accumulation on several GPUs all-reduces once per optimizer step | | `finetune/utils/training_utils.py` |
| Qlib preprocessing takes one instrument at a time instead of densifying the whole universe | #161; PR #361 | `finetune/qlib_data_preprocess.py` |
| The Qlib backtest raises a clear error when the test split holds no complete window | #107, #158 | `finetune/qlib_test.py` |
| The CSV trainer finds the tokenizer it just trained when `base_save_path` or `tokenizer_save_name` is customised | PR #413 | `finetune_csv/config_loader.py` |
| CSV configs are refused when `lookback_window + predict_window + 1` exceeds `max_context`; the shipped XAUUSD lookback is 463 | PR #358 | `finetune_csv/config_loader.py` |
| Both tokenizer trainers pass the configured AdamW betas | | `finetune/train_tokenizer.py` |
| A failed multi-GPU sequential run exits instead of waiting at a barrier | | `finetune_csv/train_sequential.py` |
| The single-file CSV trainer gives validation and test windows the context rows that precede the split, so every bar after a boundary can be scored; those rows are never scored themselves | | `finetune_csv/finetune_base_model.py` |
| The CSV dataset builds each item from arrays made once instead of a pandas selection per item; items are unchanged | | `finetune_csv/finetune_base_model.py` |
| A `--config` save location reaches the derived Qlib checkpoint paths | PR #225 | `finetune/utils/exact_resume.py` |
| Multi-GPU runs allow a collective to wait two hours instead of PyTorch's ten minutes (`KRONOS_DDP_TIMEOUT_MINUTES`) | | `finetune/utils/training_utils.py` |
| Training logs: total training time counts from the start of training; the model size no longer prints `1000.0K` | PRs #402, #430 | `finetune/utils/training_utils.py` |
| Web UI future bars skip weekdays and times of day at which the loaded series never trades | #80; PR #342 | `webui/windowing.py` |
| Web UI loads Kronos-small and Tokenizer-base at pinned Hub revisions | | `webui/app.py` |
| Web UI passes at most `max_context` rows to the model, never shows a forecast under another dataset, announces its busy state to screen readers and preselects the accelerator the machine has | #229; PR #384 | `webui/` |
| The web UI start script installs nothing, and the launcher exits with an error status when it cannot start | | `webui/start.sh`, `webui/run.py` |
| Web UI binds to localhost with debug off, enables CORS only for configured origins and keeps file access inside its data directory; it has no authentication | #378 | `webui/` |
| ONNX export and a CPU inference backend | | [docs/onnx.md](docs/onnx.md) |
| CUDA fine-tuning with exact resume, selected-best export and predictor LoRA | | [docs/finetune-qlib.md](docs/finetune-qlib.md) |
| Evaluation helpers: point-in-time checks, purged splits, paired evaluation, train-only calibration | | [docs/data-integrity.md](docs/data-integrity.md) |
| Optional Dukascopy connector and local XAUUSD research workflow | | [docs/data-dukascopy.md](docs/data-dukascopy.md) |

The attention, rotary-position and sampling fixes can change forecasts from
the same upstream weights, so do not expect output identical to upstream.

## Models and checkpoints

kronos-next uses the upstream checkpoints from the
[NeoQuasar collection](https://huggingface.co/NeoQuasar) on Hugging Face. It
publishes no new pretrained weights.

| Upstream model | Tokenizer | Context length | Parameters | Weights |
|---|---|---:|---:|---|
| Kronos-mini | [Tokenizer-2k](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-2k) | 2048 | 4.1M | [Kronos-mini](https://huggingface.co/NeoQuasar/Kronos-mini) |
| Kronos-small | [Tokenizer-base](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base) | 512 | 24.7M | [Kronos-small](https://huggingface.co/NeoQuasar/Kronos-small) |
| Kronos-base | [Tokenizer-base](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base) | 512 | 102.3M | [Kronos-base](https://huggingface.co/NeoQuasar/Kronos-base) |

Kronos-large is not available: its weights are not public upstream, and this
repository does not have them.

## Known limits

These are the questions upstream users ask most often. Numbers in parentheses
are issues in the upstream repository.

**Forecasts are not a profit signal.** Direction accuracy near 50% is the
normal zero-shot result; the upstream owner said as much (#35, #50, #68), and
users who measured it independently found the same (#299, #354, #375, #387).
In the maintainers' H1 XAUUSD holdout, direction accuracy was 49.3% to 50.8%.
Compare any result with a last-close (persistence) forecast, and prefer IC,
RankIC and interval coverage over hit rate (#75).

**The model tends to predict reversals.** It often forecasts a fall after a
rise and a rise after a fall, and it does worst in trends (#33, #46, #156,
#215, #422).

**Forecasts are random samples.** Two runs give different paths unless you
pass the same `seed`. The paper's settings are `T=0.6`, `top_p=0.9` and 10
samples (#10, #179). Averaging smooths the paths: in one of the maintainers'
measurements, the standard deviation of log price changes fell from 0.0320
for one path to 0.0080 for the mean of 30. Do not measure risk on the mean
that `predict` returns; use the paths from `forecast` (#375, PR #395,
[measurement](docs/model-research-decision.md)). One call draws only as many
paths as fit a 1 GiB workspace estimate: at a 512-bar context, 42 for
Kronos-small and 19 for Kronos-base. `kronos_ops.forecast_chunks.forecast_in_chunks`
draws more in several calls and records the chunk seeds.

**Backtests before mid-2024 are in-sample.** The upstream paper
[reports pretraining data through June 2024](https://arxiv.org/html/2508.02739v1),
the owner's statements about the cutoff differ (#117, #204, #265), and the
pretraining data has not been released (#1, #100). Treat earlier periods as
seen by the model.

**Kronos-large cannot be downloaded.** See
[Models and checkpoints](#models-and-checkpoints).

**The input contract is narrow.** Required columns are `open`, `high`, `low`
and `close`; missing `volume` is filled with zeros and missing `amount` with
`volume * mean(OHLC)`. Kronos-small and Kronos-base see at most 512 bars of
context, Kronos-mini 2048 (#92, #115, #159, #181). The model reads exactly
these six features; extra features need retraining (#144, #210). Timestamps
must be real bar times. To forecast beyond the last bar, build `y_timestamp`
yourself from the instrument's trading calendar, skipping closed sessions; it
must start after the last context timestamp, in the same timezone (#39, #77,
#82, #102, #186, #218, #220). The web UI skips weekdays and times of day at
which the loaded bars never trade, but it knows no holidays (#80).

**Lower training loss does not mean better forecasts.** In one of the
maintainers' XAUUSD runs, training token loss fell from 1.8381 to 1.3841
while validation loss rose from 1.6372 to 2.0469, and LoRA fine-tuning on H1
bars raised holdout MAE by 5.68% to 6.31%
([record](docs/research/2026-10-25-pretrained-gpu-training.md)). Small
single-asset datasets overfit within an epoch (#67, #94, #98, #355). A
fine-tuned tokenizer needs a predictor fine-tuned on its tokens (#200). The
tokenizer loss can be negative because its entropy term subtracts the
codebook entropy (#81, #104, #131).

## Fine-tuning

Two pipelines are included, both CUDA-only with exact resume:

- [CSV fine-tuning](finetune_csv/README.md) for your own bars, with an
  XAUUSD configuration as the main example.
- [Qlib fine-tuning](docs/finetune-qlib.md) for the upstream Chinese A-share
  demonstration with a top-K backtest.

The repository distributes no market data and no locally trained weights.
Use data you are licensed to train on. The CSV pipeline requires you to
declare the feed, quote basis, timezone, bar timestamp convention and which
features are observed.

## Web UI

Install the `webui` extra, then run `cd webui && uv run python run.py`. It listens on
`127.0.0.1:7070` and has no authentication, so do not expose it on a shared
network. See [webui/README.md](webui/README.md).

## Documentation

[docs/README.md](docs/README.md) indexes the guides for forecasting, loading
checkpoints, ONNX, fine-tuning and data connectors, and the maintainers'
research records.

## Roadmap

kronos-next is moving to Rust, one part at a time, starting with the
inference engine. The Python implementation stays the reference until the
Rust part that replaces it passes parity tests on the pinned checkpoints. The
order and the rules are in the
[roadmap issue](https://github.com/itskaism/kronos-next/issues/13).

The first part is in [`rust/`](rust/README.md): an inference engine on
libtorch that reproduces `KronosPredictor.forecast` for one series on the
pinned checkpoints, bit for bit on CUDA in the maintainers' parity run, with
the same optional KV cache. CI builds it on a CPU-only libtorch and checks it
against the Python engine.

## Contributing

Bug reports, fixes and evaluations are welcome. Read
[CONTRIBUTING.md](CONTRIBUTING.md) first: it has the test command, the rules
for pull requests, and what a claim about forecast quality must include.
Ask questions in [Discussions](https://github.com/itskaism/kronos-next/discussions).
Report security problems privately as described in [SECURITY.md](SECURITY.md).

## Citation

If you use Kronos in research, cite the upstream paper:

```
@misc{shi2025kronos,
      title={Kronos: A Foundation Model for the Language of Financial Markets},
      author={Yu Shi and Zongliang Fu and Shuo Chen and Bohan Zhao and Wei Xu and Changshui Zhang and Jian Li},
      year={2025},
      eprint={2508.02739},
      archivePrefix={arXiv},
      primaryClass={q-fin.ST},
      url={https://arxiv.org/abs/2508.02739},
}
```

[CITATION.cff](CITATION.cff) also lists this repository as software.

## Licence

[MIT](LICENSE). The licence keeps the upstream copyright of ShiYu (2025) and
of Yue Zhao (2024) for the binary spherical quantizer, and adds the
kronos-next contributors (2026).

kronos-next is not affiliated with the original Kronos authors, nor with UKG
Inc., whose Kronos® products are unrelated to this project.
