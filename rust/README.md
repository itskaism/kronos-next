# kronos-engine: a Rust inference engine for kronos-next

This folder holds the first increment of the Rust inference engine planned in the roadmap
(repository issue 13). The Python package of this repository stays the reference: the Rust engine
reproduces `KronosPredictor.forecast` and is checked against it on the pinned checkpoints of
`evidence/checkpoint-manifest.json` (Kronos-small and Kronos-Tokenizer-base).

It runs on libtorch through the [`tch`](https://crates.io/crates/tch) crate. That route was chosen
after probes of four Rust routes: only libtorch matched this repository's forecasts and ran faster
than Python on the GPU; candle was 10 to 13 times slower per operation on the shapes of
Kronos-small, ONNX Runtime was twice as slow per step on the GPU, and NVIDIA's cuda-rust is a
kernel tool at an early stage.

## Layout

| Path | Content |
|---|---|
| `kronos-engine/` | Library: checkpoint loading, tokenizer, predictor, sampler, forecast loop |
| `kronos-engine/tests/parity.rs` | Parity tests against golden tensors of the Python engine |
| `kronos-cli/` | `kronos-rs` binary: `forecast` and `bench` |
| `parity/make_goldens.py` | Writes the golden tensors with this repository's Python package |
| `parity/bench_python.py` | Times the Python engine on the request that `kronos-rs bench` times |
| `THIRD_PARTY_NOTICES.md` | Licence of the code adapted from `ian-p-johnson/rusty_kronos` |

## What works

- Strict loading of a checkpoint folder (`config.json` and `model.safetensors`): a missing, extra
  or misshapen tensor is an error, and a tokenizer whose token widths differ from the model's is
  refused.
- `KronosTokenizer.encode` and `decode` with `half=True`.
- The `Kronos` predictor in eval mode: hierarchical token embedding, calendar embedding, the
  transformer trunk with rotary positions, `decode_s1`, `decode_s1_last`, and `decode_s2` through
  the dependency-aware layer with causal cross-attention and the key-suffix rotary positions of a
  single query.
- The `KronosPredictor.forecast` path for one series: history cut to its last `max_context` rows,
  float32 normalisation (mean and population std reproduce numpy's pairwise float32 sums), clipping,
  the autoregressive loop with the sliding window, decoding, de-normalisation, per-path candle repair
  and the mean over paths. Missing `volume` and `amount` are imputed as in Python.
- Sampling with temperature, top-k and top-p, both filters together, as in
  `top_k_top_p_filtering` and `sample_from_logits`.
- Request checks: lengths, sampling parameters, increasing timestamps with the forecast after the
  context, finite values, the 2,000,000 token-slot bound and the 1 GiB workspace bound.
- CPU and CUDA.

## Not done yet: gaps against the Python engine

| Python feature | State in Rust |
|---|---|
| KV cache (`use_cache=True`) | Not ported. Every step recomputes the window, as Python does by default. On the CPU, Python with its cache was about 8 times faster than either engine without it (see Benchmark). |
| Several series per request (`forecast_batch`, `predict_batch`) | One series with any number of paths. |
| Timeframe-conditioned checkpoints (`timeframes` in `config.json`) | Refused at load. |
| `torch.multinomial` with a seeded torch generator | Replaced by an inverse-CDF draw fed by SplitMix64 uniforms. The same seed gives other paths than Python; the distribution is the same (see Parity). |
| `ForecastResult`: quantiles, per-path statistics, checks, metadata and provenance hashes | Only raw paths, repaired paths, the mean over paths, the sampled token ids and the normalisation statistics. |
| Chunked path generation (`kronos_ops/forecast_chunks.py`) | Not ported. |
| ONNX backend | Not ported; this engine runs libtorch only. |
| pandas inputs with timezones | The engine takes wall-clock seconds. The CLI accepts consistently naive or UTC whole-second timestamps; other offsets and mixed clocks are rejected. |
| Python bindings | None yet. |
| Other checkpoints (Kronos-mini, Kronos-base) | Not tested. |
| Fine-tuning | Out of scope: training stays in PyTorch. |

The GPU loop is limited by per-operation launch overhead rather than arithmetic: one path takes
most of the time of ten paths (measured below). Fusing the rotary step, caching rotary tables per
length, a KV cache and CUDA graphs are the next candidates.

## Known dependency advisories

`tch` 0.24.0 depends on `zip` 0.6.6, which has two published advisories
(GHSA-8hxf-qr8p-62x4 and GHSA-m665-v7pm-7grj, fixed in `zip` 9.0.0 and 9.0.5). `tch` uses `zip`
only to read and write `.npz` archives (`tensor/npy.rs`), and `torch-sys` uses it only to unpack a
libtorch download behind the `download-libtorch` feature, which this workspace does not enable.
`kronos-engine` and `kronos-rs` never open a zip archive: they read `config.json`,
`model.safetensors` and a CSV. The advisories therefore do not apply to what this engine parses,
but the vulnerable code is linked. A program that calls `tch`'s `.npz` functions itself on
untrusted files is exposed. The dependency goes away when the engine moves to a `tch` release
built on a fixed `zip`.

## Build

Requirements:

- Rust stable; this increment was built and tested with rustc 1.96.0.
- libtorch **2.11.0** exactly: `tch` 0.24.0 is pinned in `Cargo.toml`, and its `torch-sys` refuses
  any other libtorch version at build time. The project environment (`.venv`) has torch 2.13, which
  does not fit; use a separate one.

The tested way to get libtorch is the PyTorch wheel in its own virtual environment, outside the
repository (about 4.6 GB with the CUDA libraries):

```bash
python3.12 -m venv <torch211-env>
<torch211-env>/bin/pip install torch==2.11.0
export LIBTORCH=<torch211-env>/lib/python3.12/site-packages/torch
unset LIBTORCH_USE_PYTORCH
```

`LIBTORCH` names the folder that holds libtorch's `lib/` and `include/`. Leave
`LIBTORCH_USE_PYTORCH` unset: with it, `torch-sys` asks the `python3` on `PATH` for its torch, which
is usually not 2.11.0. The build scripts add libtorch's `lib/` to the runtime search path of the
binaries and tests, and keep `libtorch_cuda` linked so that libtorch registers its CUDA kernels; no
`LD_LIBRARY_PATH` is needed. A CPU-only libtorch also builds in principle (CUDA is then simply not
available); the CPU-only 2.11.0 wheel is covered by the library and CLI unit tests.

```bash
cd rust
cargo build --release -j 8
```

Build output goes to `rust/target/`, which git ignores. Nothing under `rust/` contains weights or
binaries.

## Forecast from the command line

```bash
target/release/kronos-rs forecast --model <Kronos-small dir> --tokenizer <Kronos-Tokenizer-base dir> \
  --data bars.csv --pred-len 60 --samples 10 --top-p 0.9 --seed 7 --out forecast.csv
```

The CSV needs a header with a timestamp column (`timestamps`, `timestamp`, `date` or `time`) and
`open`, `high`, `low`, `close`; `volume` and `amount` are optional. `--history-rows N` uses the first
`N` rows as history; later rows only supply the forecast timestamps, and beyond the file they
continue with the last spacing (or `--step-seconds`). The output is the mean over the repaired
paths; `--paths-out` writes every raw path. `kronos-rs --help` lists all options.

CSV timestamps must be valid Gregorian dates (`YYYY-MM-DD`) or date-times with a space or `T`
and `HH:MM[:SS]`. All rows must use the same clock: either timezone-naive, or UTC marked with
`Z`/`+00:00`. UTC outputs keep a `Z` suffix. The parser rejects nonzero offsets, mixed naive/UTC
rows, leap seconds, invalid dates such as February 30, and nonzero fractional seconds. Zero-only
fractions are accepted without precision loss. Convert the entire dataset to the intended calendar
before inference if another timezone is required; silently discarding an offset changes timestamp
meaning, and silently converting to UTC changes the Python reference's local calendar features.
Timestamp extrapolation still uses a fixed step; it does not supply an exchange holiday calendar.

The checkpoint folders are those of the local Hugging Face cache (for example the snapshot folders
of `NeoQuasar/Kronos-small` and `NeoQuasar/Kronos-Tokenizer-base` at the revisions of
`evidence/checkpoint-manifest.json`) or any folder with `config.json` and `model.safetensors`.

## Parity tests

`.github/workflows/rust.yml` runs the CPU library/CLI tests, formatting and Clippy,
then generates reference tensors from an independently verified temporary
checkpoint snapshot and compares Rust against them. It uses Rust 1.96.0 and a
separate CPU-only torch 2.11.0 installation for the `tch` ABI; the Python reference
keeps the repository's frozen dependency lock. Only the verification receipt is
uploaded, not model weights. CUDA remains a separately executed device check.

1. Write the golden tensors with the project environment (CPU, and CUDA when available). The script
   reads the pinned checkpoint revisions from the local Hugging Face cache only and checks the
   SHA-256 of `config.json` and `model.safetensors` against the manifest:

   ```bash
   HF_HUB_OFFLINE=1 .venv/bin/python rust/parity/make_goldens.py --out rust/target/parity-goldens
   ```

2. Run the tests (the goldens folder is `KRONOS_GOLDEN_DIR`, by default `rust/target/parity-goldens`;
   the parity tests fail with an instruction when it is missing):

   ```bash
   cd rust
   cargo test --release -j 8 -- --nocapture --test-threads=1
   ```

Every comparison prints its name, shape, maximum absolute difference and tolerance. Token ids,
calendar stamps and normalisation statistics must be equal; float tensors pass when
`|rust - python| <= atol + rtol * |python|` everywhere, with `atol 1e-4, rtol 1e-5` for decoded
values, context and logits, `atol 1e-6` for sampling probabilities, and `atol 1e-3, rtol 1e-5` for
de-normalised forecasts (prices near 2000, amounts near 3e5). Each device the goldens cover is
tested on the same device.

What the goldens contain, for synthetic bars (`tests/data/synthetic_financial.py`):

- Components: the normalised 400-bar context and its stamps exactly as `KronosPredictor` hands them
  to `auto_regressive_inference`; tokenizer ids and decode; `decode_s1` logits and context;
  `decode_s2` logits for one query token and for a full-length query.
- Sampler: fixed logits `[64, 1024]` and uniforms; for five settings of temperature, top-k and top-p,
  the probabilities `sample_from_logits` draws from and the ids of an inverse-CDF draw.
- Forecasts through `KronosPredictor.forecast`:
  - `greedy_400`: 400 bars of history, `top_k=1`, one path (60 bars on CUDA, 16 on the CPU). The
    repository sampler runs unchanged; with one token left the torch generator does not matter.
  - `uniform_400`: 400 bars, `T=1.0, top_k=0, top_p=0.9`, 10 paths of 60 bars on CUDA (4 paths of 8
    bars on the CPU). `torch.multinomial` is replaced by the inverse-CDF draw over the repository's
    own filtered probabilities, fed with recorded uniforms; the Rust engine replays the same
    uniforms. Everything else is the repository code path.
  - `greedy_slide`: 520 bars of history with `max_context=512`, so the history is cut and the
    window slides at every step (8 bars on CUDA, 4 on the CPU).

Random sampling is not compared bit for bit across the two random generators. It is covered twice:
by feeding the same uniform numbers to both sides (`uniform_400` and the sampler goldens), and by a
statistical test of the Rust generator (`sampling::tests::sampled_frequencies_follow_filtered_probabilities`:
200,000 draws, chi-square against the filtered probabilities below the bound of the upper 1e-6
quantile).

Negative controls, each of which must fail its comparison: one context token changed (position
200) against the `s1_logits` golden; other uniforms against the sampler ids; the last close raised
by 1% against the `greedy_400` forecast; and, in the statistical test, the same draws against the
probabilities of temperature 1.1.

### Results

Measured on 2026-12-06 with an NVIDIA GeForce RTX 4090 and an Intel Core i9-13900K under WSL2;
goldens from Python 3.12.3, torch 2.13.0+cu130 and numpy 1.26.4; Rust against libtorch 2.11.0
(the cu130 wheel). Checkpoints: Kronos-small revision `901c26c1`, Kronos-Tokenizer-base revision
`0e011738`, hashes as in the manifest.

In the run recorded below every compared tensor was equal on both devices: the maximum absolute
difference was 0 for all of them, well inside the tolerances, which leave room for other libtorch
builds and hardware.

On the CPU that equality depends on the thread count, because libtorch's float results change with
the number of threads. A repeat of the tests with two CPU threads against the same goldens still
passed, with these largest differences: 8.1e-6 on `s1_logits`, 7.6e-6 on `s2_logits_full`, and
3.1e-2 on de-normalised forecast values near 3e5; token ids and normalisation statistics stayed
equal. On CUDA the differences were 0 in both runs.

| Golden | Shape (CUDA; CPU where it differs) | Max abs difference, CPU and CUDA |
|---|---|---|
| calendar stamps `x_stamp` | [1, 400, 5] | 0 |
| tokenizer `s1_ids`, `s2_ids` | [1, 400] each | 0 |
| tokenizer `decoded` | [1, 400, 6] | 0 |
| `decode_s1` `s1_logits` | [1, 400, 1024] | 0 |
| `decode_s1` `context` | [1, 400, 512] | 0 |
| `decode_s2` `s2_logits_query` | [1, 1, 1024] | 0 |
| `decode_s2` `s2_logits_full` | [1, 400, 1024] | 0 |
| sampler `probs_*`, five settings | [64, 1024] each | 0 |
| sampler `ids_*`, five settings | [64] each | 0 |
| forecasts `norm_mean`, `norm_std` | [6] each | 0 |
| forecasts `x_norm` | [1, 400, 6]; `greedy_slide` [1, 512, 6] | 0 |
| `greedy_400` `s1_tokens`, `s2_tokens`; `raw`, `repaired` | [60, 1]; [1, 60, 6] (CPU [16, 1]; [1, 16, 6]) | 0 |
| `uniform_400` `s1_tokens`, `s2_tokens`; `raw`, `repaired` | [60, 10]; [10, 60, 6] (CPU [8, 4]; [4, 8, 6]) | 0 |
| `greedy_slide` `s1_tokens`, `s2_tokens`; `raw`, `repaired` | [8, 1]; [1, 8, 6] (CPU [4, 1]; [1, 4, 6]) | 0 |
| mean over paths of each forecast | [H, 6] | 0 |

Negative controls, all failing as intended:

| Control | Compared with | Max abs difference |
|---|---|---|
| context token 200 changed | `s1_logits` [1, 400, 1024] | 4.13 (CPU and CUDA) |
| uniforms shifted by 0.37 | `ids_plain` [64] | 797 (CPU and CUDA) |
| last close raised by 1% | `greedy_400` `raw` | 7.8e4 (CPU, [1, 16, 6]); 1.4e5 (CUDA, [1, 60, 6]) |
| same 200,000 draws against temperature 1.1 | chi-square | 2337.3 against a bound of 76.2 (the draws against their own distribution: 37.2 over 27 cells) |

One finding along the way: the first Rust normalisation summed each column sequentially and missed
Python's mean by 3.1e-2. pandas hands numpy a column-contiguous array, so numpy reduces each column
with its pairwise float32 sum; the engine now reproduces that summation and the statistics are equal.

## Benchmark

`kronos-rs bench` and `parity/bench_python.py` time the same request: Kronos-small, the first 400
synthetic bars as history, the next 60 timestamps as horizon, 10 paths, `T=1.0, top_k=0,
top_p=0.9`, seed 7, `max_context=512`, no KV cache. Both load the models once, run one warm-up
forecast and then time each forecast, synchronising the GPU before reading the clock. Python pins
the checkpoint identity first, so its per-call weight hash is not timed (the Rust engine computes
none). The timed span is the whole forecast: normalisation, encode, 60 steps, decode and
de-normalisation.

```bash
target/release/kronos-rs bench --model <dir> --tokenizer <dir> --data <goldens>/bars.csv \
  --history-rows 400 --pred-len 60 --samples 10 --top-k 0 --top-p 0.9 --seed 7 --device cuda --reps 7
HF_HUB_OFFLINE=1 .venv/bin/python rust/parity/bench_python.py --device cuda:0 --reps 7
```

Measured on 2026-12-06 between 10:52 and 10:54 UTC on a shared machine (RTX 4090, i9-13900K,
WSL2): both engines pinned to the same 6 CPU cores with 6 CPU threads (`OMP_NUM_THREADS=6`,
`taskset`), run back to back while holding one lock so that no other timing ran, under
`nice -n 10`. The 1-minute load average stayed between 34 and 41, caused by other work. 7 timed
forecasts after 1 warm-up each; Python is torch 2.13.0+cu130, Rust is libtorch 2.11.0.

| Device | Paths | Engine | Median | Min to max | Load before, after |
|---|---|---|---|---|---|
| CUDA | 10 | Rust, round 1 | **0.744 s** | 0.698 to 0.764 s | 41.0, 39.8 |
| CUDA | 10 | Python, round 1 | **1.380 s** | 1.225 to 1.567 s | 39.1, 37.9 |
| CUDA | 10 | Rust, round 2 | **0.701 s** | 0.696 to 0.802 s | 37.6, 36.5 |
| CUDA | 10 | Python, round 2 | **1.468 s** | 1.231 to 1.551 s | 38.5, 37.5 |
| CUDA | 1 | Rust | 0.796 s | 0.736 to 0.932 s | 38.2, 37.1 |
| CUDA | 1 | Python | 1.575 s | 1.397 to 1.739 s | 37.1, 34.5 |

On this request the Rust engine took about half the time of the Python engine (0.70 to 0.74 s
against 1.38 to 1.47 s, medians). One path costs as much as ten, so both loops are bound by the
per-operation overhead on the host, not by the GPU; that is also why the numbers move with the
load of the machine. They are indicative, not a controlled benchmark.

On the CPU, a shorter request (8 forecast bars instead of 60, otherwise the same) was timed the same
way, 3 timed forecasts after 1 warm-up, between 11:09 and 11:12 UTC, 6 CPU threads:

| Device | Engine | Median | Min to max | Load before, after |
|---|---|---|---|---|
| CPU | Rust (no KV cache) | 10.64 s | 9.51 to 11.33 s | 45.9, 42.1 |
| CPU | Python, `use_cache=False` | 9.74 s | 9.73 to 14.91 s | 42.1, 47.4 |
| CPU | Python, `use_cache=True` | 1.22 s | 1.21 to 1.28 s | 48.4, 47.5 |

Without the cache the two engines ran at about the same speed on the CPU (presumably because the
same libtorch arithmetic dominates there; not profiled); Python with its KV cache was about 8 times
faster on this request. Porting the cache is the first step towards a useful CPU engine.
