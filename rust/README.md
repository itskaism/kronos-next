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
- The KV cache of `use_cache=True` (`decode_s1_cached`), off by default as in Python
  (`ForecastRequest::use_cache`, `--use-cache` in `kronos-rs forecast` and `bench`). Per layer, the
  keys and values rotated at their absolute positions are kept in request-local buffers of
  `max_context` positions, and so is the normed context. The first step prefills the history window
  of the series once, with causal attention, and repeats it to every path; each later step appends
  the previous step's tokens as one row, which sees every cached key and takes no mask. Once the
  window would pass `max_context` the cache is dropped for good and every remaining step recomputes
  the window.
- With the cache on, the engine also keeps the keys and values of the dependency layer
  (`decode_s2_cached`): it projects the history window once before the prefill is repeated to the
  paths and then only the appended rows, where Python projects the whole context at every step.
  After a slide the rotary tables of the request are reused and everything else is recomputed.
  Projecting fewer rows changes float rounding: the S2 logits differ from Python's by up to 7e-6
  (see Parity), and in every golden forecast the sampled tokens stay equal.
- Sampling with temperature, top-k and top-p, both filters together, as in
  `top_k_top_p_filtering` and `sample_from_logits`.
- Request checks: lengths, sampling parameters, increasing timestamps with the forecast after the
  context, finite values, the 2,000,000 token-slot bound and the 1 GiB workspace bound.
- CPU and CUDA.

On a single-series `ForecastOutput`, `volatility(repaired)` returns one
population standard deviation of simple close returns per path. With one bar
it returns NaN; a nonpositive close is an error. `first_touch(lower, upper,
repaired)` reports the first inclusive hit of either barrier, `Both` if the
first bar hits both, and `None` for the step if neither is hit.
`excursions(reference, repaired)` returns favorable and adverse fractional
moves from a positive reference. The path choice is explicit: pass `false`
for Python's default volatility and `true` for its default barrier and excursion
statistics. These methods do not average paths or change CLI/JSON output.

The `checks` module ports `kronos_ops/forecast_checks.py` (`repair_report`,
`agreement_report`) and `kronos_ops/forecast_receipt.py:summarize_forecast` to
Rust, with convenience methods `repair_report()`, `agreement_report(&[f64])`,
and `summarize()` on `ForecastOutput`. The optional `_kronos_native` Python
extension exposes `repair_report_json`, `agreement_report_json`, and
`summarize_forecast_json` over flat `float64` path slices with explicit shapes.

## Not done yet: gaps against the Python engine

| Python feature | State in Rust |
|---|---|
| Several series per request (`forecast_batch`, `predict_batch`) | `forecast-json` executes independent series sequentially with one model load. |
| Timeframe-conditioned checkpoints (`timeframes` in `config.json`) | Explicit `--timeframe` for `forecast` and `bench`, `InferenceOptions` in Rust, or per-series `timeframe` in JSON. Numerical fixtures are not evidence of trained quality. |
| Token draws | SplitMix64 inverse-CDF by default (`--generator splitmix64`); `torch_multinomial` (`--generator torch-multinomial` in CLI or `sampling.generator` in JSON) explicitly uses the libtorch device generator for PyTorch-compatible draws. |
| `ForecastResult` | The resident binding can emit canonical per-series results with opt-in hashes of the loaded bytes and consumed input. These are not PyTorch state-dict hashes. |
| Distribution evaluation | `ForecastOutput::score_channel` takes already aligned observations and returns per-step finite-ensemble CRPS, central interval score, inclusion and width. Callers must check timestamp identities; the method does not issue a pairing receipt. |
| Chunked path generation | `Engine::visit_chunks` (`--chunk-size N` in `kronos-rs forecast`/`bench` or `chunk_size` in JSON) streams path groups under the workspace limits. Group sizes and seed derivation match Python; the generator is selected independently. |
| ONNX backend | Not ported; this engine runs libtorch only. |
| pandas inputs with timezones | The engine takes wall-clock seconds. The CLI accepts consistently naive or UTC whole-second timestamps; other offsets and mixed clocks are rejected. `NativeKronosPredictor` extracts local wall-clock whole seconds for Rust while preserving the caller's exact `DatetimeIndex` timezone on returned `ForecastResult` and `DataFrame` outputs. |
| Python bindings | `NativeForecastEngine` loads a resident Rust engine in the Python process, and `NativeKronosPredictor` provides a drop-in `KronosPredictor` interface (`predict`, `predict_batch`, `forecast`, `forecast_batch`, `pin_checkpoint_identity`, `unpin_checkpoint_identity`) over it. The subprocess client remains available for process isolation. |
| Released checkpoint pairs (Kronos-mini, small and base) | The native CLI matched Python on 24/24 greedy runs: all three pinned pairs, CPU/CUDA, cache off/on and history length 24/32 with a 32-bar window. All four timestamps, six raw channels and repaired means matched (max absolute difference after float32 CSV round-trip: 0). This does not establish stochastic equivalence or parity at other shapes. |
| Fine-tuning | Out of scope: training stays in PyTorch. |

The GPU loop is limited by per-operation launch overhead rather than arithmetic: one path takes
most of the time of ten paths, and the KV cache, which removes most of the arithmetic, barely
changes the time on the GPU (both measured below). Caching the keys and values of the dependency
layer as well made no difference on the GPU and shortened the cached CPU forecast (see Benchmark).
Fusing the rotary step and CUDA graphs are the next candidates.

## Disabled archive dependency

`tch`/`torch-sys` 0.26.0 unconditionally depend on the old ZIP API. This workspace
patches that dependency to the original, dependency-free [`zip-disabled`](zip-disabled/README.md)
compatibility crate. It rejects archive operations without parsing, decompressing,
extracting or writing archive bytes. Upstream `zip` 0.6.6, `zstd-safe` 5.0.2 and
all of their compression/encryption dependencies are absent from the lockfile;
`deny.toml` contains no advisory exceptions (issue #19). `serde_json` is at least
1.0.157, fixing RUSTSEC-2026-0649 and RUSTSEC-2026-0650 found by the fresh audit.

The engine's `config.json`/`model.safetensors` inputs and libtorch version are
unchanged. tch's NPZ functions and automatic `download-libtorch` extraction are
unsupported; provide libtorch separately as below. The upstream empty-list NPZ
writer may create an empty file and return success without any archive operation;
that is not a ZIP/NPZ file. NPY support is unaffected.

CI checks the resolved dependency graph, audits it, tests fail-closed archive
operations and exercises real safetensors checkpoints and forecast parity. This
local compatibility layer is temporary until upstream makes NPZ optional or uses
a suitable dependency; it is not a renamed copy or an advisory suppression.

## Build

Requirements:

- Rust stable; this increment was built and tested with rustc 1.96.0.
- libtorch **2.13.0** exactly: `tch` 0.26.0 is pinned in `Cargo.toml`; do not bypass
  `torch-sys`'s version check. Use the existing project environment. From the repository root:

```bash
export LIBTORCH="$(.venv/bin/python -c 'import pathlib,torch; print(pathlib.Path(torch.__file__).parent)')"
unset LIBTORCH_USE_PYTORCH
```

`LIBTORCH` names the folder that holds libtorch's `lib/` and `include/`. Leave
`LIBTORCH_USE_PYTORCH` unset so the build uses that exact folder rather than the
interpreter on `PATH`. The build scripts add libtorch's `lib/` to the runtime search path of the
binaries and tests, and keep `libtorch_cuda` linked when libtorch has it, so that libtorch
registers its CUDA kernels; no `LD_LIBRARY_PATH` is needed. A CPU-only libtorch
(`pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu`) builds and passes
the unit tests and the CPU parity tests; CI uses it. `rust/rust-toolchain.toml` pins Rust 1.96.0.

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
continue with the last spacing (or `--step-seconds`). Pass `--generator torch-multinomial` to draw
with libtorch's device-local multinomial instead of the default `--generator splitmix64`, and
`--chunk-size N` to stream draws in chunks of at most `N` paths across both `forecast` and `bench`.
The output is the mean over the repaired paths; `--paths-out` writes every raw path.
`kronos-rs --help` lists all options.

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
  `decode_s2` logits for one query token and for a full-length query; and the KV cache path
  `decode_s1_cached` on the same context: a prefill of 392 rows, four single-row appends and one
  four-row append (the branch with the causal mask), with the logits of each call and the final
  cached context.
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
  - `uniform_cross`: like `uniform_400`, but 500 bars of history and 4 paths of 20 bars on CUDA (508
    bars, 2 paths of 8 bars on the CPU), so the window reaches `max_context` during the forecast.

Every forecast case is written twice: as named, with `use_cache=False`, and as `<case>_cache` with
`use_cache=True`; the script checks in the forecast metadata that Python used the cache when asked.
With the cache, `greedy_400` and `uniform_400` append at every step after the prefill;
`greedy_slide` drops the cache right after the prefill, because its history fills `max_context`;
`uniform_cross` appends for 12 steps on CUDA (4 on the CPU), then drops the cache and recomputes
the window for the last 7 (3). For every `<case>_cache` the Rust test also runs its engine with the
cache off on the same uniforms and requires the same token ids, and the components test checks that
the cache refuses rows past its capacity.

The component test also compares the cached dependency layer (`decode_s2_cached`) after every
append with the uncached one, and its suffix and full queries with Python's S2 goldens. Unit tests
on a tiny generated checkpoint (different head widths in the trunk and the dependency layer) require
the same tokens and paths with the cache on and off, for shared prefills, multi-row appends and
windows that slide.

Random sampling is not compared bit for bit across the two random generators. It is covered twice:
by feeding the same uniform numbers to both sides (`uniform_400`, `uniform_cross` and the sampler
goldens), and by a statistical test of the Rust generator
(`sampling::tests::sampled_frequencies_follow_filtered_probabilities`: 200,000 draws, chi-square
against the filtered probabilities below the bound of the upper 1e-6 quantile).

Negative controls, each of which must fail its comparison: one context token changed (position
200) against the `s1_logits` golden; other uniforms against the sampler ids; the last close raised
by 1% against the `greedy_400` and `greedy_400_cache` forecasts; and, in the statistical test, the
same draws against the probabilities of temperature 1.1.

### Results

Measured on 2026-12-06 with an NVIDIA GeForce RTX 4090 and an Intel Core i9-13900K under WSL2;
goldens from Python 3.12.3, torch 2.13.0+cu130 and numpy 1.26.4; Rust against libtorch 2.11.0
(the cu130 wheel). Checkpoints: Kronos-small revision `901c26c1`, Kronos-Tokenizer-base revision
`0e011738`, hashes as in the manifest. The goldens were written and the tests run with the same two
CPU threads (`OMP_NUM_THREADS=2`).

In the run recorded below every compared tensor was equal on both devices, with and without the
KV cache: the maximum absolute difference was 0 for all of them, well inside the tolerances, which
leave room for other libtorch builds and hardware. The exception is the cached dependency layer,
added on 2026-12-07 and checked on that day with the same setup: its S2 logits differ from Python's
by at most 6.7e-6 on the CPU and 3.8e-6 on CUDA, and every forecast, cached or not, stayed equal.

On the CPU that equality depends on the thread count, because libtorch's float results change with
the number of threads. An earlier run of the tests without the cache, with two CPU threads against
goldens written with another thread count, still passed, with these largest differences: 8.1e-6 on
`s1_logits`, 7.6e-6 on `s2_logits_full`, and 3.1e-2 on de-normalised forecast values near 3e5;
token ids and normalisation statistics stayed equal. On CUDA the differences were 0 in both runs.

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
| forecasts `x_norm` | [1, 400, 6]; `greedy_slide` [1, 512, 6]; `uniform_cross` [1, 500, 6] (CPU [1, 508, 6]) | 0 |
| `greedy_400` `s1_tokens`, `s2_tokens`; `raw`, `repaired` | [60, 1]; [1, 60, 6] (CPU [16, 1]; [1, 16, 6]) | 0 |
| `uniform_400` `s1_tokens`, `s2_tokens`; `raw`, `repaired` | [60, 10]; [10, 60, 6] (CPU [8, 4]; [4, 8, 6]) | 0 |
| `greedy_slide` `s1_tokens`, `s2_tokens`; `raw`, `repaired` | [8, 1]; [1, 8, 6] (CPU [4, 1]; [1, 4, 6]) | 0 |
| `uniform_cross` `s1_tokens`, `s2_tokens`; `raw`, `repaired` | [20, 4]; [4, 20, 6] (CPU [8, 2]; [2, 8, 6]) | 0 |
| every `<case>_cache`: the same tensors as its case | as its case | 0 |
| `decode_s1_cached` `cached_s1_logits` (one row per call) | [1, 6, 1024] | 0 |
| `decode_s1_cached` `cached_context` | [1, 400, 512] | 0 |
| `decode_s2_cached` after each append, against the uncached `decode_s2` | [1, 2, 1024] | 1.9e-6 (CPU and CUDA) |
| `decode_s2_cached` `s2_logits_query`; `s2_logits_full` | [1, 1, 1024]; [1, 400, 1024] | 2.9e-6, 6.7e-6 (CPU); 1.9e-6, 3.8e-6 (CUDA) |
| Rust cache on against cache off, same uniforms: `s1_tokens`, `s2_tokens` of every `<case>_cache` | as its case | 0 |
| mean over paths of each forecast | [H, 6] | 0 |

Negative controls, all failing as intended:

| Control | Compared with | Max abs difference |
|---|---|---|
| context token 200 changed | `s1_logits` [1, 400, 1024] | 4.13 (CPU and CUDA) |
| uniforms shifted by 0.37 | `ids_plain` [64] | 797 (CPU and CUDA) |
| last close raised by 1% | `greedy_400` `raw` and `greedy_400_cache` `raw` | 7.8e4 (CPU, [1, 16, 6]); 1.4e5 (CUDA, [1, 60, 6]), both cases |
| same 200,000 draws against temperature 1.1 | chi-square | 2337.3 against a bound of 76.2 (the draws against their own distribution: 37.2 over 27 cells) |

One finding along the way: the first Rust normalisation summed each column sequentially and missed
Python's mean by 3.1e-2. pandas hands numpy a column-contiguous array, so numpy reduces each column
with its pairwise float32 sum; the engine now reproduces that summation and the statistics are equal.

## Benchmark

`kronos-rs bench` and `parity/bench_python.py` time the same request: Kronos-small, the first 400
synthetic bars as history, the next 60 timestamps as horizon, 10 paths, `T=1.0, top_k=0,
top_p=0.9`, seed 7, `max_context=512`, with the KV cache off (the default) or on (`--use-cache` in
both). Both load the models once, run one warm-up forecast and then time each forecast,
synchronising the GPU before reading the clock. Python pins the checkpoint identity first, so its
per-call weight hash is not timed (the Rust engine computes none). The timed span is the whole
forecast: normalisation, encode, 60 steps, decode and de-normalisation.

```bash
target/release/kronos-rs bench --model <dir> --tokenizer <dir> --data <goldens>/bars.csv \
  --history-rows 400 --pred-len 60 --samples 10 --top-k 0 --top-p 0.9 --seed 7 --device cuda --reps 7 \
  [--use-cache]
HF_HUB_OFFLINE=1 .venv/bin/python rust/parity/bench_python.py --device cuda:0 --reps 7 [--use-cache]
```

Measured on 2026-12-06 between 14:29 and 14:37 UTC on a shared machine (RTX 4090, i9-13900K,
WSL2): both engines pinned to the same 6 CPU cores with 6 CPU threads (`OMP_NUM_THREADS=6`,
`taskset`), each round run back to back in the order of the table while holding one lock so that
no other timing ran, under `nice -n 10`. The 1-minute load average stayed between 36 and 47, caused
by other work. Python is torch 2.13.0+cu130, Rust is libtorch 2.11.0.

On CUDA, 7 timed forecasts after 1 warm-up each:

| Device | Paths | Engine | KV cache | Median | Min to max | Load before, after |
|---|---|---|---|---|---|---|
| CUDA | 10 | Rust, round 1 | off | 0.967 s | 0.728 to 1.315 s | 44.1, 43.3 |
| CUDA | 10 | Rust, round 1 | on | 0.897 s | 0.766 to 0.952 s | 42.0, 40.6 |
| CUDA | 10 | Python, round 1 | off | 1.403 s | 1.276 to 1.856 s | 39.9, 38.9 |
| CUDA | 10 | Python, round 1 | on | 1.504 s | 1.271 to 1.908 s | 41.3, 43.2 |
| CUDA | 10 | Rust, round 2 | off | 0.782 s | 0.739 to 0.893 s | 41.9, 41.7 |
| CUDA | 10 | Rust, round 2 | on | 0.833 s | 0.638 to 0.944 s | 41.7, 41.3 |
| CUDA | 10 | Python, round 2 | off | 1.440 s | 1.286 to 1.725 s | 42.7, 44.7 |
| CUDA | 10 | Python, round 2 | on | 1.626 s | 1.419 to 2.066 s | 44.4, 46.2 |
| CUDA | 1 | Rust | off | 0.804 s | 0.707 to 1.214 s | 42.7, 44.5 |
| CUDA | 1 | Rust | on | 0.839 s | 0.782 to 1.174 s | 44.5, 44.4 |
| CUDA | 1 | Python | off | 1.146 s | 1.004 to 1.303 s | 43.2, 42.0 |
| CUDA | 1 | Python | on | 0.975 s | 0.920 to 1.096 s | 41.9, 42.1 |

On the GPU the Rust engine took 51 to 69% of the time of the Python engine with ten paths (medians
of the same round and cache setting), and the KV cache made no difference beyond the spread of the
runs in either engine. One path costs about as much as ten, so both loops are bound by the
per-operation overhead on the host, not by the GPU; removing arithmetic therefore does not shorten
them, and the numbers move with the load of the machine. They are indicative, not a controlled
benchmark.

On the CPU, a shorter request (8 forecast bars instead of 60, otherwise the same: 10 paths) was
timed the same way, 3 timed forecasts after 1 warm-up each, 6 CPU threads:

| Device | Engine | KV cache | Median | Min to max | Load before, after |
|---|---|---|---|---|---|
| CPU | Rust, round 1 | off | 23.08 s | 16.67 to 25.69 s | 46.2, 43.4 |
| CPU | Rust, round 1 | on | **1.72 s** | 1.17 to 1.95 s | 43.4, 45.2 |
| CPU | Python, round 1 | off | 11.37 s | 10.64 to 21.19 s | 44.8, 41.7 |
| CPU | Python, round 1 | on | **1.98 s** | 0.93 to 2.65 s | 40.9, 41.4 |
| CPU | Rust, round 2 | off | 14.14 s | 11.95 to 14.95 s | 40.5, 43.8 |
| CPU | Rust, round 2 | on | **0.82 s** | 0.78 to 1.37 s | 42.8, 42.8 |
| CPU | Python, round 2 | off | 9.67 s | 8.89 to 12.77 s | 42.2, 37.8 |
| CPU | Python, round 2 | on | **0.87 s** | 0.81 to 1.61 s | 37.5, 36.6 |

With the cache the Rust engine was 13 to 17 times faster on the CPU than without it (medians of
the same round), and about as fast as Python with its cache (1.72 and 0.82 s against 1.98 and
0.87 s). Without the cache the Rust engine was slower than Python in both rounds here (23.1 and
14.1 s against 11.4 and 9.7 s), while an earlier measurement on the same machine found both near
10 s; with this spread the difference is not attributed (not profiled).

### Dependency-layer cache

Measured on 2026-12-07 on the same machine, Rust only, with the KV cache on: the binary before the
dependency-layer cache and the one with it, each round run back to back in that order under the same
lock, pinned to 6 CPU cores with 6 threads and `nice -n 10`. The 1-minute load average was between 23
and 35, caused by other work.

| Device | Request | Before: medians | With it: medians | Fastest single forecast, before and with it |
|---|---|---|---|---|
| CUDA | 60 bars, 7 timed | 0.706, 1.356 s | 0.678, 1.377 s | 0.632, 0.625 s |
| CPU | 8 bars, 3 timed | 0.647, 0.742 s | 0.475, 0.448 s | 0.644, 0.437 s |
| CPU | 60 bars, 3 timed | 3.99, 4.04, 4.26, 4.26 s | 5.44, 1.62, 2.98, 2.30 s | 3.47, 1.58 s |

On the GPU it changes nothing beyond the spread. On the CPU it shortened the cached forecast in every
round but one, whose spread (1.9 to 11.9 s) came from the load; the fastest forecasts took 0.68 (8
bars) and 0.46 (60 bars) of the time without it.

## Empirical quantiles

`kronos-rs forecast --model MODEL --tokenizer TOKENIZER --data bars.csv --samples 100
--quantiles 0.1,0.5,0.9 --out quantiles.csv` emits `quantile,timestamps,open,high,low,
close,volume,amount`, one row per requested level and forecast timestamp. Without
`--quantiles`, output remains the repaired-path mean. Quantiles use **raw paths**
by default, as Python's `ForecastResult.quantile_frame`; add `--quantiles-repaired`
to select repaired paths. The path file from `--paths-out` remains raw.

`ForecastOutput::quantiles(levels, repaired)` provides the same summaries in the
library. Levels must contain 1 to 32 finite numbers in [0,1]; supplied order is
preserved. Linear interpolation is checked against `numpy.quantile` on every
pinned forecast golden, including sampled paths and endpoints. Pointwise sample
quantiles are not calibrated coverage guarantees or simultaneous path intervals.

## JSON batches

`kronos-rs forecast-json --model MODEL --tokenizer TOKENIZER --request request.json
--out result.json --device cpu` loads checkpoints **once** and executes the series
in order. `--request -` reads stdin. Use `--max-context` and `--clip` as needed.

```json
{"schema_version":1,"request_id":"example","use_cache":true,"series":[
  {"id":"instrument-a","timestamps":["2024-01-01T00:00:00Z","2024-01-01T01:00:00Z"],
   "values":[[100,102,99,101],[101,103,100,102]],
   "future_timestamps":["2024-01-01T02:00:00Z"],"sample_count":10,"seed":7}
]}
```

Rows consistently contain OHLC, OHLCV or OHLCVA. Missing volume is zero;
missing amount is volume times the OHLC mean, through the same engine helper as
CSV. Each series can set `sampling` (`temperature`, `top_k`, `top_p`). An omitted
sampling field uses the engine's defaults. Histories and futures use one naive or
UTC clock; ordinary engine validation handles their ordering, lengths, finite
values, sampling and workspace limits. Allocation arithmetic cannot wrap.

The response echoes `schema_version`, `request_id`, `columns` and the ordered
series' `id` and future `timestamps`, plus `raw_paths`, `repaired_paths` (sample,
horizon, six channels) and repaired-path `mean` (horizon, six channels). Each series
uses its own seed, so series order does not change its paths. The default
SplitMix64 draw is not PyTorch's multinomial; select the latter explicitly.

The adapter supports 1–64 series, at most two million retained output cells,
32 MiB input and 128 MiB serialized output. By default an oversized forecast fails.
Set a positive `chunk_size` on a series to split draws; the engine can lower
it to fit its workspace. The response adds `chunks` with sample offset, count
and seed. A single fitting chunk uses the request seed unchanged. Chunking does
not bypass the aggregate output cap. There are no checkpoint trust receipts.

For conditioned checkpoints each series must name its exact supported
`timeframe`; an omitted or unsupported identity fails. An unconditioned model
rejects a supplied identity. The JSON worker does not infer a timeframe from timestamps.

## Python process client for offline batches

For repeated calls from Python on Linux, build the optional extension from
the repository root, with `LIBTORCH` pointing to the application's torch as
described above. This local wheel requires the matching torch runtime:

```bash
.venv/bin/python -m pip install ./rust/kronos-python
```

```python
from kronos_ops.native_engine import NativeForecastEngine

engine = NativeForecastEngine(model_dir, tokenizer_dir, device="cuda")
result = engine.forecast(request)  # same v1 request/response as forecast-json
```

Calls on one instance share weights and serialize inference without holding
Python's GIL. Invalid requests raise `ValueError`. Native sampling, timestamp
support and output limits are the same as `forecast-json`. There is no process
timeout; use the isolated client when cancellation or fault isolation matters.

For a canonical `model.forecast.ForecastResult` per series ID, load the engine
with `evidence=True`, then call `engine.forecast_results(request, provenance=...)`.
This hashes the same four checkpoint files in memory as they are decoded; it
does not reread paths after inference. The result binds the consumed input
tail, declared source columns, context/target timestamps, sampling settings
and device. Checkpoint hashes identify files, **not** a Python state-dict
digest or a trusted signer. Caller-supplied provenance remains separate.
Use the existing `build_forecast_receipt` and receipt store without a new
artifact schema. A bare JSON batch does not calculate these hashes.

For a drop-in pandas/`ForecastResult` API matching `KronosPredictor` (`predict`,
`predict_batch`, `forecast`, `forecast_batch`, `pin_checkpoint_identity`,
`unpin_checkpoint_identity`), use `NativeKronosPredictor`:

```python
from kronos_ops.native_engine import NativeKronosPredictor

predictor = NativeKronosPredictor(model_dir, tokenizer_dir, device="cuda")
df_out = predictor.predict(df, x_timestamp, y_timestamp, pred_len=60, sample_count=10, seed=7)
result = predictor.forecast(df, x_timestamp, y_timestamp, pred_len=60, sample_count=10, seed=7)
```

`NativeKronosPredictor` enables checkpoint evidence automatically (or wraps an
already-loaded `evidence=True` `NativeForecastEngine` via
`NativeKronosPredictor.from_engine(engine)`), defaults to the `torch_multinomial`
generator (with `native_splitmix64_inverse_cdf` available via `generator=...`),
accepts whole-second `pd.DatetimeIndex`/`pd.Series` inputs in any timezone while
preserving the caller's exact timezone on returned outputs, and batches multi-series
calls into schema-v1 requests of at most 64 series.

`kronos_ops.rust_client.forecast_rust` sends a whole JSON batch to one local
`kronos-rs` invocation. This is useful when the caller needs the Rust executable
in a separate process or when an offline job already stores inputs as JSON.
It is not an in-process binding and
does not replace `KronosPredictor` transparently.

```python
import json
from pathlib import Path
from kronos_ops.rust_client import forecast_rust

request = json.loads(Path("request.json").read_text())  # combine independent series here
result = forecast_rust(request, executable="rust/target/release/kronos-rs",
                       model_dir="checkpoints/model", tokenizer_dir="checkpoints/tokenizer",
                       device="cpu", timeout=300)
Path("result.json").write_text(json.dumps(result))
```

Every call starts a process and loads checkpoints, **once for the entire batch**.
For repeated interactive single-series forecasts, use a reused Python predictor
unless a measured workload justifies this overhead. No latency gain is claimed.
The client uses no shell, validates output identity/shapes/finiteness, limits wire
sizes, and propagates native failures and timeouts. It issues no trust receipt.

CI builds the real worker and requires its path with `--require-native-rust`;
a missing executable is a failure, not a silently skipped test. Native tests
exercise two-series batches, independent ordering, repeated calls, missing
channels, malformed requests and both cache policies across a sliding window.
Small stand-in workers separately test process failures and response validation.

## Explicit timeframe conditioning

Conditioned checkpoints declare `timeframes` in `config.json`. Pass an exact
supported name with `kronos-rs forecast ... --timeframe H1` or `bench ...
--timeframe H1`; `forecast --timeframe H1 --quantiles 0.1,0.9` summarizes the
conditioned paths. The library uses `Engine::forecast_with_options` and
`InferenceOptions { timeframe: Some("H1") }`. Legacy checkpoints keep
`Engine::forecast` and reject timeframe arguments. A conditioned checkpoint
requires a supported name; the engine does not infer identity from candle spacing.

Canonical IDs are fixed (`M1,M5,M15,M30,H1,H4,D1,W1,MN1`), independently of the
checkpoint's selected ordering. Embedding shape, stamp identities and cache
identity are validated. A cache cannot switch identity after prefill.

The synthetic conditioned fixture covers H1/M5 components and both greedy and
sampled forecasts, with cache on/off across a context slide. Recorded uniforms
replay sampled draws through the same inverse-CDF scheme used by the pinned
parity suite. These tests establish numerical compatibility, not trained quality.
Fixtures and native tests run on each requested available device.

For **required CUDA evidence**, use a CUDA-enabled Python torch and native
libtorch, then run (from the repository root):

```bash
HF_HUB_OFFLINE=1 .venv/bin/python rust/parity/make_goldens.py \
  --out /tmp/kronos-cuda-goldens --devices cpu,cuda --require-cuda
cd rust
KRONOS_GOLDEN_DIR=/tmp/kronos-cuda-goldens KRONOS_REQUIRE_CUDA=1 \
  cargo test --release --locked --test parity -- --nocapture
```

Both commands fail if required CUDA coverage is unavailable; ordinary CPU CI
continues to run the CPU conditioned cases. CUDA parameterization alone is not
proof of a CUDA execution: retain the native output and device/version metadata
when reporting a GPU result. These commands passed at revision 7bbd893, before
the JSON batch and quantile integration, on one NVIDIA GeForce RTX 4090 (driver
610.88) with Python torch 2.13.0+cu130 and native libtorch 2.11.0+cu130 (CUDA
13.0): all four parity tests, including the CUDA H1/M5 synthetic conditioned
components and greedy/sampled forecasts with the cache on and off. That is
numerical compatibility on synthetic weights, not evidence of forecast quality.

### Use the native binding from the Web UI

Install the matching native wheel and set `KRONOS_WEB_FORECAST_BACKEND=native`
in the server environment before starting the usual web app. No request can
select a filesystem path or override the operator's backend. Model loading
checks the decoded bytes against the manifest for the pinned Hub pair. Completed
local training jobs also retain their dataset, pairing, lineage and file checks;
conditioned models require a verified curated timeframe. CPU and CUDA device
zero are supported. The existing predict, receipt and replay APIs remain in use;
web receipts identify the default native inverse-CDF sampler.

### Request-local PyTorch multinomial

For `kronos-rs forecast` and `kronos-rs bench`, pass `--generator torch-multinomial`
(with optional `--chunk-size N`), or for the native JSON worker / resident binding
set `series[i].sampling.generator` to `"torch_multinomial"` to use libtorch's
device-local, privately seeded `multinomial` at each S1/S2 draw. Chunks use the
same per-chunk seed schedule as `forecast_in_chunks`. The default
`"native_splitmix64_inverse_cdf"` (`--generator splitmix64`) is unchanged.
Compare seeds on the same device, libtorch version, weights, settings and sample
batch shape. This does not imply CPU and CUDA produce identical draws. CI checks
CPU parity on both `Kronos-small` + `Kronos-Tokenizer-base` and
`Kronos-mini` + `Kronos-Tokenizer-2k`.
