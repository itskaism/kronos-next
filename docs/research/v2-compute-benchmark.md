# Experimental V2 compute and precision benchmark

Synthetic training-step benchmark for Workstream 11 of the
[V2 research sequence](v2-sequence.md). Profiles `ResidualVolatilityModel` and
`MultiContextForecaster` under full `fp32` versus `bf16_encoder_fp32_head`
autocast. No released checkpoint, serving API, or market-skill claim is
affected.

## Command

Run from the repository root on CPU (deterministic contract/smoke check):

```bash
python scripts/bench_v2_compute.py \
  --device cpu \
  --configs "batch=4,history=64,streams=1,channels=8,horizons=4,patch=8,width=64,heads=4,layers=2" \
  --warmup 1 \
  --iters 5
```

Run the default shape sweep (`history=64,256,512`, `streams=1,4`, `batch=16`)
on a local CUDA device and write canonical JSON to disk:

```bash
python scripts/bench_v2_compute.py \
  --device cuda \
  --warmup 3 \
  --iters 20 \
  --seed 76 \
  --out v2-compute-cuda.json
```

`--device cuda` fails closed if `torch.cuda.is_available()` is false; it never
falls back silently to CPU.

## FP32 risk-head invariant

Under `bf16_encoder_fp32_head`, the model forward pass executes inside
`torch.amp.autocast(device_type=device, dtype=torch.bfloat16)` while the risk
and distribution heads remain in FP32. Every timed step asserts that:

- `ResidualVolatilityModel` returns `variance` in `torch.float32` and
  `qlike_loss` is `torch.float32`.
- `MultiContextForecaster` returns `return_quantiles`, `variance`, and
  `event_probability` in `torch.float32`, and the combined loss
  (`pinball_loss` + `qlike_loss` + `binary_cross_entropy`) is `torch.float32`.

Any downcast of risk outputs or loss tensors raises a `RuntimeError`.

## Measured fields

Each `(model_name, config, mode)` entry in `results` records:

- Latency and throughput: `p50_ms`, `p95_ms`, `mean_ms`, `samples_per_sec`
  (with `torch.cuda.synchronize()` around each timed step on CUDA).
- Model size and precision checks: `parameter_count`, `output_dtypes`,
  `loss_dtype`, and `all_finite` (outputs, loss, and all parameter gradients).
- Determinism and precision delta: `deterministic_replay_max_abs_diff`
  (replaying the initial step from identical weights and synthetic batch),
  `first_step_output_max_abs_diff` / `first_step_loss_abs_diff`, and
  `second_step_output_max_abs_diff` / `second_step_loss_abs_diff` (after one
  optimizer update so zero-initialized residual heads are nonzero) comparing
  `bf16_encoder_fp32_head` against `fp32` from identical initial weights and
  batch.
- Peak GPU memory: `peak_allocated_bytes` and `peak_reserved_bytes` (after
  `torch.cuda.reset_peak_memory_stats()` prior to the timed loop on CUDA;
  `null` on CPU).

Top-level `environment` records `torch`, `cuda_version`, `device`,
`device_name`, `numpy`, `python`, `seed`, `synthetic_benchmark_only: true`,
and `market_skill_claim: false`.

## Hardware measurements and scope boundary

No device-specific GPU timings are hardcoded here; run the command above on
local CUDA hardware to record device-specific measurements. This script
measures synthetic tensor compute only and does not establish predictive
accuracy, memory safety for unmeasured shapes, or model promotion readiness.
The two-GPU DDP timing in #5 and Vast.ai rental checks in #66 remain
independent.
