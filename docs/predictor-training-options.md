# Predictor training options

Both CSV and Qlib predictor trainers accept `s1_conditioning`. CSV users set it
under `training` in YAML; Qlib users set the same key in their JSON overrides.
The default, `sampled`, preserves the historical training objective: S2 is
conditioned on an S1 token sampled from detached model probabilities.
`teacher_forced` conditions S2 on the true S1 token at the same target step:

```yaml
training:
  s1_conditioning: teacher_forced
```

Teacher forcing implements the conditional factor in
`p(s1, s2 | history) = p(s1 | history) * p(s2 | history, s1)`.
It does not expose future steps to attention or change the target ownership
mask. Forecast rollout still samples its own S1 tokens.

Validation is unchanged by this option: the ordinary validation loss of both
trainers still conditions S2 on a sampled S1, so the two policies are scored the
same way. The managed multi-timeframe selection keeps its teacher-forced token
cross-entropy and forecast rollouts.

A `teacher_forced` run records the policy in its exact-resume identity, so it
cannot be resumed as `sampled` or the other way round. A run started without the
key trains with `sampled` and still resumes. The resolved policy is written to
`training_options.json` beside exported inference weights.

For an ablation, fix windows, splits, seed list, optimizer-step budget and
decoding, then compare the two training policies on paired later forecast
origins. Report all declared seeds and compare with untouched pretrained weights
and persistence (or the target's stronger baseline). Deterministic likelihood
is not evidence of forecasting improvement. No quality or speed improvement is
claimed by introducing this option.

### Run a paired ablation

Start with a working CSV configuration and copy it for each arm. For example,
compare `training.s1_conditioning: sampled` with `teacher_forced` while leaving
the input files, split boundaries, checkpoint pair, batch size, epochs, optimizer,
precision and decoding settings identical. Give every arm and seed its own
`model_paths.base_save_path` and `model_paths.exp_name`; changing an objective is
a new run, not an exact resume. Set `experiment.train_tokenizer: false` and use
the same existing `model_paths.finetuned_tokenizer` for both predictor arms.

Run each configuration through the ordinary predictor entry point:

```bash
python -m finetune_csv.finetune_base_model --config sampled-seed-7.yaml
python -m finetune_csv.finetune_base_model --config teacher-forced-seed-7.yaml
```

Choose the seed list and training budget before comparing results. Repeat both
arms with each `training.seed`, keeping the same complete batches and optimizer
steps within each pair. When testing another choice, vary one option at a time:
`predictor_precision: fp32` versus `bf16` needs native CUDA BF16, while a LoRA
comparison can hold `adapter_rank` fixed and vary `adapter_targets`. Include a
full-training baseline if the question is whether LoRA is competitive.

Select checkpoints using the same validation rule, then forecast the same later
held-out origins with the same horizon, sample count and seed schedule. Report
each seed's forecast metric beside untouched pretrained weights and persistence,
and report paired differences across seeds. Record failed or interrupted runs
as well as successful ones. For speed comparisons, also record the hardware,
warmup, optimizer-step latency, peak memory and total work; a smaller training
budget is not a speedup for the same workload. Ordinary run logs or the experiment
tracker you already use are sufficient; this workflow requires no extra ledger.

## Predictor precision

`predictor_precision: fp32` remains the default. `bf16` enables CUDA autocast
for predictor training forward and loss only. It requires native BF16 support
on the selected CUDA device and fails before data loading if unavailable;
there is no emulation or CPU fallback.

```yaml
training:
  s1_conditioning: sampled
  predictor_precision: bf16
```

Model parameters and AdamW state remain FP32. The frozen tokenizer runs in FP32
outside autocast: small numerical changes around binary quantizer boundaries
can change token identities. Validation token CE and forecast rollouts remain
FP32 so a candidate is assessed with the ordinary inference arithmetic.
BF16 does not use an FP16 gradient scaler. Exact resume binds the resolved
precision policy; changing precision requires a new experiment.

Measure optimizer-step latency, peak VRAM and throughput on the actual GPU,
along with finite gradients, later forecast metrics and pause/resume behavior.
The CUDA test is skipped on machines without native BF16. CPU objective tests
and capability-rejection tests are not GPU performance evidence. No speed or
accuracy improvement is asserted without those measurements.

## LoRA target selection

`adapter_targets` optionally lists projection leaf names from `q_proj`,
`k_proj`, `v_proj`, `out_proj`, `w1`, `w2`, `w3`. `adapter_layers` optionally
lists zero-based indices of predictor transformer blocks:

```yaml
training:
  adapter_rank: 8
  adapter_alpha: 8
  adapter_targets: [q_proj, v_proj]
  adapter_layers: [2, 3]
```

Omitting both filters retains the historical set of attention, feed-forward and
dependency-layer adapters. An explicit block list selects **only** those
transformer blocks, excluding the separate dependency layer. Every requested
module name must match; unsupported names, duplicate/out-of-range blocks, empty
lists and filters with rank zero fail before the model is frozen or modified.
Timeframe embeddings retain their existing trainable behavior on conditioned
models. `adapter_lineage.json` records every resolved module path and, when
set, the requested filters; exact resume binds the filters when they are set, so
LoRA runs started without them still resume.

Use a small declared grid (for example rank 4/8 and attention-only versus
attention-plus-FFN) after fixing the data/selection protocol. More trainable
parameters are not evidence of a better forecast. Merge tests check inference
algebra; real-data comparisons are still required to choose a target set.
