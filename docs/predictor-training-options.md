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

Validation token CE now always uses true S1 in **both** trainers, including
ordinary single-file CSV training. This removes S1 sampling noise from that
diagnostic. Historical Qlib/single-file CSV validation CE and checkpoint
selection are therefore not directly comparable. Managed price-based selection
continues to evaluate actual forecast rollouts; token CE is only diagnostic.

The resolved training and validation policies are bound to exact-resume
identity and included in `training_options.json` beside inference weights.
Changing policy requires a new run. Predictor checkpoints created before this
identity was recorded cannot be resumed with this trainer; their inference
weights remain usable as a new run's starting point. Tokenizer recovery is
unchanged.

For an ablation, fix windows, splits, seed list, optimizer-step budget and
decoding, then compare the two training policies on paired later forecast
origins. Report all declared seeds and compare with untouched pretrained weights
and persistence (or the target's stronger baseline). Deterministic likelihood
is not evidence of forecasting improvement. No quality or speed improvement is
claimed by introducing this option.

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
