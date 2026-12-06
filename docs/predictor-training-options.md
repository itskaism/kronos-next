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
