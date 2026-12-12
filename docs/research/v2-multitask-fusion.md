# Multi-task and fusion ablation pilot

Experimental continuation of [the multi-context encoder](v2-context-fusion.md),
[the cross-market return pilot](v2-cross-market-training.md), and
[V2 research sequence](v2-sequence.md) (Workstreams 4 and 6). This is an
in-memory research runner on caller-prepared point-in-time rows, not a
released checkpoint, production trainer, or serving API.

`MultiContextForecaster` now supports four fusion modes on the same encoded
stream tokens (with missing secondary streams and missing auxiliary context
zeroed out before fusion): `"primary"`, `"concat"`, `"mean"`, and
`"attention"`. The `"concat"` mode flattens the masked stream/auxiliary token
sequence and applies a linear projection to the encoder width before layer
normalization; `"primary"`, `"mean"`, and `"attention"` omit that layer and
keep identical parameter layouts and weights.

`run_context_multitask_pilot` reuses `context_cohort`, `update_schedule`, and
train-only context scaling from `kronos_ops.context_training` together with
`pinball_loss`, `qlike_loss`, `binary_event_losses` (FP64 Brier score and
clamped binary log-loss with `eps=1e-6`), and moving-block bootstrap
comparisons from `kronos_ops.paired_evidence`. In addition to aligned
return targets, callers supply strictly positive `variance_target` and causal
`variance_baseline` arrays plus binary `{0, 1}` `event_target` arrays
delivered at `label_ready >= label_end`.

All arms consume the same fixed update schedule, seed, batch size, and
train-only feature/target scaling and are scored on identical test origins:

- Non-neural baselines: `zero_return`, `historical_quantiles`,
  `baseline_variance`, and per-horizon train empirical `train_event_rate`.
- Single-head attention arms: `single_return` (pinball), `single_variance`
  (QLIKE), and `single_event` (clamped BCE).
- Multi-task fusion arms (equal-weighted sum of train-normalized pinball,
  QLIKE, and BCE): `multitask_attention`, `multitask_concat`,
  `multitask_primary`, and `multitask_mean`.
- Negative controls: `multitask_permuted_context` (deterministic permutation
  of non-primary streams and auxiliary features within train and within test,
  keeping the primary stream intact) and `shuffled_labels` (joint permutation
  of training targets across selected training rows).

Paired moving-block bootstrap differences are reported for
`multitask_attention` minus each single-head arm, `multitask_concat`, and
`multitask_primary` after averaging contemporaneous test losses per unique
origin timestamp. Intervals are unadjusted exploratory summaries and reports
explicitly set `selection_claim=False` and `promotion_authorized=False`.
Marginal return quantiles, variance corrections, and event probabilities do
not define a joint multi-asset or multi-horizon scenario distribution. The
CPU unit tests use synthetic fixtures, including held-out domain, post-cutoff
target mutation, and planted secondary-stream signal controls; they do not
establish market generalization or calibration.
