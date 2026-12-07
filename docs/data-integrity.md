# Data and evaluation integrity

`kronos_ops` exposes content-bound data manifests, purged splits, paired
evaluation, train-only calibration, and immutable evaluation-cohort recovery:

- Supply an explicit cutoff and bar semantics to `validate_market_csv`;
  availability, contradictory duplicates, and calendar
  gaps remain visible. Naive clocks remain `floating_unknown` unless
  `source_timezone` is supplied; ambiguous/nonexistent local times reject.
- `run_data_audit(..., require_point_in_time=True)` requires point-in-time
  evidence. The default six-check audit reports PIT as `not_requested`,
  never as verified.
- `label_end_col` / `label_ends` purge overlapping labels. Walk-forward
  consumers must select `train_indices`, not the enclosing contiguous range.
- Forecast scoring requires matching `origin_timestamp` and target
  `timestamps`; it does not truncate unequal series. Ensemble metrics include
  finite-empirical CRPS, interval score, coverage, and sharpness.
- `fit_train_calibration` accepts only declared training origins/labels;
  `calibrated_intervals` requires later held-out origins.
- `kronos_ops.scoped_calibration` fits a separate residual distribution per
  instrument, timeframe and horizon, optionally scaled by a past-only
  volatility estimate. See [Scoped residual calibration](scoped-calibration.md).
- `build_evaluation_cohort`, `evaluate_cohort_origin`,
  `save_evaluation_checkpoint`, and `recover_evaluation_checkpoint` bind
  identities and completed origins. Recovery rejects changed, missing,
  reordered, dropped, or replaced completed results.

The web UI displays canonical raw/repaired paths, distribution summaries,
computed provenance, and explicit quality states. Receipt persistence remains
opt-in; compatible comparison requires the same computed data and ordered
cohort, not merely matching user labels. See [Web UI](../webui/README.md).

## Paired moving-block bootstrap

Use `make_block_bootstrap_plan(origins, label_ends, seed=..., block_length=...)`
and `paired_bootstrap_compare(losses, plan, baseline="persistence")` from
`kronos_ops.paired_evidence` to compare loss vectors on exactly the same ordered
forecast origins. Each vector must have one finite loss per origin. The same
contiguous block draws are applied to every candidate, so the interval describes
its mean loss difference against the baseline; a negative difference favors the
candidate when lower loss is better.

The default block length is the larger of the observed label-overlap span and
`ceil(N**(1/3))`. It is a heuristic: inspect longer blocks when serial dependence
persists beyond the forecast horizon, and use a cohort with at least two complete
blocks. Report the block length and repeat the comparison at reasonable alternative
lengths. These percentile intervals are not adjusted for model selection or
multiple comparisons. Select candidates on earlier data and evaluate them on
later held-out origins; resampling does not make a reused holdout untouched.
