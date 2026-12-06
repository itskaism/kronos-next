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
