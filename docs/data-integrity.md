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

## Information beyond a reversal baseline

When a forecast mostly predicts reversals, compare its information coefficient
(IC) with a free surrogate before interpreting raw correlation as model skill.
Use `incremental_information_coefficient` from `kronos_ops.incremental_ic` with
three numeric pandas Series: forecast scores, realized outcomes, and a surrogate
such as the negative last return. Their indexes must identify the exact same
ordered forecast origins (or unique origin/instrument pairs); missing, duplicated,
reordered, or nonfinite observations reject rather than silently shrinking the
cohort. Keep the instrument scope and target horizon consistent.

The default Spearman method reports raw rank IC, surrogate rank IC, and IC of the
forecast after projecting its ranks on the surrogate ranks plus an intercept.
It correlates the residual's ranks with outcome ranks; this is not subtraction of
the two IC values or a partial correlation that residualizes both sides. For a
linear-value diagnostic, pass `method="pearson"`. Projection uses forecast and
surrogate only. A pure copy of the surrogate has no residual variation and an
undefined incremental IC (`None`), which must not be presented as positive skill.

This is a descriptive diagnostic on the supplied cohort. It removes only the
chosen linear relationship in value/rank space and does not establish causality,
forecast calibration, or statistical significance. Predeclare the surrogate,
report all three ICs and residual variance, and assess uncertainty with blocks
that account for overlapping horizons. For cross-sectional ranking, evaluate
separately per origin and aggregate the resulting IC series; do not confuse that
with pooled time-series IC. A tradable residual signal needs its transformation
fitted on earlier data rather than on the evaluation cohort.

The diagnostic follows the orthogonalized-IC idea in
[knowrohan/Kronos's study](https://github.com/knowrohan/Kronos/blob/1ed4c6f5397/bench/nse/PREREG.md)
(issue #6); the implementation here is independent. Persistence remains a price
forecast baseline, while reversal is an additional accepted baseline for IC.
