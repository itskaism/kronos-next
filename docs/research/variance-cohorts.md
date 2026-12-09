# Shared realized-variance research cohorts

This offline experimental helper supports the model research decision and [roadmap #76](https://github.com/itskaism/kronos-next/discussions/76). It is intentionally independent of a particular neural model. No market benchmark has been run.

Provide each instrument's **complete scheduled session grid**, close/decision/delivery UTC epoch seconds, and observed realized variance (for example, an explicitly defined sum of squared intraday log returns), in consistent units. The caller is responsible for the calendar, complete intraday source, original observation vintages, source hashes, data rights, missingness and target definition. A missing session is an explicit NaN; zero variance needs a registered policy, and is not silently floored. Do not infer real OHLCV from reference closes.

```python
from kronos_ops.variance_windows import (
    build_variance_windows, chronological_masks, log_har_forecast,
)

w = build_variance_windows(close_at, available_at, decision_at, realized_variance)
train, test = chronological_masks(w, train_end=train_cutoff,
                                  test_end=test_cutoff, score_as_of=scoring_cutoff)
baseline = log_har_forecast(w["history"][train], w["actual"][train],
                            w["history"][test])
```

The common-origin cohort requires 22 historical sessions and complete targets for all requested horizons. Horizons count sessions; the target is mean future session variance, not cumulative variance. Histories must have been delivered by the decision; training labels must have been delivered by the training cutoff. Target end and target delivery are distinct. Using common UTC cutoffs across instruments is necessary but does not itself establish cross-asset independence. The retrospective complete-case cohort is selected using target availability; freeze prospective origins before outcomes arrive and report missing targets rather than silently replacing them.

The baseline fits horizon-specific log-HAR with trailing 1/5/22-session mean-variance features and exponentiates without bias correction. Optional WLS accepts explicitly supplied positive training weights. Predeclare the exact weighting/bias-correction rule and compare with the historical Log-HAR implementations before making promotion claims. The helper refuses singular designs. Fit train-only normalization and calibration, and use prequential or chronological out-of-fold baseline predictions when fitting a residual head, not same-row hindsight labels. Keep full data/split/model/config/trial identities through the existing evidence tooling. Reuse paired-evidence and the [research decision](../model-research-decision.md) for QLIKE/MSE, dependence-aware intervals, MCS/DM and incremental-value evaluation; this helper is not a full promotion harness.

Local: `OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_variance_windows.py` (13 passed, Python 3.13.5, NumPy 2.3.5, pytest 9.0.2). Tests use generated data, not market observations.
