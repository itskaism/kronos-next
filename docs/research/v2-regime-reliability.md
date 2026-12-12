# Causal regime-conditioned interval reliability

This experimental pipeline connects Workstreams 8 and 9 of the [V2 research sequence](v2-sequence.md): train-only two-state volatility filtering (`kronos_ops.regime_filter`), separate chronological quantile-interval expansion (`kronos_ops.quantile_reliability`), and paired moving-block bootstrap comparisons (`kronos_ops.paired_evidence`). It is a research diagnostic, not a finite-sample coverage guarantee, model-selection proof, or trading promotion gate.

```python
from kronos_ops.regime_reliability import (
    evaluate_regime_calibrated_intervals,
    fit_regime_interval_calibration,
)

cal = fit_regime_interval_calibration(
    session_close, session_available, session_variance,
    cal_lower, cal_upper, cal_actual, cal_origin, cal_label_end, cal_label_ready,
    train_cutoff=train_cutoff, calibration_cutoff=calibration_cutoff,
    scope=scope, model_sha=model_sha, alpha=0.10,
)
report = evaluate_regime_calibrated_intervals(
    cal, post_close, post_available, post_decision, post_variance,
    test_lower, test_upper, test_actual, test_origin, test_label_end, test_label_ready,
    scope=scope, model_sha=model_sha, score_as_of=score_as_of,
)
```

## Causality and calibration rules

- **Train-only regime fit:** `fit_volatility_regime` runs strictly on delivered sessions at or before `train_cutoff`. Post-train and test sessions never enter the regime threshold, emission, or transition estimates.
- **Forward-only filtering:** `filter_volatility_regime` runs forward on post-train sessions. Late observations (`available_at > decision_at`) advance the Markov transition without emitting an observation and are never backfilled.
- **Strict calibration boundary:** Calibration rows must satisfy `train_cutoff < origin < label_end <= label_ready <= calibration_cutoff`. Each calibration origin maps to the latest causal session with `decision_at <= origin` and is assigned to the high-volatility regime when `p_high >= high_prob_threshold`.
- **Explicit sparse-regime fallback:** A regime-specific `IntervalExpansion` is fitted only when the regime has at least `min_regime_rows` delivered calibration rows and the conformal rank `ceil((n + 1) * (1 - alpha)) <= n`. Otherwise, that regime explicitly falls back to `global_expansion` and sets `regime_fallback_to_global[r] = True`.
- **Matched four-arm evaluation:** `evaluate_regime_calibrated_intervals` rejects test origins at or before `calibration_cutoff`, counts late (`label_ready > score_as_of`) and missing-actual test rows without dropping them silently, and scores four arms on identical eligible origins: `uncalibrated`, `global_calibrated`, `regime_calibrated`, and `regime_with_fallback` (via `select_research_interval`). Paired moving-block bootstrap differences are computed on one frozen plan for `global_calibrated - uncalibrated`, `regime_calibrated - uncalibrated`, and `regime_calibrated - global_calibrated`. Every report carries `"selection_claim": False` and `"promotion_authorized": False`.

## Reproducible weekly study CLI

`examples/weekly_calibrated_intervals.py` reuses the SHA-256 pinned EUR/USD and Brent daily reference-price archives and trailing 32-week empirical 90% intervals (`alpha=0.10`) from `examples/frozen_pilot.py` and `examples/weekly_distribution.py`:

```bash
python -m examples.weekly_calibrated_intervals --eurusd fx.csv --brent brent.csv --out r1.json
```

Omit `--out` to print JSON to stdout. For each target year (2023, 2024, 2025, matching D1's exact target-year cohorts), `train_cutoff` is set to January 1 two years before the test year and `calibration_cutoff` is set to one second before that fold's first test origin so every calibration label is delivered strictly before any test origin. Session variance is trailing 4-week realized variance (sum of squared weekly simple returns; incomplete or non-positive windows remain `NaN`). Daily reference marks have no real-time delivery timestamps; results do not authorize promotion or trading.

## Verification

Unit tests in `tests/test_regime_reliability.py` cover a two-regime heteroskedastic positive control, future-mutation and late-delivery causality controls, fallback/abstention and sparse-regime fallback controls, identity/clock rejection, and synthetic-fixture tests of `examples/weekly_calibrated_intervals.py` without running on real market archives.
