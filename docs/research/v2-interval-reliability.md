# Direct interval reliability research

This complements the existing [scoped residual calibration](../scoped-calibration.md), which calibrates point forecasts. The new research helper expands **already-issued lower and upper return quantiles** from a fixed direct prediction head. It does not fit the prediction head, estimate OOD probabilities or promote a trading policy.

Fit one instrument/domain, horizon, interval level and exact predictor/preprocessing identity at a time. Reserve a chronological calibration partition after training. All calibration labels must have arrived by the frozen cutoff. The nonnegative excess is max(lower - actual, actual - upper, 0). The expansion uses the order statistic at ceil((n+1)*(1-alpha)); if that rank does not exist the fit refuses to substitute a less conservative rank. Evaluation applies only after the calibration cutoff and to the same declared model and scope. Model identity and past issuance are caller-owned evidence; the helper cannot authenticate them.

```python
from kronos_ops.quantile_reliability import (
    fit_interval_expansion, apply_interval_expansion, interval_scores,
    select_research_interval,
)
```

Report inclusive coverage, interval width and central interval score on the same frozen evaluation origins, including raw and expanded candidate and baseline intervals. The rank-based method does not imply finite-sample coverage for dependent, nonstationary financial series. Use dependence-aware comparisons and assess calibration by horizon and domain. Do not tune expansion or data/width thresholds on the final cohort.

The optional research selection helper accepts two interval pairs (or absent predictions), caller-declared data readiness and candidate eligibility, and an explicit maximum acceptable width. It returns candidate, baseline, or abstain with a reason. Missing required data blocks both; fallback is not inherently more reliable. Both intervals must be from the same origin/scope/level. OOD monitoring, production promotion, model selection and trading risk remain separately reviewed tasks. Report decisions, abstention rates, and scores on all planned origins; do not compare only the selected favorable subset. No live execution.

Local command: `OPENBLAS_NUM_THREADS=1 python -m pytest -q tests` in the isolated local test directory containing the three new modules: 39 passed (15 reliability, 14 joint scenario and 10 observed-text tests). CPU-only synthetic fixtures; Python 3.13.5, NumPy 2.3.5, pytest 9.0.2. This is not the repository's complete locked suite.
