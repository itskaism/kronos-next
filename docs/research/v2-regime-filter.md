# Causal volatility regime baseline

This experimental baseline complements [variance cohorts](variance-cohorts.md) and the [context pilot](v2-cross-market-training.md). It is a supervised two-state approximation: the low/high state is defined by the median of delivered training log-variance observations, with Gaussian emissions and smoothed adjacent-session transition counts. It is not a fitted latent HMM, direction regime, or a calibrated trading signal.

```python
from kronos_ops.regime_filter import fit_volatility_regime, filter_volatility_regime

fitted = fit_volatility_regime(train_close, train_available, train_variance, cutoff=train_cutoff)
result = filter_volatility_regime(fitted, eval_close, eval_available, decision_times, eval_variance)
```

Supply a complete scheduled session grid and original observed delivery times, in UTC epoch seconds. Positive variance only; missing sessions are NaN. Do not silently create observations for closed markets or floor zero variance. Fit only on observations available by the cutoff; at least eight observations per state and adjacent delivered pairs are required. Missing/late train sessions break transition pairs. The model uses a fixed Laplace count of one, minimum log-emission standard deviation 0.1 and a stationary starting prior. These choices are not tuned by the final cohort.

Evaluation uses forward filtering only, with decision times before the next session closes. Unavailable observations advance the state transition without an emission; they are not applied retroactively. For reproducible incremental inference, include the same complete evaluation prefix starting at the first scheduled session after fitting. A caller who omits sessions changes the filter; the module cannot validate the external calendar or historical delivery. Carry observed masks and staleness separately. The output probabilities are not a proof of real regime labels or of calibration.

Before using these features in any strategy, register a market experiment with causal threshold-only and no-regime controls, held-out calibration and paired strategy evaluation after costs. Do not train the regime fit on test observations, smooth states backward, or infer entry/exit decisions solely from a high/low label.

Local `OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_regime_filter.py`: 11 passed (Python 3.13.5, NumPy 2.3.5, pytest 9.0.2). Synthetic separated-state, late/missing and future-mutation controls only; no market or GPU result.
