# Joint return scenario baseline

Experimental risk research following [Discussion #76](https://github.com/itskaism/kronos-next/discussions/76), stacked on the cross-market return pilot. The direct quantile head produces marginal distributions; it does not define the dependence between assets or horizons.

`kronos_ops.joint_scenarios` fits a correlation matrix from historical standardized residuals of **past-issued** marginal return forecasts at a fixed horizon. The caller supplies one ordered asset set, common origins, actual returns, forecast centers/scales, per-asset label-end and delivery clocks, and the fit cutoff. All supplied outcomes must be available by that cutoff. Correlation is shrunk toward identity by an explicitly fixed coefficient. Full shrinkage gives the independence control. This is not a dynamic correlation or copula calibration model.

```python
from kronos_ops.joint_scenarios import fit_residual_correlation, draw_joint_returns, joint_scores

corr = fit_residual_correlation(actual_train, center_train, scale_train,
                                origins, label_ends, label_deliveries,
                                cutoff=train_cutoff, shrinkage=0.2)
scenarios = draw_joint_returns(center_at_origin, scale_at_origin, corr,
                              draws=256, seed=651)
scores = joint_scores(scenarios, realized_returns_at_origin)
```

The center and scale must be finite and in consistent return units; use actual past-issued (or chronological out-of-fold) predictions, not fitted residuals from the evaluation cohort. The module cannot authenticate origins, asset ordering, calendars, source rights, or forecast provenance. Fit before the evaluation origin. It rejects incomplete/nonfinite arrays and ambiguous clocks, rather than silently intersecting assets.

The Gaussian baseline generates one-horizon return vectors, not price paths, and its tails are not calibrated. Gaussian arithmetic returns may be less than -100%; do not interpret them as realizable spot prices. Prefer log returns for modeling positive prices and use a separately reviewed valuation mapping for portfolio P&L. Do not derive standard deviations mechanically from the model's quantiles without a separately declared and tested marginal-distribution assumption. Compare independence against fitted dependence with the same marginals, dates, draw count and seed. Equal-unit energy score uses the empirical V-statistic including self-pairs; the variogram score uses uniform distinct asset pairs and power 0.5. Use equal draw counts for fair empirical scores. Both are lower-is-better; neither proves calibration or tail coverage. Compare with simple factor/shrinkage baselines on a frozen, observed cohort before considering dynamic or nonlinear joint models.

Local CPU command: `OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_joint_scenarios.py` — 14 passed. Python 3.13.5, NumPy 2.3.5, pytest 9.0.2. Synthetic controls only.
