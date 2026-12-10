# Experimental direct variance residual head

This is the first implementation slice for [the research roadmap](https://github.com/itskaism/kronos-next/discussions/76). It changes neither the released checkpoints nor the existing forecast or training API. It does not authorize model promotion.

`kronos_ops.residual_volatility.ResidualVolatilityModel` receives already available historical features, an observed-channel mask and a positive past-fitted variance baseline for each horizon. Continuous patches contain both the observed values and the mask. The encoder attends across historical patches; the zero-initialized direct head predicts a bounded log-ratio to the baseline. Initial predictions equal the supplied baseline. Variance arithmetic and QLIKE use FP32 or FP64 even under BF16 autocast. The head does not generate a joint path distribution or calibrated probabilities.

The caller is responsible for feature scaling fitted on training data, correct units, feature availability, chronological splits, and baseline construction. Do not substitute zeros for genuinely observed missing values without recording their mask. The normalized QLIKE implementation requires strictly positive realized variance; define and register any zero-target policy before scoring. A bounded correction is not an automatic reliability gate.

## Verification

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_residual_volatility.py
```

The tests cover baseline identity, positive bounded forecasts, mask invariance, invalid input, BF16 variance arithmetic and learning a planted synthetic signal on distinct generated examples. This is a mechanism check, not market skill. Local validation used Python 3.13.5, torch 2.10.0+cpu and pytest 9.0.2; the repository's locked torch 2.13.0 CI is a separate required check.

## Next market experiment (not yet registered or executed)

Follow [the existing research decision](../model-research-decision.md). Choose an unused, rights-cleared point-in-time OHLCV cohort with intraday realized variance in at least two asset classes. Freeze source identities, cutoffs, decision/label clocks, horizon units, zero-variance policy, trial budget and paired block lengths before inspecting outcomes. Fit Log-HAR OLS/WLS inside each chronological training partition. Compare baseline alone, small technical residual, random frozen encoder, pretrained Kronos features, and this trainable continuous encoder on identical origins. Match budgets or report parameter and compute differences; keep the shuffled-signal and future-mutation controls. Evaluate QLIKE, MSE, paired dependence-aware intervals, MCS/DM, incremental value, domain retention and prospectively collected targets. No new checkpoint or promotion until the required evidence and rights/corpus reviews exist.
