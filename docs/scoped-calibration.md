# Scoped residual calibration

`kronos_ops.scoped_calibration` adds an opt-in API alongside the unchanged
`fit_train_calibration` / `calibrated_intervals` functions. It fits a separate
empirical residual distribution for every `(instrument_id, timeframe, horizon)`.
An unseen scope is rejected; no implicit pooling or nearest-horizon fallback is
performed. Scope names describe the caller's actual data contract, and horizon
is a positive integer number of bars.

## Input and time contract

Both prediction and actual frames contain `instrument_id`, `timeframe`,
`horizon`, `origin_timestamp`, `timestamps`, and `close` (or `price_col`). Their
ordered scoped origin/target keys must match exactly. Each instrument, timeframe,
horizon and origin has exactly one target; repeating that scoped origin with a
different target is also rejected. Distinct instruments and horizons can share
origins. Actual frames additionally contain `available_at`, when the
label became observable, which cannot precede the target timestamp.

Fit requires the complete sorted distinct `calibration_origins` and an explicit
`calibration_end`. All labels must be available by that boundary. Application
requires every forecast origin to be strictly later than the boundary. These
checks prevent accidental reuse of unresolved labels; the software cannot
independently prove the source's availability declarations.

Each call supplies SHA-256 identities for `model_hash`, `tokenizer_hash`,
`preprocessing_hash`, and `data_contract_hash`. Application refuses any identity
change. Hashes bind local artifacts; they are not signatures or proof of the
truth of a user-supplied declaration. Fit computes its own hash of the paired
values, scales, timestamps, and label availability. Calibration artifacts and
score reports carry content hashes.

```python
from kronos_ops.scoped_calibration import (
    fit_scoped_calibration, apply_scoped_calibration, score_scoped_calibration,
)

# calibration_predictions / calibration_actual follow the contract above.
# identities identifies the exact checkpoint, tokenizer, preprocessing and feed.
calibration = fit_scoped_calibration(
    calibration_predictions, calibration_actual,
    calibration_origins=sorted(set(calibration_predictions["origin_timestamp"])),
    calibration_end=last_available_calibration_label,
    provenance=identities,
    min_samples=20,
)
intervals = apply_scoped_calibration(later_predictions, calibration, provenance=identities)
scores = score_scoped_calibration(
    later_predictions, later_actual, calibration, provenance=identities,
)
```

## Optional volatility scaling

Passing `scale_col="scale"` fits `(actual - prediction) / scale`. Prediction
frames must supply finite positive scales in the same price units as the target,
plus `scale_available_at <= origin_timestamp`. The identity mapping additionally
requires `scale_hash`, identifying the estimator and its frozen configuration.
Fit this estimator on the training region or update it only from history already
available at each origin. Do not use future realized volatility as the scale.

Application multiplies residual quantiles by that origin's scale. This is a
conditional scale adjustment; it does not establish correct coverage under
regime changes. Compare it with unscaled residuals, persistence and a simple
historical-volatility baseline on the same later origins.

## Metrics and limits

Scoring reports finite-empirical CRPS, central interval score, actual coverage,
mean interval width, and both quantile pinball losses, separately by scope and
as a row-weighted aggregate. CRPS is computed from sorted residuals without a
large row-by-sample matrix. An instrument with more rows receives more aggregate
weight; inspect the scope reports when comparing instruments.

Requests are bounded to 100,000 rows and 256 scopes. Sparse scopes fail the
explicit `min_samples` requirement. The default minimum is an operational guard,
not a statistical sufficiency threshold. No finite-sample or future coverage
guarantee is claimed. The tests use synthetic residuals and compare CRPS against
explicit empirical samples; they are implementation checks, not market results.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest tests/test_scoped_calibration.py tests/test_evaluation_guards.py --disable-socket
```
