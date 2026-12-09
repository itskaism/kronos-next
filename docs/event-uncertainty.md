# Event probabilities from sampled paths

Evaluate each event once per complete forecast path, then pass the boolean
results to `event_probability_diagnostics`:

```python
from kronos_ops.event_uncertainty import event_probability_diagnostics

# closes has shape [paths, horizon] for one forecast origin.
hit_target = (closes >= target_price).any(axis=1)
summary = event_probability_diagnostics(hit_target, confidence=0.95)
print(summary["probability"], summary["mcse"], summary["wilson_interval"])
```

For several events, pass a boolean matrix `[paths, events]`. The function returns
one probability, Monte Carlo standard error and Wilson score interval per column.
The standard error is `sqrt(p * (1-p) / paths)`. An all-false or all-true sample
has an estimated standard error of zero, but its Wilson interval still has
positive width; observing no events does not establish a zero true probability.

The calculation assumes independently sampled path rows at a fixed sample count,
as within an ordinary forecast request. Reusing the same chunk seed can duplicate
paths and violates that assumption. Horizon bars and event columns do not count
as additional paths. The intervals are marginal per event and are not confidence
sequences for deciding when to stop sampling.

These are Monte Carlo sampling intervals conditional on this model and input.
They measure neither model error nor whether the probabilities are calibrated
to future market outcomes.
