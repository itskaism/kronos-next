# As-of multiresolution context assembly

Experimental tensor preparation for [roadmap #76](https://github.com/itskaism/kronos-next/discussions/76), not a new predictor or a trained multi-timeframe model. Call separately for each instrument and timeframe with identical decision origins.

```python
from kronos_ops.asof_context import align_context

short = align_context(origins, m5_close, m5_ready, m5_features, m5_observed, lookback=48)
long = align_context(origins, h1_close, h1_ready, h1_features, h1_observed, lookback=24)
```

Inputs are a complete, externally declared calendar grid of bar closes in UTC epoch seconds, first delivery clocks, causal floating features and explicit boolean observed masks. Missing or delayed values are masked at the origin. The last scheduled closed bar defines the end of the window; a partially formed bar cannot enter it. Rows are not moved to hide gaps or delayed delivery. Insufficient scheduled history is rejected. Chunk origins for large arrays. The helper neither validates the source calendar nor constructs intrabar data or revises old observations; the caller must preserve and validate point-in-time source versions and feature computation.

The returned values, masks, origins and bar clocks provide the input to a later concatenation/shared-encoder/cross-attention ablation. Join only matching instruments and declared origin identities, normalize with training-only or historical information, and gate stale context separately. Existing timeframe embedding, managed trainer and pooled sampling are unchanged.

Local command: `OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_asof_context.py` (10 passed; Python 3.13.5, NumPy 2.3.5, pytest 9.0.2). Synthetic timing and mutation tests only.
