# Experimental multi-context encoder

An ablation-sized research model, independent of the released discrete
Kronos tokenizer/checkpoints and production forecasting API. See the
[V2 sequence](v2-sequence.md) and [as-of context assembly](asof-context.md).

Assemble separately validated, ordered instrument/timeframe streams at the
same decision origins using `align_context`, then `stack_aligned_contexts`.
The streams must share channel definitions and history length (the intervals
can differ). The first stream is required; absent optional streams are masked.
The helper checks exact origin identity and historical bar clocks, but cannot
authenticate source provenance, calendars, feature normalization, revisions
or a caller's observed-delivery declarations.

`MultiContextForecaster` encodes each stream with a shared continuous patch
projection and temporal attention, then uses the primary stream, masked mean,
or primary-query cross-stream attention. Optional numeric as-of factors use
an independent masked token. Registered integer domain IDs select small
low-rank residual adapters whose up-projection starts at zero; explicitly
unknown domains (-1) use only the shared backbone.

The three direct marginal heads return ordered return quantiles, positive
bounded variance corrections relative to a caller-supplied baseline, and a
sigmoid event probability for a user-defined target. Pinball loss is provided;
reuse the residual model's QLIKE for variance. Event definitions, target
construction, loss weighting, fitting, and calibration remain caller
responsibilities. Neither quantile monotonicity nor a sigmoid output is evidence
of calibration or a joint distribution across assets or horizons.

Research budgets cap dimensions and context/attention sizes. Match floating
feature dtype to model parameters and use autocast for mixed precision. The
risk and distribution arithmetic remains at least FP32. These caps are not
measured GPU peak-memory limits. The primary-only mode still encodes the
provided streams, so measure compute rather than assuming matched FLOPs.

For a real-data ablation, register exact feature/stream order, instruments,
clocks, target horizons, domain IDs, missing-context policy, train-only scaling,
model capacity, seeds, update count and evaluation dates. Compare primary-only,
masked mean, cross-attention, shared-only and domain-adapted candidates on
identical origins. Include delayed/shuffled context and an unseen-domain test.
No legacy checkpoint change, market-quality claim, or trained V2 artifact.
