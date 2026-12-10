# Cross-market return-quantile pilot

Experimental continuation of [the context encoder](v2-context-fusion.md)
and [V2 research sequence](v2-sequence.md). This is an in-memory research
runner for caller-prepared point-in-time rows, not a production trainer or
released checkpoint.

Use one UTC train cutoff across instruments. Declare unique eligible row
quotas for every training instrument; hold out instruments or entire domains
explicitly. Labels must have arrived by the cutoff. A never-trained domain
uses the shared-only adapter route. Retrospective test rows are not sampled;
planned test keys with late labels remain visible as unscored. The caller must
supply the complete decision grid rather than removing inconvenient test rows.

`run_context_return_pilot` accepts a mapping containing instrument and domain
strings, origin timestamps, horizon label-end and label-ready timestamps,
return targets, aligned context values/boolean masks, and a caller-declared
snapshot identity. Optional numeric auxiliary values require matching masks.
Use the as-of alignment helpers first; the runner cannot establish availability,
correct channel semantics, source licenses, or market-data completeness from
the supplied tensors. Normalize only on selected training observations;
channels never observed in training stay masked at test time.

Compare six arms on identical selected origins: degenerate zero-return
quantiles, train-only empirical quantiles, primary-only encoder, masked mean,
cross-attention, and cross-attention with domain adapters. Only return pinball
loss is optimized, through the return-only head. Variance and event heads are
not trained by this pilot. The seed, training row quota, update count, common
batch schedule, model parameter counts, feature/target transforms, per-domain
losses, and actual optimizer row draws are recorded. Epoch permutations use
each selected row once per complete epoch; partial final batches and explicit
replays across epochs are retained. This is not distributed sampling or a
claim of equal FLOPs between differently sized arms.

For market research, preregister snapshot hashes, domain/instrument identity,
channels, costs if relevant, label definitions, timestamp boundaries, quotas,
seeds and acceptance criteria before any test evaluation. Add train-only
technical and nonlinear baselines, paired block intervals, delayed/shuffled
context controls, multiple seeds, and independent prospective evaluation
before interpreting skill. Real news/fundamental tensors need actual observed
availability, not today's reconstructed versions. The local CPU tests use
synthetic data, including a held-out domain and target-mutation controls;
nothing here establishes market generalization or calibration.
