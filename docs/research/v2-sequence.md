# Experimental V2 research sequence

This is a concrete implementation supplement to the [active roadmap](https://github.com/itskaism/kronos-next/discussions/76), not a replacement for the original model research decision. V2 denotes an experimental design, not a released model version. Keep the released Kronos path, checkpoint semantics, default Python serving and Rust parity contract intact. The initial code slices are #87–#90. No new financial checkpoint, independent corpus clearance, predictive edge, or paid rental is claimed.

## Why change the research priority?

Earlier frozen-feature, macro-rate and lagged cross-market experiments did not establish incremental return skill. Historical volatility measurements also did not justify promoting the tested zero-shot model. These negative outcomes constrain the next hypotheses; they do not demonstrate that every possible architecture is ineffective. Avoid repeated selection on consumed test cohorts.

The next research step is a small residual-volatility experiment using genuine intraday data on at least two asset classes. Compare the original backbone, continuous representations, and statistical models without making any of them the mandatory production model. Keep model research separate from execution policies.

## Initial implementation

| Slice | Interface | Scope and boundary |
| --- | --- | --- |
| #87 | [Residual volatility](v2-residual-pilot.md) | Masked continuous patch encoder, direct multi-horizon log-variance correction and QLIKE; synthetic tests only |
| #88 | [Observed news](observed-news.md) | Immutable version identity and actual publication/delivery/extraction clocks; no collector or text model |
| #89 | [Variance cohorts](variance-cohorts.md) | Explicit session grid and complete-case chronological targets; OLS and caller-weighted Log-HAR, no real market cohort |
| #90 | [As-of context](asof-context.md) | Aligned closed-bar tensors and masks; not a trained multi-timeframe fusion model |

The four modules are independently usable and intentionally do not add a large new framework or external runtime dependencies. Reuse existing data contracts, tokenizer diagnostics, scoped calibration, paired evidence, cash portfolio ledger and forecast receipts where their semantics fit. Never claim that the synthetic tests establish market skill.

## Ordered work and acceptance gates

| Workstream | Next deliverable | Acceptance criterion / condition |
| --- | --- | --- |
| 1. Data / benchmark contract | Rights-cleared, immutable raw OHLCV and intraday variance corpus; session/venue definitions, manifests, observed availability | Exact bytes and clock semantics verified; per-domain missingness, gaps, corporate actions/rolls and units reviewed; frozen train/validation/test/prospective cohorts; no synthetic price marks substituted |
| 2. Model comparison | Small target-specific runner around existing cohort/evidence contracts, not a second serving API | Paired same-origin predictions and losses for persistence, Log-HAR OLS/WLS, technical model, random encoder, original Kronos features and continuous residual encoder; failure and abstention explicit |
| 3. Representation | Reuse tokenizer audit; compare discrete, continuous and hybrid encoders | Matched trial/compute budgets; reconstruction, clipping, code utilization, tail preservation, representation rank and held-out task scores; no changed meaning of released tokens |
| 4. Objectives | Direct variance, then return/quantile, event/barrier and ranking heads; autoregressive path decoder remains distinct | Per-target baseline, monotone quantiles and positive variance, path validity and calibration; single-head vs multi-task ablation; no claim of joint paths from marginal forecasts |
| 5. Multi-domain training | Extend weighted pooled windows with domain/timeframe quotas and replay caps; integrate with managed multi-timeframe training only after boundary tests | Deterministic distributed counts, session/symbol isolation, label-clock correctness, fixed update budgets, unseen-symbol/domain and earlier-domain retention tests |
| 6. Fusion | Compare concatenation, shared encoder and selective attention for aligned histories; add numeric and related-asset context | Strict origin matching, no future or stale features, missing-context controls, ablations against single-stream and lagged controls |
| 7. Fundamentals and news | Versioned macro/earnings/revision collectors and observed-only extraction; one source/domain pilot | Actual vs consensus distinguished; no invented arrival times, verified extractor versions, rights, entity mappings and numeric extraction; deduplicated event groups and delayed/shuffled controls; prospective validation |
| 8. Regime / adapters | HMM/change-point and statistical regime baselines; small per-domain adapters before MoE | Train-only regime fitting, probabilistic regime labels, held-out retention and incremental-value tests; sparse routing only if justified |
| 9. Risk / reliability | Scoped calibration, OOD/quality gates and statistical baseline fallback; joint factor-model scenarios | Calibration, sharpness and risk scores by horizon/domain; measure abstention and fallback costs; joint dependence and tail scores, not independent paths marketed as a portfolio distribution |
| 10. Strategy / accounting | Versioned strategy contracts, paper portfolio, explicit FX, funding/borrow/contract lifecycle | Reuse cash ledger; entry/exit rules are causal; compare identical policies after costs, turnover, exposure and drawdown; no-trade remains valid; no live broker or customer-fund execution |
| 11. Compute | Profile stages, data loading, batch utilization, memory, precision and throughput on representative hardware | Compare exact configuration and correctness, p50/p95 and peak VRAM; BF16 encoder with FP32 risk arithmetic, compile/attention/quantization only if measured; independent #5 and #66 evidence |
| 12. Checkpoint lifecycle | Train nano/small candidates with documented dataset and model cards; champion/challenger shadow evaluation | Corpus and redistribution rights reviewed, registered hyperparameter budget, no test-based selection, prospective data, independent promotion review and rollback; scale only when learning curves justify cost |

## First real-data protocol to register

This is a design template, not a registration of a specific dataset or result. Before acquiring or inspecting the final holdout, choose the two eligible domains, instruments, actual source versions, license references, calendar, intraday sampling frequency, availability evidence, units and exact date boundaries. Hash the data and protocol. Choose a primary horizon and metric; specify whether other horizons are exploratory. Freeze the exact candidate arms, parameter counts, seeds, update budget, baseline weighting rule and handling of zero realized variance. Preserve all trial outcomes including failures.

For each domain use true realized variance computed from a declared complete intraday session. Score mean future session variance at identical eligible origins; use an independent final prospective cohort. Train only on delivered labels. Fit feature scaling, WLS weights, calibration and model selection on allowed partitions; use chronological out-of-fold or prequential baseline forecasts for residual training. Test mutation of future rows and clocks, missing channels, shuffled labels, random/frozen encoders, and a known planted signal. Do not use target availability to choose a live forecast origin; freeze origins and disclose missing outcomes.

Compare persistence/zero-return where price is a target, Log-HAR OLS/WLS for variance, and the technical-only residual model. Evaluate QLIKE as the primary variance loss and MSE secondarily; report paired uncertainty, MCS/DM and incremental value under the existing [research decision](../model-research-decision.md). Record full losses and all arms. Shared dates and related instruments are dependent observations. Selection and cutoff uncertainty cannot be eliminated by hashes alone. If no candidate clears the preregistered gate, report the negative outcome and do not promote or scale the model.

## Operating constraints

Use CPU for deterministic contracts and small mechanisms; do not rent a GPU or incur charges merely to complete a checklist. A GPU run requires approved bounded spend, verified device count, exact source/dependency identities and reliable lease cleanup. The two-GPU timing in #5 and Vast rental lifecycle in #66 remain independent. Preserve the original checkpoint compatibility path; new heads or token representations receive separate versioned model identities. Do not create a speculative parallel Rust implementation for unvalidated training architectures. No new model architecture or checkpoint becomes the default without the applicable research and release gates.
