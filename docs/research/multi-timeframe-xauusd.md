# Multi-timeframe XAUUSD research

`kronos-research` runs a finite, declared study against **local authorized
inputs**. It is an offline research workflow, not a broker or deployment
interface. Both adaptation and study inference require CUDA; planning and
data validation do not train or require an available GPU.

Copy [`research_xauusd.yaml`](../../finetune_csv/configs/research_xauusd.yaml) to a
private location. Fill every required null from the actual feed, permitted
training use, cost schedule, closed-bar cutoff, and holdout boundary. The
template's strategies and thresholds are hypotheses, not tuned trading advice.
Use existing local tokenizer/predictor directories. Relative paths resolve
against the configuration file; environment expansion is limited to input paths.

```bash
uv run kronos-research plan --config /private/study.yaml
uv run kronos-research run --config /private/study.yaml --output-dir /private/study-run
# Use the development report_hash returned by run, not a study or trial hash.
uv run kronos-research holdout --run-dir /private/study-run --report-hash REPORT_SHA256
```

The output directory must be absent. CLI stdout is strict JSON; training logs
go to stderr. A failed model fold produces an incomplete report and a nonzero
exit status, never a successful result with invented metrics. Completed GPU
measurements remain visible even when a later operation fails.

| Boundary | Implemented behavior |
|---|---|
| Data | Complete UTC-close M5/M15/H1/H4 bins; no upsampling or gap filling; original source semantics and exact-byte hashes retained |
| Context | Past-only trend/volatility, observed-spread liquidity proxy or explicit unknown, IANA sessions and transition cooldown, closed higher-timeframe confirmation, point-in-time factors/events |
| Strategies | Trend, price-only momentum, breakout, mean reversion, and explicit no-trade/veto reasons; sparse forecasts do not disable known risk/context vetoes |
| Execution | Next-open bid/ask fills, explicit observed or modeled spread, adverse slippage, fees, signed rollover/triple swap, gap stops, conservative stop-first ambiguity, sizing/exposure/drawdown limits |
| Training | Pretrained, predictor LoRA, and full predictor adaptation across declared seeds; frozen tokenizer by default; optional tokenizer adaptation applies only to full mode |
| Evaluation | Train-only inner checkpoint selection, later calibration, outer validation, paired no-change/drift baselines, per-scope family selection retaining every seed |
| Final holdout | Separate command; selected final-fold checkpoints and frozen calibration only, without refitting or reranking; a started evaluation cannot silently be repeated |

`splits.max_folds` explicitly chooses the latest declared number of folds;
reports retain scheduled counts and repeated versus unique validation coverage.
Overlapping folds and repeated seeds are not independent market observations.
`selection.min_total_trades` applies separately to every seed across its folds,
not to a pooled count inflated by additional seeds. Different timeframe/horizon
scopes are never ranked against one another.

Factor CSVs need `event_time`, `available_at`, and `value`; event calendars use
`event_id`, `event_time`, and `available_at`. Every source declares its source,
rights reference, and numeric staleness limit. Revisions become eligible only
when available; future calendar events require an already-known announcement.
Missing/stale required factors veto decisions. Factors filter decisions; they
do not silently add channels to Kronos's six-feature neural input. See the
precise schemas in [`research_data.py`](../../kronos_ops/research_data.py).

Liquidity labels use observed bid/ask close spread, not quote volume, executed
volume, or order-book depth. Without observed quotes the status is `unknown`;
`require_observed_liquidity: true` vetoes missing or overly wide quotes.
Modeled spread never establishes liquidity. Session-transition cooldown is
declared in bars per timeframe and never retroactively blocks earlier decisions.

The report binds source/checkpoint hashes, effective training settings, code
and runtime identities, paired cohorts, selection, and measured GPU resources.
Checkpoints are rechecked between training, calibration, validation, and holdout.
GPU work is shared across strategies: use the report's deduplicated `compute`,
not a sum of per-strategy copies. Resource measurements cover returned
operations; a failed operation can consume resources without returning a
measurement.

For the read-only comparison page, set `KRONOS_RESEARCH_REPORT_DIR` to the
run's `reports` directory and open `/research` in the local
[web UI](../../webui/README.md). The browser does not expose training, file upload, or
arbitrary-path endpoints. Synthetic evidence, caller-declared rights, modeled
costs, OHLC execution limits, and absent real-market calibration remain visible.
