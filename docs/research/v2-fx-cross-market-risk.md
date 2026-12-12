# E2: Does cross-market context improve daily FX risk forecasts?

The only candidate for the decision is `attention`. It forecasts the mean of the
next 1, 5 and 22 sessions’ squared percentage log returns plus `1e-6`. The
primary score is five-session QLIKE, averaged across currencies within each
origin date and then across dates. Lower is better. This is a retrospective
risk proxy from daily reference marks. It measures neither intraday realized
variance nor trading performance. Historical publication times are unverified.

## Data and chronology

Use the local daily FX and Brent CSVs described in the [weekly-price pilot](../README.md#frozen-weekly-price-pilot).
The reader filters on the leading date before parsing numeric fields. It hashes
the header and retained lines through 2025-12-31, preserving line endings.
No 2026 prices enter the study.

- Fit on AUD, CAD, EUR, GBP, JPY, NOK, BRL and MXN. Hold out NZD, SEK and ZAR
  from scaling, shared fits, peer streams and validation.
- Start the FX clock in 2000. Fit each training year's pooled Log-HAR anchor
  using only labels completed before that year. Train the neural arms and fit
  feature scales on 2005–2019. Freeze the evaluation anchor on 2000–2019.
- Select the statistical champion on 2020–2022 validation QLIKE at five sessions,
  breaking ties by name. Audit 2023–2025 separately on the eight familiar and
  three held-out currencies. The longest label must end inside its split.
  Validation and audit require every currency in the panel on each scored date.

The 12 eligible baselines are persistence, the 22-session mean, EWMA, a constant
training mean and eight pooled Log-HAR variants. The variants cross own history
or added peer factors with OLS or weighted least squares and raw or smeared
back-transforms. Four per-currency HAR variants use instrument-specific history
and cannot win the zero-shot comparison. Empirical return quantiles and constant
or volatility-quintile downside rates provide secondary benchmarks.

## Matched arms

Each input covers 22 sessions in two patches. Streams contain signed and absolute
returns and log variance over 1, 5 and 22 sessions, with observation masks. The
ten-stream layout places the primary first, masks its duplicate among the eight
training currencies and lags Brent by five FX sessions. All domains share weights.

| Arms | Parameters per arm |
| --- | ---: |
| Single-asset residual: continuous, scalar-quantized, hybrid, frozen random encoder | 7,394 |
| Primary-only fusion, mean fusion | 7,305 |
| Attention | 7,327 |
| Concatenation | 7,211 |
| Attention: variance only, no secondaries, no Brent, extra 66-session delay, historical donor context, shuffled labels | 7,327 |

The scalar view rounds to half-steps within ±3 standardized units (13 levels,
not BSQ). The random encoder trains only its head. The donor control draws one
shared secondary date per origin and seed, 66–252 sessions back, preserving the
cross-section. The label control permutes whole training dates with the same
currency set across tasks and horizons, keeping each anchor with its input.

All variance heads correct the anchor by at most ±2 log units. Residual and
variance-only arms minimize QLIKE. Other arms average QLIKE, normalized-return
pinball loss at 0.1/0.5/0.9 and binary cross-entropy for returns below minus one
causal scale. Each loss is divided by its training-only baseline loss. The scale
is the square root of horizon times trailing 22-session mean variance. Reported
pinball scores use cumulative percentage returns. Coverage, Brier score and
binary log-loss are secondary diagnostics.

For each seed (76, 651, 2025), all arms share 192 batches of 256 draws with
replacement. AdamW uses learning rate `0.001`, weight decay `0.01` and gradient
norm limit 1. Average the three variance forecasts arithmetically. Parameter
counts differ by at most 3%. The report estimates forward and backward MACs
analytically, not equal compute. Encoder rank uses up to 512 evenly spaced
training rows. A neural run exceeding 600 seconds is incomplete and has no gate
result.

## Decision

PASS requires all five conditions. Otherwise the decision is NO-GO.

1. On both audit panels, reduce five-session QLIKE by at least 2% against both
   the validation champion and pooled peer-factor OLS Log-HAR with smearing.
2. Against each of those two and the no-secondary and delayed controls on both
   panels, the upper bound of the paired 99.375% moving-block interval for
   candidate minus comparator must be negative. All eight one-sided Diebold–Mariano
   tests (Newey–West lag 65) must reject after Holm correction at 5%. The candidate
   must survive each 90% model confidence set with its four comparators. A shared
   champion/HAR series keeps both Holm slots but enters the set only once.
3. At least two of three individual seeds beat the peer-factor HAR on each panel.
4. At one and 22 sessions, QLIKE is at most 105% of the champion's on both panels.
   The eight interval upper bounds stay negative with blocks of 44 and 110 dates.
5. Leakage checks pass and neither shuffled labels nor donor context satisfies
   both of the first two conditions.

The primary block length is 66 dates. Use seed 651, 5,000 bootstrap draws and
2,000 circular-block draws for the confidence sets. The expanded set of all
eligible baselines and neural ensembles is diagnostic. Repeat the gate at floors
`1e-8` and `1e-4` by changing targets only, without retraining or reselection.
Neither a PASS nor a sensitivity result authorizes promotion.

## Offline run

Freeze the source revision and filtered input digests before the audit. From the
repository root:

```bash
HF_HUB_OFFLINE=1 python -m examples.fx_cross_market_risk \
  --fx fx.csv --brent oil.csv --device cuda --out e2.json --predictions-out e2.npz
```

Use `--expected-fx-sha256` and `--expected-brent-sha256` to enforce the filtered
digests. CPU is available with `--device cpu`. Omit `--out` for JSON on stdout.
The optional NPZ stores split keys, outcomes, baseline forecasts, each seed and
each ensemble. Shorter schedules or fewer resamples are for diagnostics only.
This protocol contains no real-data results.
