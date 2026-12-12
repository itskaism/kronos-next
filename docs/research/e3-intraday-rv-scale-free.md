# E3: Does a scale-free sequence improve intraday variance forecasts?

The sole candidate is `scale_free_residual`. At the close of a session it
forecasts the next session's realized variance (RV). Lower QLIKE is better.
The audit tests familiar instruments, new instruments and a new asset class
separately. This retrospective protocol does not select a checkpoint, authorize
promotion, establish a trading return or verify historical feed delivery.

## Universe and clock

| Panel | Instruments |
| --- | --- |
| Development and in-universe audit | EURUSD, GBPUSD, USDJPY, AUDUSD, BRENTCMDUSD, COPPERCMDUSD, XAGUSD, USA500IDXUSD, DEUIDXEUR, GBRIDXGBP |
| Unseen instruments | USDCAD, NZDUSD, LIGHTCMDUSD, USATECHIDXUSD, USA30IDXUSD |
| Unseen class (crypto) | BTCUSDT, ETHUSDT, BNBUSDT, LTCUSDT |

Match weekdays from 09:00 to 17:00 UTC. Require at least **91 of 96** five-minute
bars, including the first and last (closes 09:05 and 17:00). Crypto requires
96/96. The separate native crypto stress panel uses all seven days and all
288 bars from 00:00 UTC to the next midnight. Session RV sums squared log
returns from the first open through the observed closes. A gap spans closes
but contributes no artificial adjacent pair to bipower variation. Sessions
with zero RV or no adjacent pairs are invalid. Zero-bar dates are absent from
the session grid. An incomplete observed session breaks the history.

Require 22/22 valid sessions through the origin and all next `h` sessions for
the label, their arithmetic mean RV. Purge any origin whose label ends beyond
its split. Each horizon has its own eligible rows, anchors and single-output
fits. Only `h=1` enters the decision. Report `h=5` and `h=22` separately.

- Use 2013–2014 for anchor burn-in. For each neural training year in 2015–2018,
  fit pooled scale-free Log-HAR on development labels completed before January 1
  of that year. Freeze the evaluation anchor and pooled baselines on 2013–2018.
- Fit channel means and standard deviations once on development `h=1` training
  rows. Validation in 2019 is descriptive. Never use held-out instruments in
  shared fitting, scaling or validation.
- Fit adapted benchmarks through 2018 for validation. For the 2020–2025 audit,
  use 2013–2019 for non-crypto adaptation and 2018–2019 for crypto. Only expanding
  HAR updates coefficients with labels matured by the forecast close. GARCH
  filters update state with frozen parameters.
- **2026 stays sealed.** Filter by close timestamp before parsing price fields.
  Hash the retained CSV header and lines through 2025-12-31 23:59:59 UTC.

## Comparators and matched arms

Zero-shot benchmarks include persistence, MA22, EWMA(0.94), the pooled training
mean, pooled ordinary and scale-free Log-HAR (OLS or recency WLS, raw or
smeared), pooled scale-free RSV-CJ and RSV-CJ-Q (OLS or WLS, smeared), quadratic
ridge and histogram QLIKE boosting. WLS has a 756-session half-life per asset.
Adapted benchmarks include per-asset ordinary Log-HAR (OLS/WLS, raw/smeared),
scale-free RSV-CJ and RSV-CJ-Q (OLS/WLS, smeared), expanding OLS HAR with
smearing, GARCH, GJR-GARCH and realized GARCH. Report the three QMLE starts,
stationarity and convergence for each volatility fit.

Let `A22` be the historical mean RV and `B` the prequential
`pooled_sf_har_ols_smear` forecast. Every learned arm minimizes QLIKE on
`Y/A22` and `forecast/A22`. Its zero-initialized head predicts
`forecast = B exp(Delta)` with `Delta = 2 tanh(raw)`.

All five sequence arms use 22 sessions, two-session patches, one width-32
transformer block with two heads, and 14 channels plus observation masks.
Slots 0–8 hold log RV relative to A22, signed and negative returns divided by
its square root, and six ratios to RV: downside semivariance, bipower variation,
jump variation, square root of quarticity, Parkinson and Garman–Klass variance.
Slots 9–12 hold quarterly shares of session RV. Slot 13 holds log A22. Mask
unused and constant channels as unobserved and set their values to zero.

| Arm | Inputs and control |
| --- | --- |
| `scale_free_residual` | Slots 0–8 only |
| `scale_aware_residual` | Slots 0–8 and 13 |
| `intraday_profile_residual` | Slots 0–12 |
| `scale_free_random_frozen` | Slots 0–8, train only the head |
| `scale_free_shuffled_labels` | Slots 0–8, cycle training dates within class and seed, skipping missing dates per instrument. Use `B_i (Y/B)_donor` so each input keeps its own anchor. |
| `tabular_mlp_scale_free` | The 18 standardized scale-free HAR-RSV-CJ-Q features, two width-94 GELU layers and the same bounded head |

Each sequence arm has 10,753 parameters (33 trainable in the frozen arm).
The MLP has 10,811. The capacity tolerance is 5%. For each horizon and seed
(76, 651, 2025), share 192 batches of 256 replacement draws across arms.
Draw a class uniformly, then an instrument within class, then an origin within
instrument. Use AdamW with learning rate 0.001, weight decay 0.01 and gradient
norm limit 1. Average the three variance forecasts arithmetically. Record weight
hashes, estimated training MACs and pre-head effective rank on up to 512 evenly
spaced training rows.

## Scale mutation and frozen sensitivities

Dilate log prices around the initial open by `c = 0.1` or `10`. RV, A22 and B
must scale by `c²`. Test the transformation from synthetic bars through fitted
models. At runtime also mix factors by instrument on up to 64 validation rows.
In float64 evaluation, require both `max |Delta' - Delta| < 1e-6` and
`max |log(forecast'/forecast) - 2 log(c)| < 1e-6` for the primary, MLP and
profile models, each seed and ensemble. Check that the observed scale-aware
slot shifts by `2 log(c)` in original units within the same tolerance. Masking
that slot must fail the check.

Keep the five-minute forecasts and each panel's original best benchmark fixed.
Rescore against positive, finite 10- and 15-minute RV, reporting median RV5
ratios and ranking reversals. Restrict separately to 96/96 target bars and to
96/96 throughout history and target. Report retained counts and instrument
selection rates. On native crypto, use equal instrument weights, compare with
the best adapted and zero-shot benchmarks and report MCS90. For secondary
horizons report QLIKE, MSE, MSE normalized by A22 squared and Newey–West DM
against the frontier at lag `max(h-1, 43)`. These checks cannot change the gate.

## Decision

Average observations within instrument, instruments within class, then classes
equally. Use date-clustered inference on the union calendar. For each panel,
compare against the lowest-QLIKE benchmark across **all** zero-shot and adapted
fits, plus six mandatory forecasts: pooled scale-free OLS HAR and RSV-CJ-Q
(both smeared), quadratic ridge, histogram QLIKE boosting, expanding per-asset
OLS HAR with smearing and realized GARCH. Deduplicate identical forecasts.

1. Reduce one-session QLIKE by at least 2% against each panel's best benchmark.
2. Beat every frontier comparison with negative simultaneous 95% upper bounds
   (10,000 circular block draws, 44 dates, also 22 and 66), one-sided
   Holm-adjusted Newey–West DM at 5% (lag 43), and survive each panel's 90%
   model confidence set (5,000 draws). Use seed 651 for inference.
3. At least two seeds beat each panel's best benchmark. No seed loses by more
   than 2% to pooled scale-free OLS RSV-CJ-Q with smearing.
4. Show a negative QLIKE derivative toward the primary from both smeared
   pooled scale-free OLS HAR and RSV-CJ-Q, significant after Holm correction.
5. Beat the MLP and frozen random encoder with simultaneous bounds and
   Holm-adjusted DM on all three panels using 44-date blocks.
6. Claim a scale-invariance advantage only if the primary also beats the
   scale-aware arm on unseen crypto by a negative 44-date upper bound and
   one-sided DM at 5%. This clause alone cannot veto effectiveness.
7. The shuffled control must not pass clauses 1 and 2 together. The oracle
   (`forecast = Y`) must beat every realistic model. Neither enters the frontier.
8. Require at least 800 eligible one-session audit rows and 70% eligibility per
   matched instrument, converged baselines, valid chronology and successful
   scale checks. Failures return `INCONCLUSIVE_DATA`, `INCONCLUSIVE_BASELINE`
   or `INCONCLUSIVE_CONTROL` before statistical comparisons.

With clause 8 satisfied, clauses 1–5 and 7 determine `PASS` versus `NO-GO`.
Exceeding the 300-second study budget gives `INCOMPLETE` without scores.
`selection_claim` and `promotion_authorized` remain false for every outcome.

## Offline replay

Supply `{SYM}.csv.gz` or `{SYM}.csv` with the header
`close_at,open,high,low,close,volume`. Use strictly increasing close timestamps
in UTC epoch seconds on the five-minute grid. Supply `{SYM}_native247.csv.gz`
or `.csv` for native crypto. An optional `manifest.json` binds the cutoff and
per-source mode, retained row count and CSV SHA-256. Pin its exact bytes with
`--expected-manifest-sha256`.

```bash
HF_HUB_OFFLINE=1 python -m examples.intraday_rv_scale_free \
  --data-dir "$E3_DIR" --expected-manifest-sha256 "$E3_MANIFEST_SHA256" \
  --device cpu --horizons 1 5 22 --steps 192 --batch-size 256 --max-seconds 300 \
  --bootstrap-resamples 10000 --mcs-resamples 5000 \
  --out e3.json --predictions-out e3.npz
```

The JSON records provenance, diagnostics and the decision. NPZ keys use
`h{horizon}/{split}/{field-or-model}` in cohort order. The instrument, origin
close and label end identify a forecast within each horizon and split.
