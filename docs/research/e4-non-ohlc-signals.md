# E4: Do quotes, order flow and derivatives add information beyond OHLC?

E4-Risk tests next-session realized variance (RV). E4-Alpha tests daily
perpetual returns after funding and trading costs. Each track has one primary
candidate. The two decisions share one Holm–Bonferroni correction at
$\alpha=0.05$ across the available primary one-sided Diebold–Mariano (DM)
tests: 14 risk and three alpha contrasts when both tracks are evaluable.
`decision` uses that family. `standalone_decision` shows what the track alone
would conclude. Neither decision selects a model or authorizes promotion.

## Universe and chronology

Gold is XAUUSD. The 14 USDT perpetuals and corresponding spot markets are
BTC, ETH, BNB, SOL, XRP, LTC, ADA, LINK, DOGE, AVAX, DOT, UNI, ATOM and NEAR.
All dates and times are UTC. Purge origins whose labels or next fills fall
outside their split. Refit through validation before opening the audit.

| Track | Fit | Validation | Audit |
| --- | --- | --- | --- |
| Risk, Gold | 2013–2018 (MLP from 2015) | 2019 | 2020–2025 |
| Risk, crypto | 2021–2022 | Jan–Jun 2023 | Jul 2023–Dec 2025 |
| Alpha, crypto | 2022–2023 | Jan–Jun 2024 | Jul 2024–Dec 2025 |

**2026 stays sealed.** The loader checks timestamps and hashes each retained
CSV header and rows through 2025-12-31 23:59:59 UTC against `manifest.json`.
The clocks specify assumed availability, not proof of historical delivery.

## E4-Risk

Require all 96 five-minute midquote bars on observed Gold weekdays from
09:00 to 17:00, or all 288 perpetual and spot bars per UTC crypto day.
Sum squared log returns from the first open through each close. Predict the
next session's RV using the 18 scale-free HAR-RSV-CJ-Q features from
[E3](e3-intraday-rv-scale-free.md) and the following additions. `A22` is
mean RV over 22 sessions through the origin. `d_` subtracts the preceding
22-session mean from the current log measure.

- **Gold, eight dealer quote and tick features:** `d_rel_spread`,
  `rel_spread_max_ratio`, `rel_spread_close_ratio`, `d_ticks`,
  `d_rv_per_tick`, `d_spread_over_vol`, `zero_tick_min_frac` and
  `rv_ask_minus_bid_asym`. Divide spread by mid, then compare maximum and
  closing relative spreads with the session mean. Volatility is the square
  root of RV. Asymmetry is ask minus bid close-to-close RV divided by their sum.
- **Crypto, 15 derivatives and flow features:** `last_funding`, `abs_funding`,
  `delta_funding`, `prem_mean`, `prem_abs_mean`, `prem_std`, `prem_close`,
  `i_perp`, `u_perp`, `i_spot`, `u_spot`, `i_spot_minus_perp`, `d_trades`,
  `log_perp_spot_vol` and `d_vol_per_trade`. Use the last settlement strictly
  before risk close and its change from the prior session. `i` and `u` sum
  signed and absolute five-minute taker imbalances respectively, divided by
  daily quote volume. Trade counts and volume per trade use perpetuals.

Fit `ridge_cjq_micro` separately by domain on `log(next RV / A22)` with
training-only scaling and Duan smearing. Select penalty 1, 10 or 100 by
lowest validation QLIKE. Compare against `cjq_ols_smear`, `cjq_wls_smear`,
`expanding_log_har`, `realized_garch`, `ridge_cjq_ohlc`, `hist_gbdt_ohlc`
and `mlp_ohlc`. Pair ridge, histogram boosting and the residual MLP with
and without microstructure. Shuffle the microstructure rows within each
training instrument for the ridge placebo. Separately, logistic ridge with
and without microstructure predicts next jump variation divided by A22 above
its training 95th percentile. Select by validation log loss and report audit
log loss and Brier score. The secondary tests cannot earn a pass.

**PASS** requires both domains to meet all four conditions:

1. Equal-instrument mean QLIKE is at least 2% below the best OHLC comparator.
2. Against every comparator, the upper simultaneous 95% bound for candidate
   minus comparator QLIKE is negative at all three circular block lengths
   (44 dates, sensitivities 22 and 66). Global Holm-adjusted DM p-values are
   at most 0.05 (Newey–West lag 43).
3. The candidate survives the 90% model confidence set (44-date blocks).
4. The shuffled ridge fails to meet the improvement and inference conditions
   together under its separate placebo correction.

Otherwise report **NO-GO**. Insufficient coverage means `INCONCLUSIVE_DATA`:
require at least 1,000 eligible Gold origins and 80% of observed pairs, and
600 and 85% per perpetual. Failed realized GARCH convergence means
`INCONCLUSIVE_BASELINE`. Failed leakage checks mean `INCONCLUSIVE_CONTROL`.

## E4-Alpha

Decide at **00:05**, using bars and settled funding through midnight and the
previous day's metrics snapshot by **23:45**. Fill at **00:10** (open of the
bar closing at 00:15) and hold until the next day's 00:10 fill. For each
settlement in `(fill, next fill]`, subtract signed coin quantity times the
funding rate times the **exact settlement mark price**. Measure turnover from
the difference between target coins and the existing drifted position valued
at the new fill. Charge entry, rebalancing and final exit at 7 bp one way;
also report 2, 10 and 20 bp.

`xsec_perp_ridge_non_ohlc` predicts 24-hour funding-inclusive return minus
the day's cross-sectional mean. Standardize inputs across observable names:
24-hour and seven-day funding sums, mean premiums and mean spot-minus-perp
flow imbalances, daily absolute perp imbalance, one- and seven-day log open
interest changes, daily funding times daily open interest growth, log
perp-to-spot volume, one- and seven-day log returns and log A22. Choose the
ridge penalty from 1, 10 and 100 by highest validation net Sharpe at 7 bp,
breaking ties toward the larger penalty.

Rank scores by a three-day half-life EMA. Hold four longs and four shorts,
retaining incumbents in their side's top six. Allocate 50% per side in
inverse proportion to 22-day volatility. Cap each name at 20% and redistribute
the remainder among uncapped names. Hold cash with fewer than eight valid
names. A gap resets the score history.

Compare with `cash`, `btc_buy_hold`, `equal_weight_long`,
`ohlc_momentum_reversal` (ridge on the three price features) and
`naive_funding_premium_carry` (negative standardized daily funding plus
premium score). Report `xsec_perp_mlp_non_ohlc`, a seven-day delay and a
one-sided **Long-Spot/Short-Perp Carry** separately. The carry arm matches
coin quantities, charges both legs, enters when smoothed daily funding exceeds
four one-way fees and exits at two or less. For the placebo, permute score
identities 999 times, keeping each assignment fixed across dates. Rebuild and
reprice every portfolio. Use `(1 + Sharpe exceedances or ties) / 1000`.

**PASS** requires annualized net Sharpe at least 1, average daily turnover
at most 0.50, absolute BTC beta at most 0.10 and shuffle p below 0.05 at
7 bp, plus positive mean net return at 10 bp. At 7 bp, mean excess over
**each** of cash, OHLC and naive carry must be positive with a positive lower
95% circular bootstrap bound (28-day blocks) and global Holm-adjusted DM p
at most 0.05 (Newey–West lag 14). Otherwise report **NO-GO**. Require 90%
valid audit dates per name, at least 28 audit dates and two validation dates.
Failures of coverage, exact marks or time controls yield `INCONCLUSIVE_DATA`,
`INCONCLUSIVE_MARK_ACCOUNTING` or `INCONCLUSIVE_CONTROL`, respectively.

## Offline replay

Supply `manifest.json`, `xauusd_5m.csv` and `crypto/SYMBOL_` files ending in
`perp_5m.csv`, `spot_5m.csv`, `funding.csv` and `metrics_daily.csv`. Gzip is
also accepted. Pin the SHA-256 of the manifest from the data provider.

```bash
HF_HUB_OFFLINE=1 python -m examples.e4_non_ohlc_study \
  --data-dir "$E4_DATA" --expected-manifest-sha256 "$E4_MANIFEST_SHA256" \
  --device cpu --out e4.json --predictions-out e4.npz
```

Use 192 steps of 256 draws, neural seeds 76, 651 and 2025, resampling seed
651, 10,000 bootstrap draws and 5,000 model confidence set draws. The NPZ
contains risk origins, actuals and forecasts, plus alpha dates, 7 bp returns
(including BTC) and available target weights. The 600-second study budget
excludes loading and is checked between stages. Expiry returns `INCOMPLETE`
without scores or a ledger.

The 14 surviving perpetuals introduce survivor bias. The simulation omits
liquidation, auto-deleveraging (ADL) and market impact. BDV data are for
research only under CC BY-NC-SA 4.0 and Terms v1.0. Live execution requires
an enterprise license. Private Gold bid-ask data are not redistributed.
