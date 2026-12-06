# Explicit multi-asset CSV training contracts

The existing XAUUSD contract remains version 1. Set `schema_version: 2` to train
on another explicitly described instrument using the same CSV loader, window
normalization and temporal split validation. Supported classes are forex,
crypto, futures, equity and ETF. This makes the input contract reusable; it
does not establish that an upstream checkpoint forecasts each market well.

For a spot crypto dataset, the `data.contract` section can be:

```yaml
schema_version: 2
instrument: BTCUSDT
market_type: spot
instrument_spec:
  instrument_id: BTCUSDT
  asset_class: crypto
  calendar_id: crypto_24x7
  metadata:
    symbol: BTCUSDT
    venue: REPLACE_WITH_ACTUAL_VENUE
    quote_currency: USDT
feed: REPLACE_WITH_DOCUMENTED_SOURCE
price_unit: USDT per BTC
price_domain: strictly_positive
quote_convention: trade
timezone: UTC
bar_timestamp: close
bar_interval: 1h
volume: absent
amount: absent
missing_feature_encoding: zero_sentinel
```

Use `data.data_path` for a user-supplied CSV and local checkpoint directories.
Training configurations still require explicit chronological train/validation
boundaries. Missing volume/amount must be declared absent and physically absent
from the file; zeros inserted by the loader are model sentinels, not measured
zero activity. Real volume and observed turnover require their actual units.
Tick counts never imply turnover.

| Asset class | Market type | Required semantic details |
| --- | --- | --- |
| Forex | `otc_spot`, `cfd` | Base/quote currencies and pair; bid, ask or mid quotes |
| Crypto | `spot`, `perpetual` | Symbol, venue and quote currency; perpetuals also declare settlement currency and linear/inverse contract type |
| Futures | `futures` | Root, positive tick size/multiplier, roll mask/audit URIs, and exactly one contract ID or continuous-series method |
| Equity / ETF | `cash` | Ticker, exchange, currency, corporate-action URI, and raw/split-adjusted/total-return-adjusted prices |

`InstrumentSpec` metadata becomes part of the existing data-contract/cohort
identity. The loader records the declaration but does not download roll or
corporate-action artifacts, validate an exchange calendar, roll contracts or
adjust prices. Those preparations must already match the source dataset.
Only strictly positive OHLC prices are supported by this contract; signed or
zero-price instruments require a separately validated representation. Unchanged
finite-value, candle-consistency, timestamp, source-hash and sentinel checks
continue to apply. Synthetic tests demonstrate input and training-window
mechanics only.
