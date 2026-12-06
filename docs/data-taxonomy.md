# Kronos Data Taxonomy

This document is the reference for the Kronos data layer. It defines
what counts as a valid market dataset, which fields each supported
asset class must carry, and how the validators keep research honest
about leakage, joins, and roll artifacts.

The data layer validates local files. No validation path in
`kronos_ops/` downloads bulk data, runs a broker, or performs live
execution; the optional Dukascopy connector is a separate, opt-in
command.

## Scope

The taxonomy is intentionally multi-market. The validators do not
hardcode forex-only or equity-only assumptions. Every dataset carries
an asset class, an instrument identifier, a calendar identifier, and a
metadata block whose required keys depend on the asset class.

## MVP data layer

The MVP data layer covers the minimum surface required for a
defensible walk-forward evaluation. It has six sublayers:

1. **OHLCV bars.** Open, high, low, close, and (where available)
   volume. Bars must be closed bars only; partial or forming bars are
   never admitted to a run manifest. The OHLC invariants
   `high >= max(open, close)` and `low <= min(open, close)` are
   enforced by `kronos_ops.data_contract.validate_market_csv`.
2. **Asset metadata.** A structured description of the instrument
   (asset class, instrument id, calendar id, and the per-asset-class
   required fields listed below). Pinned by
   `kronos_ops.asset_metadata.InstrumentSpec` and
   `validate_instrument_metadata`.
3. **Calendar / session.** The trading calendar and session windows for
   the instrument. Calendars are referenced by `calendar_id` and must
   resolve to a deterministic session definition the walk-forward
   layer can use.
4. **Friction / cost.** Per-instrument and per-venue friction
   parameters (spread, commission, slippage model parameters). The
   friction layer is what turns gross returns into net returns; a
   result that ignores it reports gross returns only.
5. **Split / walk-forward.** Time-based split manifests that define
   train, validation, and out-of-sample windows. Splits are
   deterministic and recorded with their hash.
6. **Baselines.** Lightweight reference models (for example naive
   directional, mean reversion, buy-and-hold for equity-style series)
   that any candidate model must beat under the same friction and
   walk-forward configuration.

An evaluation is only defensible when all six sublayers are present
and consistent.

## Multi-market asset classes

Kronos supports four market families in the MVP data layer. Each
family declares a fixed set of required metadata keys; validation
fails closed when a key is missing or blank.

### Forex

- **Required metadata:** `base_currency`, `quote_currency`, `pair`.
- **Calendar:** typically a 24x5 calendar with weekend gaps.
- **Friction:** spread and rollover/swap cost. Optional commission
  depending on venue.
- **Notes:** the `pair` field is the canonical human-readable label
  (for example `EUR/USD`).

### Crypto

- **Required metadata:** `symbol`, `venue`, `quote_currency`.
- **Calendar:** typically a 24x7 calendar with no weekend gap.
- **Friction:** maker/taker fees, withdrawal cost where relevant, and
  venue-specific slippage parameters.
- **Notes:** `venue` is mandatory because identical symbols (for
  example `BTCUSDT`) behave differently across venues; the manifest
  must record which venue produced the bars.

### Futures (including CME)

- **Required metadata:** `root_symbol`, `tick_size`, `multiplier`,
  `roll_mask_uri`, `roll_audit_uri`.
- **Contract identification:** either an explicit `contract_id` or a
  `continuous_series_method` (for example `calendar_roll`,
  `open_interest_roll`, `volume_roll`). At least one must be present.
- **Calendar:** exchange-specific (for example `cme_futures`).
- **Friction:** exchange fees, clearing fees, and per-tick slippage.
- **Roll artifacts:** continuous futures series are not admissible
  without both `roll_mask_uri` and `roll_audit_uri`. The mask flags
  bars affected by rolls; the audit records which contracts were
  spliced and at what timestamps. Missing either artifact must fail
  closed: validation refuses to admit the dataset.
- **Numeric guards:** `tick_size` and `multiplier` must be finite
  positive numbers; non-numeric or non-positive values are rejected.

### Equity and ETF

- **Required metadata:** `ticker`, `exchange`, `currency`,
  `corporate_actions_uri`.
- **Calendar:** exchange-specific (for example `us_equities`).
- **Friction:** commission, exchange/SEC fees, slippage, borrow cost
  for short legs.
- **Corporate actions:** `corporate_actions_uri` is required so that
  splits, dividends, mergers, and ticker changes are reconciled
  against the bar series. Missing the URI fails closed.
- **Point-in-time universe:** a later hard gate. Equity/ETF universe
  selection (for example "members of the index as of date D") must be
  point-in-time. Until that gate lands, single-instrument equity
  fixtures are allowed for research, but multi-instrument universe
  studies are deferred.

## Raw vs derived data

The data layer distinguishes two flavors of fields:

- **Raw data.** Anything sourced directly from an exchange or vendor
  feed: OHLCV bars, tick prints, corporate-action announcements, roll
  schedules published by the exchange.
- **Derived data.** Anything computed from raw inputs: returns,
  rolling statistics, regime labels, synthetic continuous series,
  features. Derived fields must record the function and parameters
  that produced them and must not be promoted to raw fields in the
  manifest.

Derived fields are not part of the MVP data manifest contract beyond
what `validate_market_csv` reports (rows, hash, timestamp bounds,
expected frequency). Heavy derivation belongs to the training or
evaluation job that needs it, not to raw data manifests.

## as_of and the no-leakage rule

Every dataset and every external feature carries an `as_of` semantic.
The data layer applies the following rule:

- An external feature, event, or label is admissible at a bar window
  only when its `as_of` timestamp is less than or equal to the window
  close timestamp.
- Raw OHLCV bars must be closed bars; the close timestamp of the bar
  is the earliest moment any downstream system is allowed to see the
  bar's contents.
- No future-leaking joins. A walk-forward fold that pulls a value
  whose `as_of` is after the fold's window close is treated as a
  contract violation and the run is rejected.

This is the no-leakage rule. It applies uniformly across asset
classes and across raw and derived fields. It is the reason
corporate-action streams and roll audits exist as separate
point-in-time artifacts rather than being silently folded into the
bar series.

## Phase-2 schema layers

The following layers are intentionally out of MVP scope. They are
recognized as future schema layers, not as MVP live feeds:

- **News.** Structured news event streams with `as_of` timestamps,
  source attribution, and severity. Phase-2 only.
- **Macro.** Economic releases, central-bank decisions, and macro
  indicators. Each datum carries an `as_of` release timestamp.
  Phase-2 only.
- **Fundamentals.** Issuer fundamentals (earnings, balance-sheet
  items) for equity and ETF universes, point-in-time. Phase-2 only.

When Kronos eventually ingests these layers they will be subject to
the same no-leakage / `as_of` discipline as the MVP layer. They are
not connected to any live feed, and nothing in the tree pretends they
are.

## Hard non-goals for the data layer

- No live trading.
- No broker execution from the data layer.
- No asset-class-specific naming in core abstractions; instrument
  metadata is the seam.
- No silent join of point-in-time artifacts (corporate actions, roll
  audits) into raw bar series; they remain separate referenced URIs.

## Cross-references

- `kronos_ops/asset_metadata.py` defines the `AssetClass` enum,
  `InstrumentSpec`, and the per-class required fields.
- `kronos_ops/data_contract.py` implements `validate_market_csv` and
  the OHLC / monotonic-timestamp / gap checks.
- `tests/fixtures/data_taxonomy/` carries small, deterministic,
  ASCII-only fixtures for forex, crypto, futures, and equity.
- `tests/test_data_taxonomy_fixtures.py` pins the round-trip and
  fail-closed behavior for the fixtures.
