# Dukascopy acquisition and import

`kronos-dukascopy` integrates
[`dukascopy-node` 1.51.0](https://github.com/Leo4815162342/dukascopy-node/tree/33a6c6e3de97fab9904afc80a3a2fac8b46d8bfb).
The catalog preserves all 1,499 instrument IDs and their upstream metadata,
not just FX pairs or XAUUSD. Raw capture supports `tick`, `s1`, `m1`, `m5`,
`m15`, `m30`, `h1`, `h4`, `d1`, and `mn1`. Catalog availability does not prove
that every instrument has data for every interval or date.

The optional connector requires Linux/WSL and Node.js 20 or later; CI uses
Node 22. Install its locked npm dependencies explicitly in the checkout or
installed wheel, without npm install scripts:

```bash
uv run kronos-dukascopy runtime
uv run python -c 'import subprocess; from kronos_ops.dukascopy import runtime_info; subprocess.run(runtime_info()["install_argv"], check=True)'
uv run kronos-dukascopy catalog --summary
uv run kronos-dukascopy catalog --search xauusd
```

The catalog is offline. Fetching prices is not: the downloader's MIT license
does not grant market-data rights.
[Dukascopy's terms](https://www.dukascopy.com/swiss/english/legal-pages/terms-of-use/)
require written permission for automated/database use. Establish permission
for the intended acquisition and ML use before fetching. `rights_reference`
is a caller declaration, not independent verification.

Create a request outside Git. Replace the deliberately invalid `null` with
your actual written-use reference; an unfilled request is rejected:

```json
{
  "operation": "historical",
  "rights_reference": null,
  "config": {
    "instrument": "xauusd",
    "timeframe": "m1",
    "dates": {
      "from": "2025-01-02T00:00:00Z",
      "to": "2025-01-03T00:00:00Z"
    },
    "priceType": "bid",
    "wafMode": "off"
  }
}
```

After authorization, capture both candle sides and import closed bars:

```bash
uv run kronos-dukascopy fetch --request /private/request.json --output-dir /private/capture --paired
uv run kronos-dukascopy import --capture /private/capture/bid.json --paired-capture /private/capture/ask.json --output-dir /private/imported --as-of 2025-01-03T00:00:00Z
```

Both output directories must be absent. Import writes `bars.csv`, `data.json`,
and `import_manifest.json`. Use the resulting `data.json` object as the study's
`data` section, and match `execution.source_quote_basis` to the imported basis.
The existing training contract remains XAUUSD-only and CUDA-only; catalog
coverage does not enable training on other instruments.

Import accepts `m1` candles or ticks, then the research workflow aggregates
M5/M15/H1/H4 locally. It rejects larger upstream candles because aggregation
can conceal forward-filled gaps. Zero-quote-liquidity observations and unclosed
bars are excluded and counted, never filled. Quote liquidity is not traded
volume or tick count; raw evidence is retained while model volume/amount use
explicit absent-feature sentinels. Paired candles preserve both OHLC sides;
mid prices are allowed only from synchronous ticks, before aggregation.

Captures bind the effective request, package/runtime identity, and exact
bytes. Partial paired failures retain the completed side with an `incomplete`
manifest; empty acquisitions exit nonzero. Completion means the declared
acquisition finished, not that provider history or a trading calendar is
complete. Import and direct CSV fine-tuning enforce the declared source hash.

`realtime` is an explicitly dated snapshot, not a subscription. Both operations
use the upstream historical API to preserve units, gap evidence and cache
controls that its realtime wrapper drops. Cache use is opt-in and read-through,
not an offline guarantee. Browser recovery, retries and credential-file caching
are off by default; token-file caching stays disabled. Explicit `wafMode: auto`
uses the caller's browser setup. The private process supervisor reaps detached
descendants on completion or failure; deadline cleanup can add a two-second
grace period.

Local verification exercised the real pinned decoder/API with a generated
offline cache: 48,000 bid and 48,000 ask minute observations produced 48,000
imported bars. This is synthetic pipeline evidence, not a downloaded market
corpus or proof of permission. Browser recovery and live provider prices were
not exercised.
