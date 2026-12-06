'use strict';

// All transport in this suite is synthetic. These are decoder/API controls, not
// market observations or evidence of provider rights. Never persist test output
// as a real acquisition capture (the production envelope is synthetic:false).
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { spawnSync } = require('node:child_process');
const upstream = require('dukascopy-node');
const { runRequest, validateRequest, PACKAGE_VERSION, SOURCE_REVISION } = require('./bridge.cjs');

const FROM = '2024-01-02T00:00:00.000Z';
const TO = '2024-01-02T00:03:00.000Z';
const START = Date.parse(FROM);
const originalFetch = globalThis.fetch;
let fetchHandler;
// Fail closed: no test can accidentally call the real provider on a cache miss.
globalThis.fetch = (...args) => {
  if (!fetchHandler) throw new Error('Offline test forbids network access');
  return fetchHandler(...args);
};
test.after(() => { globalThis.fetch = originalFetch; });
test.afterEach(() => { fetchHandler = undefined; });

function request(operation = 'historical', extra = {}) {
  return {
    operation, rights_reference: 'SYNTHETIC-OFFLINE-CONTROL-NOT-PROVIDER-PERMISSION',
    config: {
      instrument: 'xauusd', timeframe: 'm1', dates: { from: FROM, to: TO },
      requestIntervalMs: 0, pauseBetweenBatchesMs: 0, ...extra,
    },
  };
}

function candleData() {
  return {
    timestamp: START, shift: 60000, multiplier: 0.1,
    open: 2000, high: 2000.5, low: 1999.5, close: 2000,
    times: [0, 2, 1], opens: [0, 10, 10], highs: [0, 10, 10],
    lows: [0, 10, 10], closes: [0, 10, 10], volumes: [0.000005, 0.000007, 0.000009],
  };
}

function tickData() {
  return {
    timestamp: START, multiplier: 0.1, ask: 2000.2, bid: 2000,
    times: [1000, 0, 60000], asks: [0, 1, -2], bids: [0, 1, -1],
    askVolumes: [10, 12, 8], bidVolumes: [20, 22, 18],
  };
}

function urlsFor(input) {
  return upstream.generateUrls({
    instrument: input.config.instrument, timeframe: input.config.timeframe,
    priceType: input.config.priceType || 'bid',
    startDate: new Date(input.config.dates.from), endDate: new Date(input.config.dates.to),
  });
}

async function seedCache(directory, input, fixture) {
  const manager = new upstream.CacheManager({ cacheFolderPath: directory });
  const results = await manager.writeItemsToCache(urlsFor(input).map(url => ({
    url, buffer: Buffer.from(JSON.stringify(fixture)),
  })));
  assert.ok(results.every(result => result.status === 'fulfilled'));
}

function serve(input, fixture) {
  const allowed = new Set(urlsFor(input));
  const calls = [];
  fetchHandler = async (url, options) => {
    assert.ok(allowed.has(url), `Unexpected outbound URL: ${url}`);
    assert.equal(options.redirect, 'error');
    assert.equal(options.headers.cookie, undefined);
    calls.push(url);
    return new Response(JSON.stringify(fixture), { headers: { 'content-type': 'application/json' } });
  };
  return calls;
}

test('catalog exactly preserves the complete pinned metadata and every timeframe offline', async () => {
  const catalog = await runRequest({ operation: 'catalog' });
  assert.equal(catalog.package_version, PACKAGE_VERSION);
  assert.equal(catalog.source_revision, SOURCE_REVISION);
  assert.deepEqual(catalog.timeframes, Object.values(upstream.Timeframe));
  assert.deepEqual(catalog.instruments.map(row => row.id), Object.keys(upstream.instrumentMetaData).sort());
  assert.ok(catalog.instruments.length > 1000);
  for (const row of catalog.instruments) assert.deepEqual(row.metadata, upstream.instrumentMetaData[row.id]);
  for (const id of Object.keys(upstream.Instrument)) assert.ok(catalog.instruments.some(row => row.id === id));
  for (const key of ['package_entry_sha256', 'package_manifest_sha256', 'bridge_sha256', 'package_lock_sha256']) {
    assert.match(catalog.runtime[key], /^[a-f0-9]{64}$/);
  }
  assert.deepEqual(await runRequest({ operation: 'catalog' }), catalog);
});

test('requests reject unknown keys, ambiguous dates, altered raw semantics, and implicit cache paths', () => {
  const invalid = [
    { operation: 'other' }, { operation: 'catalog', config: {} },
    { ...request(), extra: true }, { ...request(), rights_reference: ' ' },
    request('historical', { unknown: true }), request('historical', { instrument: 'XAUUSD' }),
    request('historical', { timeframe: '1m' }), request('historical', { timeframe: undefined }),
    request('historical', { dates: { from: '2024-01-02', to: TO } }),
    request('historical', { dates: { from: '2024-02-30T00:00:00Z', to: TO } }),
    request('historical', { dates: { from: TO, to: FROM } }),
    request('historical', { dates: { from: FROM, to: TO, extra: true } }),
    request('historical', { volumes: false }), request('historical', { volumeUnits: 'millions' }),
    request('historical', { ignoreFlats: true }), request('historical', { utcOffset: 1 }),
    request('historical', { format: 'array' }), request('historical', { wafTokenCache: true }),
    request('historical', { wafTokenCachePath: '/tmp/no-secret-file' }),
    request('historical', { failAfterRetryCount: false }), request('historical', { batchSize: 0 }),
    request('historical', { retryCount: -1 }), request('historical', { useCache: true }),
    request('historical', { cacheFolderPath: '/tmp/unused' }), request('historical', { timeoutMs: 0 }),
    request('historical', { chromePath: '/not-a-browser' }),
    request('historical', { last: 10 }),
  ];
  for (const input of invalid) assert.throws(() => validateRequest(input));
  const normalized = validateRequest(request('realtime', { dates: {
    from: '2024-01-02T01:00:00+01:00', to: '2024-01-02T01:03:00+01:00',
  } }));
  assert.deepEqual(normalized.config.dates, { from: FROM, to: TO });
  assert.equal(normalized.config.wafMode, 'off');
  assert.equal(normalized.config.wafTokenCache, false);
  assert.equal(normalized.config.retryCount, 0);
  assert.equal(normalized.config.rateLimitRetryCount, 0);
});

for (const operation of ['historical', 'realtime']) {
  test(`${operation}: actual upstream API decodes cached candles, keeps zero-volume gaps and exact units`, async () => {
    const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'kronos-duka-cache-'));
    try {
      const input = request(operation, { useCache: true, cacheFolderPath: directory });
      await seedCache(directory, input, candleData());
      const defaults = Object.fromEntries(Object.entries(upstream.schema).map(([key, rule]) => [key, rule.default]));
      const capture = await runRequest(input);
      assert.deepEqual(capture.rows, [
        { timestamp: START, open: 2000, high: 2000.5, low: 1999.5, close: 2000, volume: 5 },
        { timestamp: START + 60000, open: 2000, high: 2000, low: 2000, close: 2000, volume: 0 },
        { timestamp: START + 120000, open: 2001, high: 2001.5, low: 2000.5, close: 2001, volume: 7 },
      ]);
      assert.equal(capture.acquisition_api, 'getHistoricalRates');
      assert.equal(capture.acquisition_semantics, 'bounded_snapshot_not_stream');
      assert.equal(capture.request.volumeUnits, 'units');
      assert.equal(capture.request.ignoreFlats, false);
      assert.equal(capture.request.volumes, true);
      assert.equal(capture.request.utcOffset, 0);
      assert.equal(capture.request.format, 'json');
      assert.equal(capture.price_type, 'bid');
      assert.equal(capture.rights_reference, input.rights_reference);
      assert.equal(capture.rights_status, 'caller_declared_not_independently_verified');
      assert.equal(capture.coverage_status, 'returned_rows_not_proof_of_complete_history');
      assert.equal(capture.synthetic, false);
      assert.deepEqual(input.config.dates, { from: FROM, to: TO });
      assert.deepEqual(Object.fromEntries(Object.entries(upstream.schema).map(([key, rule]) => [key, rule.default])), defaults);
    } finally {
      await fs.rm(directory, { recursive: true, force: true });
    }
  });

  test(`${operation}: actual HTTP/decoder path preserves tick order and both quote sides`, async () => {
    const input = request(operation, { timeframe: 'tick', priceType: 'ask' });
    const calls = serve(input, tickData());
    const capture = await runRequest(input);
    assert.equal(calls.length, 1);
    assert.equal(capture.price_type, 'both');
    assert.deepEqual(capture.rows, [
      { timestamp: START + 1000, askPrice: 2000.2, bidPrice: 2000, askVolume: 10, bidVolume: 20 },
      { timestamp: START + 1000, askPrice: 2000.3, bidPrice: 2000.1, askVolume: 12, bidVolume: 22 },
      { timestamp: START + 61000, askPrice: 2000.1, bidPrice: 2000, askVolume: 8, bidVolume: 18 },
    ]);
  });

  test(`${operation}: empty data is explicit, not a complete-history claim`, async () => {
    const input = request(operation);
    const fixture = candleData();
    for (const key of ['times', 'opens', 'highs', 'lows', 'closes', 'volumes']) fixture[key] = [];
    serve(input, fixture);
    const capture = await runRequest(input);
    assert.deepEqual(capture.rows, []);
    assert.equal(capture.coverage_status, 'empty');
  });

  test(`${operation}: WAF off fails without loading browser or retrying`, async () => {
    let calls = 0;
    fetchHandler = async () => {
      calls++;
      return new Response('', { status: 202, headers: { 'x-amzn-waf-action': 'challenge' } });
    };
    await assert.rejects(runRequest(request(operation)), /WAF|challenge/i);
    assert.equal(calls, 1);
    assert.equal(Object.keys(require.cache).some(filename => filename.includes(`${path.sep}playwright-core${path.sep}`)), false);
  });

  test(`${operation}: rate limiting fails with no implicit recovery budget`, async () => {
    let calls = 0;
    fetchHandler = async () => { calls++; return new Response('', { status: 429 }); };
    await assert.rejects(runRequest(request(operation)), /429|rate.limit/i);
    assert.equal(calls, 1);
  });
}

test('all upstream timeframes are executable through actual aggregation with synthetic HTTP data', async () => {
  for (const timeframe of Object.values(upstream.Timeframe)) {
    const input = request('historical', { timeframe });
    let fixture;
    if (timeframe === 'tick' || timeframe === 's1') {
      fixture = tickData();
    } else {
      fixture = candleData();
      if (timeframe === 'h1' || timeframe === 'h4') fixture.shift = 3600000;
      if (timeframe === 'd1' || timeframe === 'mn1') fixture.shift = 86400000;
    }
    const calls = serve(input, fixture);
    const capture = await runRequest(input);
    assert.ok(calls.length > 0);
    assert.ok(capture.rows.length > 0, timeframe);
    assert.equal(capture.timeframe, timeframe);
  }
});

test('malformed payload errors do not turn into empty successful captures', async () => {
  const input = request();
  const fixture = candleData();
  fixture.highs = [];
  serve(input, fixture);
  await assert.rejects(runRequest(input), /Invalid Dukascopy JSON|column lengths/);
});

test('explicit retry control retries an HTTP failure using the actual fetcher', async () => {
  let calls = 0;
  fetchHandler = async () => {
    calls++;
    return calls === 1 ? new Response('', { status: 503 }) : new Response(JSON.stringify(candleData()), {
      headers: { 'content-type': 'application/json' },
    });
  };
  const capture = await runRequest(request('historical', { retryCount: 1, pauseBetweenRetriesMs: 0 }));
  assert.equal(calls, 2);
  assert.equal(capture.rows.length, 3);
  assert.equal(capture.request.retryCount, 1);
});

test('stdio accepts exactly one JSON document and is independent of working directory', () => {
  const bridge = path.join(__dirname, 'bridge.cjs');
  for (const [input, status] of [['{"operation":"catalog"}', 0], ['{}{}', 1], ['{"operation":"wat"}', 1]]) {
    const result = spawnSync(process.execPath, [bridge], { input, cwd: os.tmpdir(), encoding: 'utf8', maxBuffer: 8 * 1024 * 1024 });
    assert.equal(result.status, status, result.stderr);
    const response = JSON.parse(result.stdout);
    assert.equal(response.schema_version, 1);
    if (status === 1) assert.ok(response.error.message);
    else assert.equal(response.package_version, PACKAGE_VERSION);
  }
});

test('process deadline ends pending real-package acquisition and emits one JSON error', async () => {
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'kronos-duka-timeout-'));
  try {
    const preload = path.join(directory, 'offline.cjs');
    await fs.writeFile(preload, 'globalThis.fetch = () => new Promise(() => {});\n');
    const result = spawnSync(process.execPath, ['--require', preload, path.join(__dirname, 'bridge.cjs')], {
      input: JSON.stringify(request('historical', { timeoutMs: 10 })),
      cwd: os.tmpdir(), encoding: 'utf8', timeout: 10000,
    });
    assert.equal(result.status, 1, result.stderr);
    assert.match(JSON.parse(result.stdout).error.message, /exceeded timeoutMs=10/);
  } finally {
    await fs.rm(directory, { recursive: true, force: true });
  }
});
