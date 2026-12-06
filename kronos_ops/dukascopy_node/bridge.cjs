'use strict';

const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const util = require('node:util');

const PACKAGE_VERSION = '1.51.0';
const SOURCE_REVISION = '33a6c6e3de97fab9904afc80a3a2fac8b46d8bfb';
const FORCED = Object.freeze({
  format: 'json', utcOffset: 0, volumes: true, volumeUnits: 'units',
  ignoreFlats: false, wafTokenCache: false, wafTokenCachePath: '',
  failAfterRetryCount: true,
});
const DEFAULTS = Object.freeze({
  priceType: 'bid', batchSize: 1, pauseBetweenBatchesMs: 1000,
  requestIntervalMs: 1000, rateLimitRetryCount: 0, useCache: false,
  cacheFolderPath: '', retryCount: 0, retryOnEmpty: false,
  pauseBetweenRetriesMs: 1000, wafMode: 'off', chromePath: '',
  wafTimeoutMs: 60000, timeoutMs: 120000, ...FORCED,
});
const CONFIG_KEYS = new Set(['instrument', 'timeframe', 'dates', ...Object.keys(DEFAULTS)]);
let loaded;

function object(value, label) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error(`${label} must be an object`);
  }
}

function keys(value, allowed, label) {
  object(value, label);
  for (const key of Object.keys(value)) {
    if (!allowed.has(key)) throw new Error(`Unknown ${label} key: ${key}`);
  }
}

function integer(value, min, max, label) {
  if (!Number.isSafeInteger(value) || value < min || value > max) {
    throw new Error(`${label} must be an integer between ${min} and ${max}`);
  }
}

function date(value, label) {
  const match = typeof value === 'string' && /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,3}))?(Z|[+-]\d{2}:\d{2})$/.exec(value);
  if (!match) throw new Error(`${label} must be timezone-aware ISO 8601 (millisecond precision or less)`);
  const [, y, m, d, h, minute, s] = match;
  const year = Number(y);
  const month = Number(m);
  const days = [31, year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0) ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
  const timestamp = Date.parse(value);
  if (month < 1 || month > 12 || Number(d) < 1 || Number(d) > days[month - 1] || Number(h) > 23 || Number(minute) > 59 || Number(s) > 59 || !Number.isFinite(timestamp)) {
    throw new Error(`${label} is not a valid calendar timestamp`);
  }
  return new Date(timestamp).toISOString();
}

function sha256(filename) {
  return crypto.createHash('sha256').update(fs.readFileSync(filename)).digest('hex');
}

function loadUpstream() {
  if (loaded) return loaded;
  let packagePath;
  try {
    packagePath = require.resolve('dukascopy-node/package.json');
  } catch {
    throw new Error(`Missing dukascopy-node ${PACKAGE_VERSION}; run npm ci --ignore-scripts --no-bin-links --prefix ${JSON.stringify(__dirname)}`);
  }
  const manifest = JSON.parse(fs.readFileSync(packagePath, 'utf8'));
  if (manifest.version !== PACKAGE_VERSION) {
    throw new Error(`Expected dukascopy-node ${PACKAGE_VERSION}, found ${manifest.version}`);
  }
  const entry = require.resolve('dukascopy-node');
  const upstream = require(entry);
  for (const id of Object.keys(upstream.Instrument)) {
    if (!Object.hasOwn(upstream.instrumentMetaData, id)) throw new Error(`Upstream instrument has no metadata: ${id}`);
  }
  loaded = {
    upstream,
    runtime: {
      node_version: process.version, node_executable: process.execPath,
      platform: process.platform, architecture: process.arch,
      package_name: manifest.name, package_version: manifest.version,
      package_entry: entry, package_entry_sha256: sha256(entry),
      package_manifest_sha256: sha256(packagePath),
      bridge_sha256: sha256(__filename),
      package_lock_sha256: sha256(path.join(__dirname, 'package-lock.json')),
    },
  };
  return loaded;
}

function validateRequest(input) {
  object(input, 'request');
  if (input.operation === 'catalog') {
    keys(input, new Set(['operation']), 'request');
    return { operation: 'catalog' };
  }
  if (input.operation !== 'historical' && input.operation !== 'realtime') {
    throw new Error('operation must be catalog, historical, or realtime');
  }
  keys(input, new Set(['operation', 'rights_reference', 'config']), 'request');
  if (typeof input.rights_reference !== 'string' || !input.rights_reference.trim()) {
    throw new Error('Acquisition requires a nonempty rights_reference; this declaration is not independent verification of provider permission');
  }
  keys(input.config, CONFIG_KEYS, 'config');
  const config = { ...DEFAULTS, ...input.config };
  for (const [key, value] of Object.entries(FORCED)) {
    if (config[key] !== value) throw new Error(`${key} must be ${JSON.stringify(value)}`);
  }
  const { upstream } = loadUpstream();
  if (typeof config.instrument !== 'string' || !Object.hasOwn(upstream.Instrument, config.instrument)) {
    throw new Error('instrument must be an exact upstream catalog id');
  }
  if (typeof config.timeframe !== 'string' || !Object.hasOwn(upstream.Timeframe, config.timeframe)) {
    throw new Error('timeframe must be an explicit upstream timeframe');
  }
  if (!['bid', 'ask'].includes(config.priceType)) throw new Error('priceType must be bid or ask');
  keys(config.dates, new Set(['from', 'to']), 'dates');
  config.dates = { from: date(config.dates.from, 'dates.from'), to: date(config.dates.to, 'dates.to') };
  if (Date.parse(config.dates.from) >= Date.parse(config.dates.to)) throw new Error('dates.from must precede dates.to');
  integer(config.batchSize, 1, 100, 'batchSize');
  for (const key of ['pauseBetweenBatchesMs', 'requestIntervalMs', 'pauseBetweenRetriesMs']) integer(config[key], 0, 2147483647, key);
  for (const key of ['retryCount', 'rateLimitRetryCount']) integer(config[key], 0, 100, key);
  for (const key of ['wafTimeoutMs', 'timeoutMs']) integer(config[key], 1, 3600000, key);
  for (const key of ['useCache', 'retryOnEmpty']) {
    if (typeof config[key] !== 'boolean') throw new Error(`${key} must be boolean`);
  }
  for (const key of ['cacheFolderPath', 'chromePath']) {
    if (typeof config[key] !== 'string' || config[key].includes('\0')) throw new Error(`${key} must be a string without NUL characters`);
  }
  if (!['off', 'auto'].includes(config.wafMode)) throw new Error('wafMode must be off or explicitly auto');
  if (config.chromePath && config.wafMode !== 'auto') throw new Error('chromePath requires explicit wafMode auto');
  if (config.useCache && !config.cacheFolderPath.trim()) throw new Error('useCache requires an explicit cacheFolderPath');
  if (!config.useCache && config.cacheFolderPath) throw new Error('cacheFolderPath requires useCache true');
  if (config.useCache) config.cacheFolderPath = path.resolve(config.cacheFolderPath);
  return { operation: input.operation, rights_reference: input.rights_reference, config };
}

async function runRequest(input) {
  const request = validateRequest(input);
  const { upstream, runtime } = loadUpstream();
  const identity = {
    schema_version: 1, provider: 'dukascopy', package_version: PACKAGE_VERSION,
    source_revision: SOURCE_REVISION, runtime,
  };
  if (request.operation === 'catalog') {
    return {
      ...identity, timeframes: Object.values(upstream.Timeframe),
      instruments: Object.keys(upstream.instrumentMetaData).sort().map(id => ({ id, metadata: upstream.instrumentMetaData[id] })),
    };
  }
  const { config } = request;
  const { timeoutMs, ...apiConfig } = config;
  // The upstream validator mutates dates, so never hand it the provenance object.
  apiConfig.dates = { ...config.dates };
  const normalized = upstream.normaliseDates({
    instrument: config.instrument, timeframe: config.timeframe, utcOffset: 0,
    startDate: new Date(config.dates.from), endDate: new Date(config.dates.to),
  });
  let timer;
  try {
    // With explicit dates, upstream realtime is a historical snapshot delegator,
    // but it discards units/gap/cache controls. Call the public historical API
    // directly for both operations rather than altering upstream global defaults.
    const acquisition = upstream.getHistoricalRates(apiConfig);
    const rows = await Promise.race([
      acquisition,
      new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error(`Acquisition exceeded timeoutMs=${timeoutMs}`)), timeoutMs);
      }),
    ]);
    if (!Array.isArray(rows)) throw new Error('Upstream did not return a JSON row array');
    // JSON.stringify otherwise silently turns non-finite prices into null.
    for (const row of rows) {
      object(row, 'upstream row');
      for (const value of Object.values(row)) {
        if (typeof value !== 'number' || !Number.isFinite(value)) throw new Error('Upstream returned a non-finite or nonnumeric row field');
      }
    }
    return {
      ...identity, operation: request.operation, instrument: config.instrument,
      timeframe: config.timeframe, price_type: config.timeframe === 'tick' ? 'both' : config.priceType,
      request: config, rights_reference: request.rights_reference,
      rights_status: 'caller_declared_not_independently_verified',
      captured_at: new Date().toISOString(), synthetic: false,
      acquisition_api: 'getHistoricalRates',
      acquisition_semantics: 'bounded_snapshot_not_stream',
      upstream_window: { from: normalized[0].toISOString(), to: normalized[1].toISOString() },
      coverage_status: rows.length === 0 ? 'empty' : 'returned_rows_not_proof_of_complete_history',
      rows,
    };
  } finally {
    clearTimeout(timer);
  }
}

async function main() {
  // Reserve stdout for exactly one protocol document, including library logs.
  for (const method of ['log', 'info', 'debug', 'warn', 'error']) {
    console[method] = (...args) => process.stderr.write(`${util.format(...args)}\n`);
  }
  let response;
  let exitCode = 0;
  try {
    let size = 0;
    const chunks = [];
    for await (const chunk of process.stdin) {
      size += chunk.length;
      if (size > 1024 * 1024) throw new Error('JSON request exceeds 1 MiB');
      chunks.push(chunk);
    }
    response = await runRequest(JSON.parse(Buffer.concat(chunks).toString('utf8')));
  } catch (error) {
    exitCode = 1;
    const message = error instanceof Error ? error.message : JSON.stringify(error);
    response = { schema_version: 1, provider: 'dukascopy', error: { message } };
    process.stderr.write(`${message}\n`);
  }
  // Exiting after the write callback also ends pending upstream work on timeout;
  // the upstream public APIs do not provide cancellation for an entire capture.
  process.stdout.write(`${JSON.stringify(response)}\n`, () => process.exit(exitCode));
}

module.exports = { runRequest, validateRequest, PACKAGE_VERSION, SOURCE_REVISION };
if (require.main === module) main();
