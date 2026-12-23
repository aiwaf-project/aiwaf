// Explicit WASM-owned request engine. Node owns transport and immediate filesystem I/O.
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');
const { performance } = require('perf_hooks');
const { createRequestPipeline } = require('./wasmAdapter');
const { rateLimitAddress } = require('./runtimeUtils');
const crawlerVerification = require('./crawlerVerification');
const wasmChecks = require('./wasmChecks');
// Monitor mode's would-be blocks the pipeline remembers, as the engines bound theirs.
const MAX_MONITOR_BLOCKS = 10000;
const routeRisks = require('./routeRisks');
const { ALL_MIDDLEWARES, createRoutePlan } = require('./pathRules');
const { getEffectivePathRules, loadManifest } = require('./pathManifest');
const { getRequestIp } = require('./runtimeUtils');

// RATE_LIMIT names accepted in path rules, as in the regular rate limiter.
const RATE_KEYS = {
  window: ['WINDOW_SEC', 'WINDOW', 'window_seconds', 'windowSeconds'],
  max: ['MAX_REQ', 'MAX', 'max_requests', 'maxRequests'],
  flood: ['FLOOD_REQ', 'FLOOD', 'flood_threshold', 'floodThreshold']
};
function rateOverrides(rule = {}) {
  const limits = {};
  for (const [name, keys] of Object.entries(RATE_KEYS)) {
    const key = keys.find(k => rule[k] !== undefined && rule[k] !== null);
    if (key === undefined) continue;
    const value = Number(rule[key]);
    if (!Number.isFinite(value) || (name !== 'window' && !Number.isInteger(value))) throw new Error(`RATE_LIMIT ${key} must be a number`);
    limits[name] = value;
  }
  return limits;
}

const LOG_HEADER = 'timestamp,ip,method,path,status,response_time_ms,blocked,reason,country,user_agent\n';
const BLOCK_HEADER = 'ip,expires_at,reason\n';
const KEYWORD_HEADER = 'keyword\n';
const DEFER_BODY = Symbol('aiwaf.native.defer-body');
function writer(file, header, durable) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  if (fs.existsSync(file) && fs.statSync(file).size) {
    const fd = fs.openSync(file, 'r');
    try {
      const bytes = Buffer.alloc(Buffer.byteLength(header));
      fs.readSync(fd, bytes, 0, bytes.length, 0);
      if (bytes.toString() !== header) throw new Error(`Incompatible native CSV schema: ${file}`);
    } finally { fs.closeSync(fd); }
  }
  const fd = fs.openSync(file, 'a');
  const append = row => {
    const buffer = Buffer.from(row);
    let offset = 0;
    while (offset < buffer.length) {
      const written = fs.writeSync(fd, buffer, offset, buffer.length - offset);
      if (!written) throw new Error('Native CSV append made no progress');
      offset += written;
    }
    if (durable) fs.fsyncSync(fd);
  };
  try { if (!fs.statSync(file).size) append(header); } catch (error) { fs.closeSync(fd); throw error; }
  return { append, close() { fs.closeSync(fd); } };
}
// Startup only: quoted newlines and commas must round-trip persisted native CSV.
function readRows(file, expected) {
  const text = fs.readFileSync(file, 'utf8');
  const rows = []; let row = [], value = '', quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === '"') {
      if (quoted && text[i + 1] === '"') { value += '"'; i++; }
      else quoted = !quoted;
    } else if (!quoted && (ch === ',' || ch === '\n')) {
      row.push(value); value = '';
      if (ch === '\n') { rows.push(row); row = []; }
    } else value += ch;
  }
  if (quoted || row.length || value) throw new Error('Incomplete native policy CSV');
  if (rows.shift()?.join(',') !== expected.join(',')) throw new Error('Invalid native policy schema');
  return rows.map(cells => {
    if (cells.length !== expected.length) throw new Error('Invalid native policy CSV row');
    return Object.fromEntries(expected.map((key, index) => [key, cells[index]]));
  });
}
// The content types whose bodies are inspected, as in Python. A multipart form is checked by
// its first max bytes; other bodies (binary uploads) pass through unread.
function inspectable(req) {
  const media = String(req.headers?.['content-type'] || '').split(';', 1)[0].trim().toLowerCase();
  return ['application/json', 'application/x-www-form-urlencoded', 'application/xml', 'text/xml', 'multipart/form-data'].includes(media)
    || (jsonRecords(media) && !inflatable(req)) || media.endsWith('+json') || media.endsWith('+xml');
}
// Compressed JSON records are read as a body of another type is, by inflateStart.
const inflatable = req => ['gzip', 'x-gzip', 'deflate', 'br'].includes(encodingOf(req));
// A body of another or missing type, read anyway as Python's and PHP's adapters read it: many apps
// decode JSON whatever the header says, so a text/plain body would otherwise reach them unchecked.
// Only one that starts with {, [ or < is checked, and refused past the budget (see safeBody);
// binary uploads pass unread as before.
const SNIFFED_METHODS = new Set(['POST', 'PUT', 'PATCH', 'DELETE']);
function sniffed(req) {
  // Other methods, such as GET or OPTIONS, are read when they declare a body.
  return !inspectable(req) && (SNIFFED_METHODS.has(String(req.method || '').toUpperCase()) || declaredBody(req));
}
function declaredBody(req) {
  return Number(req.headers?.['content-length'] || 0) > 0 || !!req.headers?.['transfer-encoding'];
}
// An unparsed body this adapter can read itself: unread, and not compressed unless only its start tells
// whether it's checked (see inflateStart).
// The route checks read a compressed one too: with the general check on, it's refused.
function readable(req, compressed = false) {
  return req.body === undefined && declaredBody(req) && (sniffed(req) || (inspectable(req) && (compressed || encodingOf(req) === 'identity')))
    && typeof req.read === 'function' && typeof req.unshift === 'function' && !req.readableEnded;
}
const PEEKED = Symbol('aiwaf.native.peeked-body');
// Set on a request that the profile or the stores exempt.
const EXEMPT = Symbol('aiwaf.native.exempt');
// A multipart body that can't be checked: a text field too large, or a shape parsers disagree on.
const OVER_BUDGET = Buffer.alloc(0);
const { underPrefix } = require('./exemptionStore');
const { jsonRecords, recordType, peekBody, isMultipart, watchFields, wholeForm, fromBoundary, refuseLate, unreadableCharset, readBody, looksStructured, encodingOf, inflateStart } = require('./bodyPeek');
// The bytes of a multipart body that fit the check. The query is counted twice in it, as sent and parsed.
function formBudget(req, limit) {
  return Math.max(0, limit - 2 * Buffer.byteLength(String(req.originalUrl || req.url || '').split('?').slice(1).join('?')));
}
// A whole multipart body as the engine should check it: itself, the part that was refused, or
// OVER_BUDGET when it can't be checked.
function checkedForm(req, form, limit, check) {
  let last = null;
  const finding = wholeForm(req, form, limit, part => { last = part; return check(part); });
  if (!finding) return form;
  return finding.status === 413 ? OVER_BUDGET : last;
}
// A compressed body as the app will read it, or null when it can't be: larger than the limit, cut
// short, or in another encoding.
function decompressed(body, encoding, limit) {
  const read = { gzip: zlib.gunzipSync, 'x-gzip': zlib.gunzipSync, br: zlib.brotliDecompressSync, deflate: zlib.inflateSync }[encoding];
  if (!read) return null;
  try { return read(body, { maxOutputLength: limit }); } catch (_) { /* deflate has a form without a header too */ }
  try { return encoding === 'deflate' ? zlib.inflateRawSync(body, { maxOutputLength: limit }) : null; } catch (_) { return null; }
}
// Text that isn't a multipart form but starts like one, which the engine would read as files.
const plainText = value => (typeof value === 'string' && /^[\r\n]*--/.test(value) ? `&${value}` : value);
// The keys of a parsed document, all together.
const keyCount = value => (value && typeof value === 'object'
  ? Object.values(value).reduce((count, item) => count + keyCount(item), Array.isArray(value) ? 0 : Object.keys(value).length) : 0);
// A JSON text as a body parser would give it, or the text itself when an object has the same name
// twice: JSON.parse keeps the last value, and the engine checks both.
function parsed(text) {
  const value = JSON.parse(text);
  let names = 0;
  for (const found of text.matchAll(/"[^"\\]*(?:\\[^][^"\\]*)*"(\s*:)?/g)) if (found[1]) names += 1;
  return names > keyCount(value) ? text : plainText(value);
}
// A multipart form goes to the engine as formText: 'latin1', one character per byte, so files keep
// their bytes, or 'utf8' for an engine that doesn't read that.
function safeBody(req, limit, check, formText = 'utf8', checkText = null) {
  const other = body => sniffed(req) && !recordType(req) && !looksStructured(body, limit);
  const peeked = req[PEEKED];
  if (peeked === OVER_BUDGET) return { body: null, exhausted: true };
  if ((peeked?.length || (req.body instanceof Uint8Array && req.body.length)) && unreadableCharset(req)) return { body: null, exhausted: true };
  const bytes = peeked || (req.body instanceof Uint8Array ? req.body : null);
  // The bytes as the application decodes them, for the route checks: text loses UTF-16.
  let raw;
  if (bytes?.length && bytes.length <= limit && checkText && !isMultipart(req) && !other(bytes)) {
    const views = readBody(req, Buffer.from(bytes));
    if (!views) return { body: null, exhausted: true };
    raw = views[1] ?? views[0];
    if (views.length > 1) {
      // The engine takes one body: the reading with a finding, or else the decoded text. Bytes that
      // aren't UTF-8 count once in a row, or they'd take more of the budget than the text.
      const read = views.map(view => {
        const text = view.toString('utf8').replace(/\ufffd{2,}/g, '\ufffd');
        try { return parsed(text); } catch (_) { return plainText(text); }
      });
      const hit = read.findIndex(value => checkText(value));
      return { body: read[hit === -1 ? 1 : hit], exhausted: false, raw };
    }
  }
  if (peeked) {
    // A large upload is checked by its start here; its later text fields as the app reads them.
    if (isMultipart(req)) {
      return { body: fromBoundary(req, peeked.subarray(0, formBudget(req, limit))).toString(formText), exhausted: false };
    }
    if (other(peeked)) return { body: null, exhausted: false };
    if (peeked.length > limit) return { body: null, exhausted: true };
    const text = peeked.toString('utf8');
    // JSON is parsed here, as a body parser would, so it's checked exactly like a parsed body.
    if (/json/.test(String(req.headers?.['content-type'])) || (sniffed(req) && /^\s*[[{]/.test(text))) {
      try { return { body: parsed(text), exhausted: false, raw }; } catch (_) { /* checked as text */ }
    }
    return { body: plainText(text), exhausted: false, raw };
  }
  const body = req.body;
  if (body === undefined || (body && typeof body.pipe === 'function')) {
    // An upload or other body that isn't inspected passes unread. An inspectable one this
    // adapter couldn't read (compressed, or already consumed) can't be checked.
    return { body: null, exhausted: declaredBody(req) && (inspectable(req) || recordType(req)) };
  }
  try {
    // A form left raw, as by express.raw().
    const form = isMultipart(req) && (Buffer.isBuffer(body) || typeof body === 'string') ? Buffer.from(body) : null;
    const checked = form && checkedForm(req, form, limit, check);
    if (checked === OVER_BUDGET) return { body: null, exhausted: true };
    const value = form ? fromBoundary(req, checked).toString(formText)
      : plainText(Buffer.isBuffer(body) ? body.toString('utf8') : body);
    const encoded = JSON.stringify(value);
    if (encoded === undefined || Buffer.byteLength(encoded) > limit * 8) return { body: null, exhausted: true };
    return { body: value, exhausted: false, raw };
  } catch (_) { return { body: null, exhausted: true }; }
}
// Express trust proxy controls forwarded-IP handling. Never trust XFF directly.
function peerIp(req) {
  return String(req.ip || req.socket?.remoteAddress || 'unknown').replace(/^::ffff:/, '');
}
// A model saved by `aiwaf train`, as the regular middleware's file storage keeps it.
async function readModelFile(file) {
  const data = JSON.parse(await fs.promises.readFile(file, 'utf8'));
  if (data?.model_type !== 'aiwaf_wasm.IsolationForest' || !data.model_state) {
    throw new Error(`${file} isn't a model the native pipeline can use. Retrain with: aiwaf train`);
  }
  return require('./wasmAdapter').createIsolationForestFromJSON(data.model_state);
}
// A model from the app's model store, read as the regular anomaly check reads it: none when
// the store has none or can't be read. A model in the older JavaScript format can't be used.
async function loadedModel(load) {
  let data = null;
  try { data = await load(); } catch (_) { data = null; }
  if (!data) return null;
  if (data.model_type !== 'aiwaf_wasm.IsolationForest' || !data.model_state) {
    throw new Error('The stored model is in an older format the native pipeline can\'t load. Retrain with: aiwaf train');
  }
  return require('./wasmAdapter').createIsolationForestFromJSON(data.model_state);
}
const COUNTRY = Symbol('aiwaf.country');
// Node.js's regular anomaly check (the ai_anomaly stage in lib/wafMiddleware.js): for a path
// with no known route, the regular model's verdict on the request's features, then its recent
// history from the request log. Resolves to a block reason, or null.
async function createRegularAnomaly(opts) {
  const anomalyDetector = require('./anomalyDetector');
  const featureUtils = require('./featureUtils');
  featureUtils.init(opts);
  await anomalyDetector.init(opts);
  return {
    start: req => featureUtils.markRequestStart(req),
    async check(req, ip) {
      if (require('./wafMiddleware').matchesKnownRoute(req.app, req.path || req.url || '/')) return null;
      const features = await featureUtils.extractFeatures(req);
      if (!(await anomalyDetector.isAnomalous(features)) || !anomalyDetector.isModelSufficientlyTrained()) return null;
      const now = Date.now();
      let rows = [];
      try { rows = await require('./requestLogStore').recent(5000); } catch (_) { rows = []; }
      const recent = rows.filter(row => row.ip_address === ip)
        .map(row => ({ timestamp: row.created_at ? new Date(row.created_at).getTime() : now, path: row.path,
          status: Number(row.status || 0), responseTime: Number(row.response_time_ms || 0) }))
        .filter(entry => now - entry.timestamp <= 5 * 60 * 1000);
      const stats = await anomalyDetector.analyzeRecentBehaviorAccelerated(recent);
      return stats && stats.should_block
        ? `AI anomaly + scanning 404s (total:${stats.max_404s}, scanning:${stats.scanning_404s}, kw:${stats.avg_kw_hits.toFixed(1)}, burst:${stats.avg_burst.toFixed(1)})`
        : null;
    }
  };
}
// Recorded for the regular request logger, as the regular middleware records its blocks.
function markBlocked(res, reason, country = '') {
  if (!res.locals) res.locals = {};
  res.locals.aiwafDecision = { blocked: true, reason, country };
}
function headers(raw = {}) {
  return Object.fromEntries(Object.entries(raw).map(([key, value]) => [
    ['content-type', 'content-length'].includes(key.toLowerCase()) ? key.toUpperCase().replace(/-/g, '_') : `HTTP_${key.toUpperCase().replace(/-/g, '_')}`,
    Array.isArray(value) ? value.join(', ') : String(value ?? '')
  ]));
}
const STAGE_NAMES = ['geo_block', 'ip_keyword_block', 'rate_limit', 'ai_anomaly', 'honeypot', 'uuid_tamper', 'header_validation', 'logging'];
// Recent true/false answers per key, for `seconds`, keeping at most `limit` keys. A failed
// read isn't kept.
function recentAnswers(seconds, limit = 10000) {
  const items = new Map();
  const set = (key, value) => {
    if (!(seconds > 0)) return;
    items.delete(key);
    items.set(key, { until: performance.now() + seconds * 1000, value: !!value });
    while (items.size > limit) items.delete(items.keys().next().value);
  };
  return {
    items,
    set,
    async get(key, load) {
      const hit = items.get(key);
      if (hit && hit.until > performance.now()) {
        items.delete(key); items.set(key, hit);
        return hit.value;
      }
      const value = !!(await load());
      set(key, value);
      return value;
    }
  };
}
// The store methods a stores option provides. Each may return a promise.
const STORE_METHODS = ['isBlocked', 'isExempted', 'topKeywords', 'blockedCountries', 'block', 'learn'];
// Node's own blocklist, exemption, keyword and geo stores: a database when one is configured,
// otherwise their CSV files, as the regular middleware uses them.
function regularStores({ dynamicTopN = 10, exemptionsDb = true, extendedInfo = null } = {}) {
  const blocklistManager = require('./blocklistManager');
  const exemptionStore = require('./exemptionStore');
  const dynamicKeywordStore = require('./dynamicKeywordStore');
  const geoStore = require('./geoStore');
  const stores = {
    isBlocked: ip => blocklistManager.isBlocked(ip),
    async isExempted(ip, requestPath) {
      if (!exemptionsDb) return false;
      // Exemption storage failures fail open, as in the regular middleware.
      try {
        return !!(await exemptionStore.isIpExempt(String(ip).toLowerCase())
          || await exemptionStore.isPathExempt(String(requestPath).toLowerCase()));
      } catch (_) { return false; }
    },
    // A learned keyword applies once its count passes dynamicTopN, as in the regular middleware.
    topKeywords: async limit => (await dynamicKeywordStore.list(limit))
      .filter(row => Number(row.count || 0) > dynamicTopN).map(row => String(row.keyword)),
    // The counts themselves, so learning not yet written can count at once, as the regular
    // middleware's in-memory counts do.
    keywordCounts: async limit => (await dynamicKeywordStore.list(limit))
      .map(row => [String(row.keyword), Number(row.count || 0)]),
    activeAbove: dynamicTopN,
    blockedCountries: async () => (await geoStore.listBlockedCountries()).map(row => String(row.country_code)),
    // As the regular middleware writes a block: with the request's extended info when the app
    // captures it (AIWAF_CAPTURE_EXTENDED_REQUEST_INFO), otherwise an empty object.
    block: (ip, reason, _expiresAt, req) => blocklistManager.block(ip, reason, req ? {
      extendedRequestInfo: (extendedInfo && require('./runtimeUtils').extractExtendedRequestInfo(req, extendedInfo)) || {}
    } : undefined),
    learn: keyword => dynamicKeywordStore.increment(keyword)
  };
  // The same answer as isExempted in two parts that cache better: per IP, and the whole list of
  // exempt prefixes, so a new path needs no read. Kept on isExempted itself, so stores that
  // replace isExempted don't have their own answer passed over.
  if (exemptionsDb) {
    stores.isExempted.parts = {
      isIpExempt: ip => exemptionStore.isIpExempt(String(ip).toLowerCase()),
      exemptPathPrefixes: async () => (await exemptionStore.listPaths())
        .map(row => String(row.path_prefix || '').toLowerCase())
    };
  }
  return stores;
}
function synchronous(callback, req, fallback) {
  const result = callback ? callback(req) : fallback;
  if (result && typeof result.then === 'function') throw new TypeError('Native fact callbacks must return synchronous values');
  return result;
}

module.exports = async function createNativeMiddleware(options = {}) {
  if (!options || typeof options !== 'object' || Array.isArray(options)) throw new TypeError('Native adapter options must be an object');
  if (options.profile !== undefined && (!options.profile || typeof options.profile !== 'object' || Array.isArray(options.profile))) throw new TypeError('Native profile must be an object');
  const allowed = new Set(['profile', 'dataDir', 'logPath', 'logFsync', 'persistBlocks', 'model', 'countryLookup', 'authenticated', 'routeExists', 'onError', 'pathRules', 'manifestPath', 'injectionRiskMode', 'routeSchemaMode', 'strictInputs', 'strictInputsAllow', 'strictInputsExempt', 'logger', 'uuidResolver', 'uuidRoutes', 'stores', 'storeCacheSeconds', 'storesFallback',
    'rateCounter', 'rateCounterFallback', 'rateFailureMode', 'trustedProxies', 'proxyHeader', 'modelFile', 'modelLoader', 'regularLog', 'modelGate', 'exact', 'regularAnomaly', 'userAgentVerdict', 'verifyCrawlers', 'allowedBots', 'userAgentBlocked', 'botListFile']);
  for (const key of Object.keys(options)) if (!allowed.has(key)) throw new Error(`Unknown native adapter option: ${key}`);
  if (options.uuidResolver != null && typeof options.uuidResolver !== 'function') throw new TypeError('uuidResolver must be a function');
  // countryLookup may return a promise; the request waits for it, as for uuidResolver.
  if (options.countryLookup != null && typeof options.countryLookup !== 'function') throw new TypeError('countryLookup must be a function');
  if (options.modelLoader != null && typeof options.modelLoader !== 'function') throw new TypeError('modelLoader must be a function');
  if (options.userAgentBlocked != null && typeof options.userAgentBlocked !== 'function') throw new TypeError('userAgentBlocked must be a function');
  if (options.userAgentVerdict != null && typeof options.userAgentVerdict !== 'function') throw new TypeError('userAgentVerdict must be a function');
  for (const key of ['authenticated','routeExists','onError']) {
    if (options[key] != null && (typeof options[key] !== 'function' || options[key].constructor.name === 'AsyncFunction')) throw new TypeError(`${key} must be synchronous`);
  }
  if (options.pathRules != null && !Array.isArray(options.pathRules)) throw new TypeError('pathRules must be an array of rules');
  let stores = null;
  if (options.stores === 'regular') stores = regularStores();
  else if (options.stores != null) {
    if (typeof options.stores !== 'object') throw new TypeError('stores must be "regular" or an object with the store methods');
    const missing = STORE_METHODS.filter(name => typeof options.stores[name] !== 'function');
    if (missing.length) throw new TypeError(`stores is missing ${missing.join(', ')}`);
    stores = options.stores;
  }
  if (options.storesFallback != null && options.storesFallback !== 'csv') throw new TypeError('storesFallback must be "csv"');
  let rateCounter = options.rateCounter ?? null;
  let verifyCrawlers = !!options.verifyCrawlers;
  const allowedBots = crawlerVerification.allowedBots(options.allowedBots);
  // Tells whether the app's own User-Agent lists refuse a bot; without it, the profile's words do.
  const userAgentBlocked = options.userAgentBlocked
    ?? crawlerVerification.ownUserAgentBlocks({ AIWAF_BLOCKED_USER_AGENTS: options.profile?.blocked_user_agents });
  if (rateCounter !== null && typeof rateCounter?.count !== 'function') throw new TypeError('rateCounter must have a count(key, now, windowSeconds) method');
  if (options.rateCounterFallback != null && options.rateCounterFallback !== 'memory') throw new TypeError('rateCounterFallback must be "memory"');
  const rateFailureMode = options.rateFailureMode ?? 'closed';
  if (!['closed', 'open'].includes(rateFailureMode)) throw new TypeError('rateFailureMode must be "closed" or "open"');
  // With trustedProxies, the client address is resolved as the regular middleware resolves
  // it (AIWAF_TRUSTED_PROXIES); without it, from req.ip, which Express trust proxy controls.
  // Asked several times per request (checks, crawler verification, logging): resolved once.
  const resolveClientIp = options.trustedProxies === undefined ? peerIp
    : req => getRequestIp(req, options.trustedProxies, options.proxyHeader).replace(/^::ffff:/, '');
  // Kept per middleware: another with other proxy settings may see the same request.
  const CLIENT_IP = Symbol('aiwaf.clientIp');
  const clientIp = req => (req[CLIENT_IP] ??= resolveClientIp(req));
  if (options.modelFile != null && (options.model != null || typeof options.modelFile !== 'string')) {
    throw new TypeError('modelFile must be a path, and can\'t be combined with model');
  }
  // The regular request logger, run beside the native pipeline with the regular options, when
  // the app logs requests its own way (a JSONL, CSV or database log).
  let regularLog = null;
  if (options.regularLog != null) {
    regularLog = require('./middlewareLogger');
    regularLog.init(options.regularLog);
  }
  // The regular anomaly check, run with the regular options after the engine's stages, as the
  // regular middleware runs it last: its features, model, log minimum and request-log history.
  let regularAnomaly = null;
  if (options.regularAnomaly != null) regularAnomaly = await createRegularAnomaly(options.regularAnomaly);
  const storeCacheSeconds = Number(options.storeCacheSeconds ?? 5);
  if (!(storeCacheSeconds >= 0)) throw new TypeError('storeCacheSeconds must be a non-negative number');
  const profile = JSON.parse(JSON.stringify(options.profile || {}));
  require('./telemetryHook').runtimeClient('express', profile.monitor ? 'monitor' : 'block',
    profile.rate_backend === 'redis' ? 'redis' : options.stores ? 'other' : 'file');
  const manifestPath = options.manifestPath ?? process.env.AIWAF_PATH_MANIFEST;
  const rules = getEffectivePathRules(options.pathRules || [], manifestPath ? { manifestPath } : undefined);
  // The regular rate limiter flood-blocks above the flood threshold before a higher limit is
  // reached, so a limit above it acts as the threshold: the engine is given that.
  if (profile.rate_max !== undefined && profile.rate_max > (profile.rate_flood ?? 40)) profile.rate_max = profile.rate_flood ?? 40;
  const profileRate = { window: profile.rate_window ?? 10, max: profile.rate_max ?? 20, flood: profile.rate_flood ?? 40 };
  const effectiveRate = overrides => {
    if (!Object.keys(overrides).length) return overrides;
    const limits = { ...profileRate, ...overrides };
    limits.flood = Math.min(limits.flood, 100000);
    limits.max = Math.min(limits.max, limits.flood);
    return limits;
  };
  // Checked once, so a bad rule fails at startup rather than on a request.
  for (const rule of rules) {
    const limits = effectiveRate(rateOverrides(rule.RATE_LIMIT || rule.rate_limit || {}));
    if (Object.keys(limits).length && (!(limits.window > 0) || !(limits.max > 0))) {
      throw new Error(`Invalid RATE_LIMIT for path rule ${JSON.stringify(rule.PREFIX ?? rule.prefix)}`);
    }
  }
  const routePlan = req => {
    const meta = req.aiwafRoute || {};
    const plan = createRoutePlan(String(req.path || req.url || '/').split('?')[0], rules, meta);
    return { plan, disabled: ALL_MIDDLEWARES.filter(name => !plan.shouldApply(name)), rate: effectiveRate(rateOverrides(plan.getOverrides('RATE_LIMIT'))) };
  };
  if (!Object.hasOwn(profile, 'blocklist') && Object.hasOwn(profile, 'blacklist')) profile.blocklist = profile.blacklist;
  delete profile.blacklist;
  const dataDir = path.resolve(options.dataDir || 'aiwaf_native_data');
  // State files are dedicated to this adapter. Legacy ORM/CSV schemas are not mixed.
  const blockPath = path.join(dataDir, 'native_blocks.csv');
  const keywordPath = path.join(dataDir, 'native_keywords.csv');
  if (rateCounter) {
    const probe = await createRequestPipeline({});
    const supported = typeof probe.native.supports === 'function' && probe.native.supports('rate_count');
    probe.native.free();
    if (!supported && options.rateCounterFallback === 'memory') {
      (options.logger || console).warn?.('AIWAF native: this aiwaf-wasm can\'t use a shared rate counter, so rate limits are counted in each worker. Run: npm install aiwaf-wasm@latest');
      rateCounter = null;
    } else if (!supported) throw new Error('rateCounter needs a newer aiwaf-wasm. Run: npm install aiwaf-wasm@latest');
  }
  {
    // Header caps, blocked user agents and login forms need a newer aiwaf-wasm. An older one
    // runs without them only when they're the regular defaults, which it handled as before.
    const { LEGACY_DEFAULTS } = require('./nativeSettings');
    const given = Object.keys(LEGACY_DEFAULTS).filter(key => profile[key] !== undefined);
    if (options.verifyCrawlers) {
      // Known bots are confirmed here and the verdict passed per request.
      const probe = await createRequestPipeline({});
      const supported = typeof probe.native.supports === 'function' && probe.native.supports('crawler_fact');
      probe.native.free();
      if (!supported) {
        verifyCrawlers = false;
        console.warn('AIWAF: search crawlers need a newer aiwaf-wasm to be confirmed by DNS; their User-Agent is '
          + 'trusted. Run: npm install aiwaf-wasm@latest');
      }
    }
    if (options.userAgentVerdict) {
      // The app's User-Agent lists are matched here and passed per request.
      const probe = await createRequestPipeline({});
      const supported = typeof probe.native.supports === 'function' && probe.native.supports('user_agent_verdict');
      probe.native.free();
      if (!supported) throw new Error('userAgentVerdict needs a newer aiwaf-wasm. Run: npm install aiwaf-wasm@latest');
    }
    if (given.length) {
      const probe = await createRequestPipeline({});
      const supports = feature => typeof probe.native.supports === 'function' && probe.native.supports(feature);
      const missing = given.filter(key => !supports(LEGACY_DEFAULTS[key][0]));
      probe.native.free();
      // An entry's third item adapts the profile for an older engine itself, saying whether it could.
      const usable = key => (typeof LEGACY_DEFAULTS[key][2] === 'function' ? LEGACY_DEFAULTS[key][2](profile)
        : LEGACY_DEFAULTS[key].length >= 2 && JSON.stringify(profile[key]) === JSON.stringify(LEGACY_DEFAULTS[key][1]));
      // Chosen automatically, the native pipeline must answer exactly as the regular middleware
      // would, so an engine missing any of these leaves the app on the regular middleware.
      const unusable = options.exact ? missing : missing.filter(key => !usable(key));
      if (unusable.length) {
        throw new Error(`${unusable.join(', ')} need a newer aiwaf-wasm. Run: npm install aiwaf-wasm@latest`);
      }
      for (const key of missing) delete profile[key];
    }
  }
  if (stores) {
    // Checked before the profile is built, since older engines reject policy_store.
    const probe = await createRequestPipeline({});
    const supported = typeof probe.native.supports === 'function' && probe.native.supports('host_store');
    probe.native.free();
    if (!supported && options.storesFallback === 'csv') {
      (options.logger || console).warn?.('AIWAF native: this aiwaf-wasm can\'t use stores, so blocks and learned keywords are kept in dataDir. Run: npm install aiwaf-wasm@latest');
      stores = null;
    } else if (!supported) throw new Error('stores needs a newer aiwaf-wasm. Run: npm install aiwaf-wasm@latest');
  }
  // The manifest's saved inputs, which the engine reviews payload findings against, as the
  // regular middleware does: see AIWAF_ROUTE_SCHEMA_MODE.
  const schemaMode = String(options.routeSchemaMode ?? process.env.AIWAF_ROUTE_SCHEMA_MODE ?? 'monitor').trim().toLowerCase();
  if (!['enforce', 'monitor', 'off'].includes(schemaMode)) throw new Error('AIWAF_ROUTE_SCHEMA_MODE must be enforce, monitor, or off');
  const manifest = schemaMode === 'off' ? null : loadManifest(manifestPath || undefined);
  if (Object.values((manifest && manifest.routes) || {}).some(entry => entry && entry.inputs && typeof entry.inputs === 'object')) {
    const probe = await createRequestPipeline({});
    const supported = typeof probe.native.supports === 'function' && probe.native.supports('route_schema');
    probe.native.free();
    if (supported) {
      profile.route_schema_mode = schemaMode;
      profile.route_manifest = routeRisks.ignoreCase(manifest);
      // Strict inputs ride in the manifest the engine gets: see AIWAF_STRICT_INPUTS.
      const strict = routeRisks.strictInputs({ AIWAF_STRICT_INPUTS: options.strictInputs, AIWAF_STRICT_INPUTS_ALLOW: options.strictInputsAllow,
        AIWAF_STRICT_INPUTS_EXEMPT: options.strictInputsExempt });
      if (strict) {
        const probe = await createRequestPipeline({});
        const strictSupported = typeof probe.native.supports === 'function' && probe.native.supports('strict_inputs');
        const exemptSupported = typeof probe.native.supports === 'function' && probe.native.supports('strict_exempt');
        probe.native.free();
        if (strict.exempt.length && !exemptSupported) {
          (options.logger || console).warn?.('AIWAF native: AIWAF_STRICT_INPUTS_EXEMPT needs aiwaf-wasm 0.2.13 or newer, so strict inputs aren\'t checked rather than checked on exempt paths. Run: npm install aiwaf-wasm@latest');
        } else if (strictSupported) profile.route_manifest = routeRisks.withStrict(profile.route_manifest, strict);
        else (options.logger || console).warn?.('AIWAF native: strict inputs need aiwaf-wasm 0.2.12 or newer, so they aren\'t checked. Run: npm install aiwaf-wasm@latest');
      }
    } else {
      (options.logger || console).warn?.('AIWAF native: route schemas need a newer aiwaf-wasm, so they aren\'t reviewed. Run: npm install aiwaf-wasm@latest');
    }
  }
  // With stores, blocks and learned keywords live in the stores instead of dataDir.
  if (profile.monitor) {
    const probe = await createRequestPipeline({});
    const supported = typeof probe.native.supports === 'function' && probe.native.supports('monitor');
    probe.native.free();
    if (!supported) throw new Error('monitor needs a newer aiwaf-wasm. Run: npm install aiwaf-wasm@latest');
    if (rateCounter && !rateCounter._aiwafShadowReady) {
      const innerCounter = rateCounter;
      rateCounter = { count: (key, now, window) => innerCounter.count(`monitor:${key}`, now, window) };
    }
  }
  const persist = !stores && options.persistBlocks !== false;
  if (stores) profile.policy_store = 'host';
  const opened = [];
  let log, blocks, keywords, engine;
  try {
    if (persist) {
      if (!profile.monitor) {
        blocks = writer(blockPath, BLOCK_HEADER, true); opened.push(blocks);
        keywords = writer(keywordPath, KEYWORD_HEADER, true); opened.push(keywords);
      }
      if (!profile.monitor || fs.existsSync(blockPath)) {
        const blocklist = { ...(profile.blocklist || {}) };
        for (const row of readRows(blockPath, ['ip','expires_at','reason'])) {
          if (!row.ip || !row.expires_at || !Number.isFinite(Number(row.expires_at))) throw new Error('Invalid persisted block row');
          blocklist[row.ip] = Number(row.expires_at);
        }
        profile.blocklist = blocklist;
      }
      if (!profile.monitor || fs.existsSync(keywordPath)) {
        profile.dynamic_keywords = [...new Set([...(profile.dynamic_keywords || []), ...readRows(keywordPath, ['keyword']).map(r => r.keyword)])];
      }
    }
    let model = options.model;
    if (options.modelFile != null) model = await readModelFile(options.modelFile);
    if (options.modelLoader != null) model = await loadedModel(options.modelLoader);
    // The regular anomaly check uses its model only once there are AIWAF_MIN_AI_LOGS recent
    // logs, counted when it starts.
    if (model != null && typeof options.modelGate === 'function' && !(await options.modelGate())) model = null;
    try {
      engine = await createRequestPipeline(profile, model);
    } catch (error) {
      // Older aiwaf-wasm builds reject monitor mode as an unsupported policy.
      if (profile.sql_mode === 'monitor' && /Unsupported native policy/.test(String(error?.message ?? error))) {
        throw new Error('sql_mode "monitor" needs a newer aiwaf-wasm. Run: npm install aiwaf-wasm@latest');
      }
      throw error;
    }
    // Uploads are read with the rest of the engine's checks, so an engine without them can't be used.
    await wasmChecks.load();
    if (!profile.enabled || profile.enabled.includes('logging')) {
      log = writer(path.resolve(options.logPath || path.join(dataDir, 'native_requests.csv')), LOG_HEADER, !!options.logFsync); opened.push(log);
    }
  } catch (error) { if (engine) engine.native.free(); for (const entry of opened) entry.close(); throw error; }
  const { native, setModel } = engine;
  const logger = options.logger || console;
  // Monitored SQL findings are logged as the regular middleware logs them, and never block.
  // The engine's route schema review returns its log line with the result.
  const reviewed = result => {
    if (!result || !result.schema) return result;
    try { logger.warn?.(result.schema); } catch (_) { /* Logging must not decide the outcome. */ }
    const { schema, ...rest } = result;
    return (rest.rule || rest.would_block) ? rest : null;
  };
  const monitored = finding => {
    if (finding?.mode !== 'monitor') return finding;
    require('./telemetryHook').countRuntimeRule('sql_injection', 'monitor');
    logger.warn?.({ event: 'aiwaf.payload', rule: finding.rule, mode: 'monitor' });
    return null;
  };
  if (options.uuidResolver && !(typeof native.supports === 'function' && native.supports('uuid_resolver'))) {
    native.free(); for (const entry of opened) entry.close();
    throw new Error('uuidResolver needs a newer aiwaf-wasm. Run: npm install aiwaf-wasm@latest');
  }
  const uuidPrefix = String(profile.uuid_prefix ?? '/user/').toLowerCase();
  // Without listable routes, the UUID check runs only when the app chose its prefix or resolver.
  const uuidExplicit = options.uuidRoutes ?? (!!options.uuidResolver || profile.uuid_prefix !== undefined);
  const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
  // The UUID the engine checks, as it finds it: one path segment under uuid_prefix.
  const pathUuid = rawPath => {
    if (!rawPath.toLowerCase().startsWith(uuidPrefix)) return null;
    const uid = rawPath.slice(uuidPrefix.length).replace(/\/+$/, '');
    return !uid.includes('/') && UUID.test(uid) ? uid : null;
  };
  const needsRateOverrides = rules.some(rule => Object.keys(rateOverrides(rule.RATE_LIMIT || rule.rate_limit || {})).length);
  if (needsRateOverrides && !(typeof native.supports === 'function' && native.supports('rate_overrides'))) {
    native.free(); for (const entry of opened) entry.close();
    throw new Error('Path-rule RATE_LIMIT needs a newer aiwaf-wasm. Run: npm install aiwaf-wasm@latest');
  }
  const maxBytes = profile.max_bytes ?? 65536;
  let closed = false;
  const contextKey = Symbol('aiwaf.native.context');
  const pending = new Set();
  // Keywords and countries change rarely, so they're read at most every storeCacheSeconds.
  const cache = new Map();
  const cached = (name, load, item = String) => {
    const now = performance.now();
    const entry = cache.get(name);
    if (entry && now < entry.until) return entry.value;
    const value = Promise.resolve().then(load).then(items => [...(items || [])].map(item));
    cache.set(name, { until: now + storeCacheSeconds * 1000, value });
    // A failed read isn't kept, so the next request tries again.
    value.catch(() => { if (cache.get(name)?.value === value) cache.delete(name); });
    return value;
  };
  // Blocklist and exemption answers, per IP and per IP and path, for storeCacheSeconds. A block
  // or exemption made elsewhere can take that long to apply; this worker's own blocks apply at once.
  const blockedIps = recentAnswers(storeCacheSeconds);
  // Monitor mode's would-be blocks, by IP to expiry (0 for none), at most MAX_MONITOR_BLOCKS.
  const monitorBlockedIps = profile.monitor ? new Map() : null;
  const exempted = recentAnswers(storeCacheSeconds);
  // Node's own stores answer the address and path parts separately (see regularStores).
  const exemptionParts = stores?.isExempted?.parts;
  const storedExemptIps = recentAnswers(storeCacheSeconds);
  const recordMonitor = (wb, req) => {
    if (!wb) return;
    require('./telemetryHook').countRuntimeRule(wb.stage || 'native_pipeline', 'monitor');
    require('./profiles').wouldBlock(String(req?.method || '-'), String(req?.path || req?.url || '-').split('?')[0],
      clientIp(req), wb.status, wb.reason);
    if (wb.blocklist) {
      const expiresAt = Number.isFinite(Number(wb.expires_at))
        ? Number(wb.expires_at)
        : (Date.now() / 1000) + Number(profile.block_duration ?? 86400);
      if (monitorBlockedIps && !monitorBlockedIps.has(wb.blocklist) && monitorBlockedIps.size >= MAX_MONITOR_BLOCKS) {
        // Bounded, as the engines bound theirs: drop expired entries first, then stop adding.
        const now = Date.now() / 1000;
        for (const [ip, until] of monitorBlockedIps) if (until !== 0 && until <= now) monitorBlockedIps.delete(ip);
      }
      if (monitorBlockedIps && (monitorBlockedIps.has(wb.blocklist) || monitorBlockedIps.size < MAX_MONITOR_BLOCKS)) {
        monitorBlockedIps.set(wb.blocklist, expiresAt);
      }
      console.warn(`AIWAF monitor: would add ${wb.blocklist} to the blocklist (${wb.reason})`);
    }
  };
  const stageOn = (route, name) => route.plan.shouldApply(name) && (!profile.enabled || profile.enabled.includes(name));
  // The host stores' facts for one request. A store read that fails is reported and treated
  // as not blocked, not exempt and nothing learned, so storage outages don't block traffic.
  // Learned keywords not yet in the store, counted at once: the store write runs after the
  // response, and the next request shouldn't wait for it or miss it.
  const pendingLearned = new Map();
  const activeKeywords = async () => {
    if (typeof stores.keywordCounts !== 'function') return cached('keywords', () => stores.topKeywords(2000));
    const counts = new Map(await cached('keywordCounts', () => stores.keywordCounts(2000),
      ([keyword, count]) => [String(keyword), Number(count) || 0]));
    for (const [keyword, pending] of pendingLearned) counts.set(keyword, (counts.get(keyword) || 0) + pending);
    return [...counts].filter(([, count]) => count > Number(stores.activeAbove ?? 0)).map(([keyword]) => keyword);
  };
  const storeFacts = async (req, route) => {
    const ip = clientIp(req);
    const rawPath = String(req.path || req.url || '/').split('?')[0];
    const read = async (load, fallback) => { try { return await load(); } catch (error) { report(error); return fallback; } };
    // Only what this request's stages use: an exempt request runs logging alone.
    const active = STAGE_NAMES.filter(name => stageOn(route, name));
    if (!active.some(name => name !== 'logging')) return {};
    const exempt = exemptionParts
      // Storage failures fail open, as isExempted does; a failed read isn't cached.
      ? await (async () => {
        try {
          if (await storedExemptIps.get(ip, () => exemptionParts.isIpExempt(ip))) return true;
          const pathLower = rawPath.toLowerCase();
          return (await cached('exemptPathPrefixes', () => exemptionParts.exemptPathPrefixes()))
            .some(prefix => underPrefix(pathLower, prefix));
        } catch (_) { return false; }
      })()
      : await read(() => exempted.get(`${ip}\u0000${rawPath}`, () => stores.isExempted(ip, rawPath)), false);
    if (exempt) return { exempt: true };
    const shadowUntil = monitorBlockedIps?.get(ip);
    const shadowBlocked = shadowUntil !== undefined && (shadowUntil === 0 || shadowUntil > Date.now() / 1000);
    if (shadowUntil !== undefined && !shadowBlocked) monitorBlockedIps.delete(ip);
    const [blocked, keywords, countries] = await Promise.all([
      active.includes('ip_keyword_block') || active.includes('ai_anomaly')
        ? (shadowBlocked || read(() => blockedIps.get(ip, () => stores.isBlocked(ip)), false))
        : false,
      active.includes('ip_keyword_block') ? read(activeKeywords, []) : [],
      active.includes('geo_block') ? read(() => cached('countries', () => stores.blockedCountries()), []) : []
    ]);
    return { blocked: !!blocked, exempt: false, dynamic_keywords: keywords, geo_countries: countries };
  };
  // The engine's literal, case-insensitive exemptions: exempt requests aren't rate limited,
  // so they aren't counted either.
  const exemptIps = new Set(profile.exempt_ips || []);
  const exemptPaths = (profile.exempt_paths ?? ['/health', '/robots.txt', '/sitemap.xml']).map(p => String(p).toLowerCase());
  // A path counts in the form path rules match it: Express routes `/LOGIN` and `/login/` to the
  // `/login` handler, so they must not each get their own count.
  const ratePath = rawPath => rawPath.toLowerCase().replace(/\/{2,}/g, '/').replace(/(.)\/+$/, '$1');
  const exemptHere = req => exemptIps.has(clientIp(req))
    || exemptPaths.some(p => underPrefix(String(req.path || req.url || '/').split('?')[0].toLowerCase(), p));
  // The shared count for this request's rate window, counted before the engine decides.
  const rateCount = async (req, route, exempt) => {
    const ip = clientIp(req);
    const rawPath = String(req.path || req.url || '/').split('?')[0];
    if (exempt || exemptHere(req)) return undefined;
    const address = rateLimitAddress(ip);
    const window = Math.max(route.rate.window ?? profile.rate_window ?? 10, 1);
    // Per address, a route with its own window keeps its own count (as the engine keys it).
    const ownWindow = route.rate.window != null && route.rate.window !== (profile.rate_window ?? 10);
    const key = profile.rate_key_mode !== 'ip' ? `ratelimit:${address}:${ratePath(rawPath)}`
      : ownWindow ? `ratelimit:${address}:w${window}` : `ratelimit:${address}`;
    return rateCounter.count(key, Date.now() / 1000, window);
  };
  let logFailed = false;
  const report = error => {
    require('./telemetryHook').reportRuntimeException(error);
    if (options.onError) options.onError(error); else console.error('AIWAF native finalization failed:', error.message);
  };
  // This pipeline takes no general settings, so these two come from the environment. Route
  // checks run in aiwaf-wasm, loaded here so requests can use them straight away.
  const observeRisks = routeRisks.createObserver({ AIWAF_PATH_MANIFEST: manifestPath, AIWAF_INJECTION_RISK_MODE: options.injectionRiskMode,
    AIWAF_ROUTE_SCHEMA_MODE: 'off' });
  // inspect_payload takes no path, so its findings are reviewed here against the route's saved
  // inputs, as the engine reviews its own.
  const schemaObserver = profile.route_schema_mode
    ? routeRisks.createObserver({ AIWAF_PATH_MANIFEST: manifestPath, AIWAF_INJECTION_RISK_MODE: 'off',
      AIWAF_ROUTE_SCHEMA_MODE: profile.route_schema_mode, logger,
      AIWAF_STRICT_INPUTS: options.strictInputs, AIWAF_STRICT_INPUTS_ALLOW: options.strictInputsAllow,
      AIWAF_STRICT_INPUTS_EXEMPT: options.strictInputsExempt })
    : null;
  // Both have settings of their own, so they read JSON and form bodies with sql_mode off too.
  const readsRoutes = !!(observeRisks || schemaObserver);
  const routePath = schemaObserver && native.supports?.('route_path');
  const formText = native.supports?.('form_bytes') ? 'latin1' : 'utf8';
  const inspectText = text => JSON.parse(native.inspect_payload(JSON.stringify(['', text, null])));
  const inspectPart = part => inspectText(part.toString(formText));
  // What the route checks read of a body that no parser has read yet. They skip multipart forms.
  const unparsed = (req, read) => (req.body === undefined && !isMultipart(req) ? read.raw ?? read.body ?? undefined : undefined);
  // A body too large to check is refused without the route checks, which would copy it to the
  // engine, whose memory never shrinks.
  const refusesLarge = !profile.monitor && !['off', 'monitor'].includes(profile.sql_mode);
  const routeRisk = (req, read) => (!observeRisks || (read.exhausted && refusesLarge) ? null : observeRisks(req, unparsed(req, read)));
  function payload(req, b = safeBody(req, maxBytes, inspectPart, formText, inspectText)) {
    const query = String(req.originalUrl || req.url || '').split('?').slice(1).join('?');
    if (b.exhausted && profile.sql_mode !== 'off') {
      return monitored({ status: 413, rule: 'payload_inspection_limit', mode: profile.sql_mode });
    }
    let finding = JSON.parse(native.inspect_payload(JSON.stringify([query, b.body, req.query ?? null])));
    if (schemaObserver?.review) finding = schemaObserver.review(req, finding, maxBytes,
      isMultipart(req) && typeof b.body === 'string' ? Buffer.from(b.body, formText) : b.body);
    return monitored(finding);
  }
  // Reads the start of a request's body, or of the stream the app gets it as, and puts it back. With
  // whole, for a stream nothing else reads, a large form is read to its end here.
  const readStart = async (req, res, stream = req, whole = false, encoding = encodingOf(req)) => {
    const prefix = await peekBody(stream, maxBytes);
    req[PEEKED] = sniffed(req) && encoding !== 'identity' ? await inflateStart(req, prefix, maxBytes, encoding) : prefix;
    if (inspectable(req) && !isMultipart(req) && encoding !== 'identity') req[PEEKED] = decompressed(prefix, encoding, maxBytes) || OVER_BUDGET;
    // A large upload's later text fields are checked as the app reads them.
    if (isMultipart(req) && prefix.length <= formBudget(req, maxBytes)) {
      if (prefix.length) req[PEEKED] = checkedForm(req, prefix, maxBytes, inspectPart);
    } else if (isMultipart(req)) {
      let checked = null;
      const check = part => { checked = part; return inspectPart(part); };
      let early = watchFields(stream, prefix, maxBytes, check, late => {
        // Not cut short, which would keep a file opened here from closing.
        if (whole) { early = late; return false; }
        if (profile.monitor || profile.sql_mode === 'monitor') {
          recordMonitor({ status: late.status, reason: late.rule, stage: 'ip_keyword_block' }, req);
          return false;
        }
        markBlocked(res, late.rule);
        refuseLate(res, late);
        return true;
      }, req);
      if (whole && !early) {
        try { await require('stream/promises').finished(stream.resume()); } catch (error) { if (!early) throw error; }
      }
      // Found in the peeked bytes past the checked start: that part is the body the engine
      // checks, or one too large to check is refused as a body over the budget.
      if (early) req[PEEKED] = early.status === 413 ? OVER_BUDGET : checked;
    }
  };
  // A uuidResolver may be async, so only requests it applies to wait for it.
  const middleware = (req, res, next) => {
    if (closed) return next(new Error('Native pipeline is closed'));
    const start = performance.now();
    let route;
    try { route = routePlan(req); } catch (error) { return next(error); }
    // The UUID check runs only where it applies, as in the regular middleware.
    if (!route.disabled.includes('uuid_tamper') && !require('./uuidDetector').applies(req,
      require('./wafMiddleware').uuidRouteState(req.app, String(req.path || req.url || '/').split('?')[0]), uuidExplicit)) {
      route = { ...route, disabled: [...route.disabled, 'uuid_tamper'] };
    }
    const uid = options.uuidResolver && !route.disabled.includes('uuid_tamper')
      && (!profile.enabled || profile.enabled.includes('uuid_tamper'))
      ? pathUuid(String(req.path || req.url || '/').split('?')[0]) : null;
    let found = null;
    if (uid) {
      // A failing resolver doesn't block, as in the regular middleware.
      try { found = options.uuidResolver(uid, req); } catch (_) { found = null; }
      if (found && typeof found.then === 'function') found = found.then(exists => !!exists, () => null);
      else if (found !== null) found = !!found;
    }
    if (regularLog && route.plan.shouldApply('logging')) regularLog.attach(req, res, { ip: clientIp(req) });
    if (regularAnomaly) regularAnomaly.start(req);
    let country = null;
    if (options.countryLookup) {
      try { country = options.countryLookup(req); } catch (error) { return next(error); }
      if (country && typeof country.then === 'function') {
        // A lookup that fails finds no country, as the regular geo check does.
        country = country.then(value => { req[COUNTRY] = String(value || ''); }, () => { req[COUNTRY] = ''; });
      } else {
        req[COUNTRY] = String(country || '');
        country = null;
      }
    }
    const counted = rateCounter && stageOn(route, 'rate_limit');
    // A User-Agent claiming a known bot is confirmed before the engine sees it.
    const userAgent = req.headers?.['user-agent'];
    const crawler = verifyCrawlers && stageOn(route, 'header_validation') && crawlerVerification.claimedBot(userAgent, allowedBots)
      ? crawlerVerification.botVerdict(userAgent, clientIp(req), allowedBots, userAgentBlocked, options.botListFile).catch(() => 'unverified')
      : null;
    const facts = stores ? storeFacts(req, route) : null;
    if (exemptHere(req)) req[EXEMPT] = true;
    // An exempt request's body isn't checked. A blocked address is refused without waiting for its
    // body, which it could send slowly. Monitor mode lets it through, so its body is still checked.
    const unread = facts ? facts.then(found => {
      if (found.exempt === true) req[EXEMPT] = true;
      return found.exempt === true || (!profile.monitor && found.blocked === true);
    }, () => false) : !profile.monitor && !!native.is_blocked?.(clientIp(req), Date.now() / 1000);
    const peek = !req[EXEMPT] && !req[DEFER_BODY] && !req[PEEKED] && (profile.sql_mode !== 'off' || (readsRoutes && !isMultipart(req))) && stageOn(route, 'ip_keyword_block') && readable(req, profile.sql_mode === 'off')
      ? Promise.resolve(unread).then(skip => (skip ? null : readStart(req, res))) : null;
    if (!stores && !counted && !peek && !country && !crawler && !(found && typeof found.then === 'function')) return handle(req, res, next, route, start, found, null);
    return Promise.all([found, facts, peek, country, crawler])
      .then(async ([exists, known, , , crawlerVerdict]) => {
        let facts = known;
        if (crawlerVerdict) facts = { ...(facts || {}), crawler: crawlerVerdict };
        if (counted) {
          let count;
          try { count = await rateCount(req, route, facts?.exempt); } catch (error) {
            report(error);
            // As the regular rate limiter does: closed answers 503, open lets the request through.
            if (rateFailureMode === 'closed') {
              if (profile.monitor) {
                recordMonitor({ status: 503, reason: 'temporarily_unavailable', stage: 'rate_limit' }, req);
                return next();
              }
              markBlocked(res, 'rate_cache_unavailable');
              return res.status(503).json({ error: 'temporarily_unavailable' });
            }
          }
          if (count !== undefined) facts = { ...(facts || {}), rate_count: count };
        }
        return handle(req, res, next, route, start, exists, facts);
      }, next);
  };
  // Node.js's header check reads the protocol, which isn't a header, as server-protocol.
  const requestHeaders = profile.header_policy === 'node'
    ? req => (req.httpVersion ? { ...headers(req.headers), SERVER_PROTOCOL: `HTTP/${req.httpVersion}` } : headers(req.headers))
    : req => headers(req.headers);
  // Learned keywords never block, and Node.js learning never takes, the app's route words; the
  // engine gets them per request.
  const routeWords = profile.learn_context === 'node' && profile.learn_legitimate_keywords !== undefined;
  const handle = (req, res, next, route, start, uuidExists, facts) => {
    if (closed) return next(new Error('Native pipeline is closed'));
    let decision;
    try {
      const { plan, disabled, rate } = route;
      const body = req[DEFER_BODY] ? {body:null,exhausted:false} : safeBody(req, maxBytes, inspectPart, formText, inspectText);
      if (observeRisks && plan.shouldApply('ip_keyword_block')
          && (!profile.enabled || profile.enabled.includes('ip_keyword_block'))) {
        const riskFinding = routeRisk(req, body);
        if (riskFinding) {
          if (profile.monitor) {
            recordMonitor({ status: riskFinding.status, reason: riskFinding.rule, stage: 'ip_keyword_block' }, req);
          } else {
            markBlocked(res, riskFinding.rule);
            return res.status(riskFinding.status).json({ error: riskFinding.rule });
          }
        }
      }
      const rawPath = String(req.path || req.url || '/').split('?')[0];
      decision = JSON.parse(native.begin(JSON.stringify({
        ip: clientIp(req),
        path: rawPath, method: String(req.method || 'GET'), headers: requestHeaders(req),
        query: String(req.originalUrl || req.url || '').split('?').slice(1).join('?'),
        body: body.body, parsed_query: req.query ?? null,
        now: Date.now() / 1000, country: req[COUNTRY] ?? '',
        authenticated: req[DEFER_BODY] ? false : !!synchronous(options.authenticated, req, false),
        exists: !!synchronous(options.routeExists, req, !!req.route), disabled,
        ...(routePath ? { route_path: routeRisks.routePaths(req)[1] } : {}),
        payload_exhausted: body.exhausted, defer_body: !!req[DEFER_BODY],
        ...(options.userAgentVerdict ? { user_agent_verdict: options.userAgentVerdict(req.headers?.['user-agent']) } : {}),
        ...(Object.keys(rate).length ? { rate } : {}),
        ...(uuidExists === null ? {} : { uuid_exists: uuidExists }),
        ...(routeWords ? { route_words: [...require('./wafMiddleware').appRouteWords(req.app, req)] } : {}),
        ...(facts || {})
      })));
    } catch (error) { report(error); return next(error); }
    if (decision.monitor) monitored({ rule: decision.monitor, mode: 'monitor' });
    if (decision.would_block) recordMonitor(decision.would_block, req);
    if (decision.schema) reviewed(decision);
    pending.add(decision.context);
    req[contextKey] = decision.context;
    let done = false;
    const finalize = aborted => {
      if (done || closed) return;
      done = true; pending.delete(decision.context);
      try {
        const effects = JSON.parse(native.finish(decision.context, aborted ? 499 : res.statusCode || 200, performance.now() - start, Date.now() / 1000));
        if (effects.would_block) recordMonitor(effects.would_block, req);
        if (!profile.monitor && effects.stage) require('./telemetryHook').countRuntimeRule(effects.stage);
        if (blocks && effects.block_csv) blocks.append(effects.block_csv);
        if (keywords && effects.keyword_csv) keywords.append(effects.keyword_csv);
        if (log && effects.log_csv) {
          // A request log that can't be written (a full disk, say) is reported once, not per request.
          try { log.append(effects.log_csv); } catch (error) { if (!logFailed) { logFailed = true; report(error); } }
        }
        if (stores && !profile.monitor) writeEffects(effects, req);
      } catch (error) { report(error); }
    };
    res.on('finish', () => finalize(false));
    res.on('close', () => finalize(true));
    if (decision.status) {
      const stage = String(decision.reason || '').startsWith('IP blocklisted')
        ? 'blocklist'
        : (decision.stage || 'native_pipeline');
      require('./telemetryHook').countRuntimeRule(stage);
      markBlocked(res, decision.reason, decision.reason === 'geo_block' ? req[COUNTRY] ?? '' : '');
      return res.status(decision.status).json({ error: decision.reason });
    }
    if (regularAnomaly && route.plan.shouldApply('ai_anomaly')) {
      const ip = clientIp(req);
      return regularAnomaly.check(req, ip).then(reason => {
        if (!reason) return next();
        if (profile.monitor) {
          recordMonitor({
            status: 403,
            reason: 'blocked',
            stage: 'ai_anomaly',
            blocklist: profile.ip_blocking !== false ? ip : undefined,
            expires_at: (Date.now() / 1000) + Number(profile.block_duration ?? 86400)
          }, req);
          return next();
        }
        if (stores) {
          blockedIps.set(ip, true);
          Promise.resolve().then(() => stores.block(ip, reason, undefined, req)).catch(report);
        }
        markBlocked(res, 'anomaly');
        require('./telemetryHook').countRuntimeRule('ai_anomaly');
        return res.status(403).json({ error: 'blocked' });
      }, next);
    }
    return next();
  };
  // Store writes run after the response, so a slow or failing store never delays it.
  const writeEffects = (effects, req) => {
    if (effects.block) {
      blockedIps.set(effects.block.ip, true);
      Promise.resolve().then(() => stores.block(effects.block.ip, effects.block.reason, effects.block.expires_at, req)).catch(report);
    }
    // Node.js's learning rule reports every learned segment; the native rule, one keyword.
    const learned = effects.keywords && effects.keywords.length ? effects.keywords : (effects.keyword ? [effects.keyword] : []);
    for (const keyword of learned) pendingLearned.set(keyword, (pendingLearned.get(keyword) || 0) + 1);
    if (learned.length) {
      Promise.resolve().then(async () => { for (const keyword of learned) await stores.learn(keyword); })
        .finally(() => {
          // Written (or failed): the store's own count takes over.
          for (const keyword of learned) {
            const left = (pendingLearned.get(keyword) || 0) - 1;
            if (left > 0) pendingLearned.set(keyword, left); else pendingLearned.delete(keyword);
          }
          cache.delete('keywords');
          cache.delete('keywordCounts');
        }).catch(report);
    }
  };
  middleware.inspectPayload = req => {
    if (profile.enabled && !profile.enabled.includes('ip_keyword_block')) return null;
    if (!routePlan(req).plan.shouldApply('ip_keyword_block')) return null;
    const body = safeBody(req, maxBytes, inspectPart, formText, inspectText);
    const finding = routeRisk(req, body) || payload(req, body);
    if (finding && profile.monitor) {
      recordMonitor({ status: finding.status, reason: finding.rule, stage: 'ip_keyword_block' }, req);
      return null;
    }
    return finding;
  };
  middleware.diagnostics = () => JSON.parse(native.diagnostics());
  /**
   * Checks the payload hapi has read: a finding or null, or a promise of one for a stream. inflated
   * says hapi decompressed it, and response answers a finding made as the app reads a stream. file is
   * the path of a payload hapi saved instead.
   */
  middleware.inspectBody = (req, body, { inflated = false, response, file, whole = false } = {}) => {
    const encoding = inflated ? 'identity' : encodingOf(req);
    const { 'content-encoding': _encoding, ...plain } = req.headers || {};
    const finish = (value, headers = plain, exhausted = false) => checkBody(req, exhausted ? { body: null, exhausted }
      : safeBody({ method: req.method, headers, ...value }, maxBytes, inspectPart, formText, inspectText));
    if (file !== undefined || typeof body?.pipe === 'function') {
      const wanted = !req[EXEMPT] && (profile.sql_mode !== 'off' || (readsRoutes && !isMultipart(req))) && stageOn(routePlan(req), 'ip_keyword_block') && declaredBody(req)
        && (inspectable(req) || sniffed(req));
      if (wanted && file !== undefined) {
        const saved = fs.createReadStream(file);
        return middleware.inspectBody(req, saved, { inflated, whole: true }).finally(() => saved.destroy());
      }
      if (!wanted || typeof body.read !== 'function' || typeof body.unshift !== 'function' || body.readableEnded) return finish({ body: null }, {});
      if (encoding === 'identity' || sniffed(req)) return readStart(req, response, body, whole, encoding).then(() => finish({ [PEEKED]: req[PEEKED] }));
      // Compressed JSON, a form or XML is checked whole.
      return peekBody(body, maxBytes).then(prefix => {
        const bytes = prefix.length > maxBytes ? null : prefix.length ? decompressed(prefix, encoding, maxBytes) : prefix;
        return bytes ? finish({ body: bytes }) : finish({ body: null }, {}, true);
      });
    }
    // Bytes or text the app decodes itself are read as their headers say. A payload hapi parsed isn't.
    if (!(body instanceof Uint8Array)) return finish({ body }, typeof body === 'string' ? plain : {});
    const bytes = encoding === 'identity' || !body.length ? body : decompressed(body, encoding, maxBytes);
    return finish({ body: bytes }, plain, !bytes);
  };
  const checkBody = (req, captured) => {
    const risk = !req[EXEMPT] && stageOn(routePlan(req), 'ip_keyword_block') ? routeRisk(req, captured) : null;
    if (risk && !profile.monitor) return risk;
    if (risk) recordMonitor({ status: risk.status, reason: risk.rule, stage: 'ip_keyword_block' }, req);
    const parsed = reviewed(JSON.parse(native.inspect_body(req[contextKey], JSON.stringify(captured.body), captured.exhausted,
      !!synchronous(options.authenticated,req,false), Date.now()/1000)));
    if (parsed?.would_block) {
      recordMonitor(parsed.would_block, req);
      return null;
    }
    return monitored(parsed);
  };
  middleware.setModel = setModel;
  Object.defineProperty(middleware, Symbol.for('aiwaf.middleware'), { value: true });
  middleware.close = () => {
    if (closed) return;
    if (pending.size) throw new Error('Stop requests and finish in-flight responses before closing the native pipeline');
    closed = true;
    for (const entry of opened) entry.close();
    native.free();
  };
  return middleware;
};
module.exports.DEFER_BODY = DEFER_BODY;
module.exports.regularStores = regularStores;
module.exports.recentAnswers = recentAnswers;
module.exports.rateOverrides = rateOverrides;
module.exports.redisRateCounter = require('./nativeRateCounter').redisRateCounter;
