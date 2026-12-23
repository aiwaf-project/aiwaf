const rateLimiter = require('./rateLimiter');
const { createInspector } = require('./sqlInjection');
const wasmChecks = require('./wasmChecks');
const routeRisks = require('./routeRisks');
const blocklistManager = require('./blocklistManager');
const keywordDetector = require('./keywordDetector');
const dynamicKeyword = require('./dynamicKeyword');
const dynamicKeywordStore = require('./dynamicKeywordStore');
const honeypotDetector = require('./honeypotDetector');
const uuidDetector = require('./uuidDetector');
const anomalyDetector = require('./anomalyDetector');
const headerValidation = require('./headerValidation');
const crawlerVerification = require('./crawlerVerification');
const geoBlocker = require('./geoBlocker');
const middlewareLogger = require('./middlewareLogger');
const exemptions = require('./exemptions');
const requestLogStore = require('./requestLogStore');
const { extractExtendedRequestInfo, getRequestIp } = require('./runtimeUtils');
const { extractFeatures, init: initFeatureUtils, markRequestStart, STATIC_KW } = require('./featureUtils');
const { normalizeSettings } = require('./settingsCompat');
const {
  createRoutePlan,
  normalizeMiddlewareName
} = require('./pathRules');
const {
  isAutoSelection,
  planEnabledMiddlewares
} = require('./middlewarePlan');
const { getEffectivePathRules } = require('./pathManifest');
const {
  validateHeaders: wasmValidateHeaders,
  validateUrl: wasmValidateUrl,
  validateContent: wasmValidateContent,
  validateRecent: wasmValidateRecent
} = require('./wasmAdapter');

function knownRoutes(app) {
  // Skip route checking if app is undefined (common in proxy setups)
  if (!app) return [];
  const stack = app?._router?.stack || [];
  return stack
    .filter(layer => layer.route && layer.route.path)
    .map(layer => layer.route.path);
}

// The words in the app's route paths, which keyword learning leaves alone: Express's routes, and
// the route paths an adapter for another framework puts on req.aiwafRoutePaths (Fastify, hapi).
// Cached per app, or per adapter list, until the route count changes.
const routeWordCache = new WeakMap();
function appRouteWords(app, req) {
  const own = knownRoutes(app);
  const given = Array.isArray(req?.aiwafRoutePaths) ? req.aiwafRoutePaths : [];
  const key = own.length ? app : (given.length ? given : null);
  if (!key) return new Set();
  const routes = own.length ? own.concat(given) : given;
  const cached = routeWordCache.get(key);
  if (cached && cached.count === routes.length) return cached.words;
  const words = new Set();
  const add = route => {
    if (Array.isArray(route)) return route.forEach(add);
    if (route instanceof RegExp) return undefined;
    String(route).toLowerCase().split(/\W+/).forEach(word => { if (word.length > 3) words.add(word); });
    return undefined;
  };
  routes.forEach(add);
  routeWordCache.set(key, { count: routes.length, words });
  return words;
}

// An Express route path (a string, an array of them, or a RegExp) matched against a request
// path: :name is one segment (:name? optional) and * is anything. Other characters are literal.
const compiledRoutes = new Map();
function routeMatches(route, path) {
  if (route instanceof RegExp) return route.test(path);
  if (Array.isArray(route)) return route.some(item => routeMatches(item, path));
  const key = String(route);
  if (compiledRoutes.has(key)) return compiledRoutes.get(key)?.test(path) ?? false;
  const regex = compileRoute(key);
  if (compiledRoutes.size >= 1024) compiledRoutes.clear();
  compiledRoutes.set(key, regex);
  return regex ? regex.test(path) : false;
}

// null when the route can't be compiled, which then matches nothing.
function compileRoute(route) {
  const pattern = String(route).split(/(\/?:\w+\??|\*)/).map(part => {
    if (part === '*') return '.*';
    const param = part.match(/^(\/?):\w+(\?)?$/);
    if (param) return param[2] ? `(?:${param[1] ? '/' : ''}[^/]+)?` : `${param[1] ? '/' : ''}[^/]+`;
    return part.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  }).join('');
  try {
    return new RegExp(`^${pattern}/?$`);
  } catch (_) {
    return null;
  }
}

function matchesKnownRoute(app, path) {
  // In proxy setups, req.app may be undefined or not have routes
  // Return true (treat as known) to skip anomaly detection on proxies
  if (!app || !app._router || !app._router.stack) {
    if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
      console.error(`[AIWAF-ROUTE-CHECK] app=${!!app} app._router=${!!app?._router} returning true (proxy setup)`);
    }
    return true;
  }
  
  const routes = knownRoutes(app);
  
  // If no routes found, assume this is a proxy setup and allow traffic
  if (routes.length === 0) {
    if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
      console.error(`[AIWAF-ROUTE-CHECK] no routes found, returning true (proxy setup)`);
    }
    return true;
  }
  
  const result = routes.some(route => routeMatches(route, path));
  
  if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
    console.error(`[AIWAF-ROUTE-CHECK] path=${path} matched=${result}`);
  }
  
  return result;
}

// For the UUID check: whether the routes this path matches take a uuid parameter; matching none,
// whether the app has UUID routes; null when the app's routes can't be listed.
function uuidRouteState(app, path) {
  const routes = knownRoutes(app);
  if (!routes.length) return null;
  const matching = routes.filter(route => routeMatches(route, path));
  if (matching.length) return matching.some(route => /(^|[/:{_-])uuid([}/_-]|$)/i.test(String(route)));
  return hasUuidRoutes(app);
}

function hasUuidRoutes(app) {
  if (!app || !app._router || !app._router.stack) return null;
  const routes = knownRoutes(app);
  if (routes.length === 0) return null;
  return routes.some(route => /(^|[/:{_-])uuid([}/_-]|$)/i.test(String(route)));
}

function shouldReturnJson(req, opts) {
  if (opts.AIWAF_FORCE_JSON_ERRORS) return true;
  const accepts = req.headers?.accept || '';
  const contentType = req.headers?.['content-type'] || '';
  return accepts.includes('application/json') || contentType.includes('application/json') || req.xhr;
}

function normalizeHeaders(rawHeaders) {
  return Object.fromEntries(
    Object.entries(rawHeaders || {}).map(([key, value]) => {
      let normalizedValue = value;
      if (Array.isArray(normalizedValue)) {
        normalizedValue = normalizedValue.join(', ');
      } else if (normalizedValue !== undefined && normalizedValue !== null) {
        normalizedValue = String(normalizedValue);
      }
      return [String(key).toLowerCase(), normalizedValue];
    })
  );
}

function normalizedMiddlewareList(list) {
  if (!Array.isArray(list)) return list;
  return list.map(normalizeMiddlewareName);
}

function applyAutoMiddlewareDefaults(opts, enabled, rawOpts = {}) {
  if (!isAutoSelection(opts.AIWAF_MIDDLEWARES)) return opts;
  const nextOpts = { ...opts };
  const legacy = rawOpts.AIWAF_SETTINGS || {};
  const loggingExplicit = Object.prototype.hasOwnProperty.call(rawOpts, 'AIWAF_MIDDLEWARE_LOGGING')
    || Object.prototype.hasOwnProperty.call(rawOpts, 'middlewareLogging')
    || legacy.logging?.enabled !== undefined
    || process.env.AIWAF_MIDDLEWARE_LOGGING !== undefined;
  const geoExplicit = Object.prototype.hasOwnProperty.call(rawOpts, 'AIWAF_GEO_BLOCK_ENABLED')
    || Object.prototype.hasOwnProperty.call(rawOpts, 'geoBlockEnabled')
    || legacy.geo?.enabled !== undefined
    || process.env.AIWAF_GEO_BLOCK_ENABLED !== undefined;

  if (enabled.has('logging') && !loggingExplicit) {
    nextOpts.AIWAF_MIDDLEWARE_LOGGING = true;
  }
  if (enabled.has('geo_block') && !geoExplicit) {
    nextOpts.AIWAF_GEO_BLOCK_ENABLED = true;
  }
  return nextOpts;
}


// The first aiwaf-wasm with every engine feature from_settings relies on: stores, shared rate
// counts, path-rule limits, monitor mode and UUID resolvers.
const NATIVE_DEFAULT_WASM = '0.2.9';

function installedWasmVersion() {
  const dir = require('./wasmAdapter').wasmPackageDir();
  if (!dir) return null;
  try { return JSON.parse(require('fs').readFileSync(require('path').join(dir, 'package.json'), 'utf8')).version; } catch (_) { return null; }
}
function atLeast(version, minimum) {
  const parse = v => String(v).split('-')[0].split('.').map(Number);
  const [a, b] = [parse(version), parse(minimum)];
  for (let i = 0; i < 3; i++) if ((a[i] || 0) !== (b[i] || 0)) return (a[i] || 0) > (b[i] || 0);
  return true;
}
const OFF = new Set(['false', '0', 'off', 'no']);

/**
 * Whether aiwaf(options) runs the native pipeline when AIWAF_NATIVE_PIPELINE isn't set: when
 * the installed aiwaf-wasm has every native feature and every option carries over exactly.
 */
function automaticNative(rawOpts) {
  if (OFF.has(String(process.env.AIWAF_NATIVE_PIPELINE ?? '').trim().toLowerCase())) return null;
  const version = installedWasmVersion();
  if (!version) return staysRegular('aiwaf-wasm isn\'t installed (npm install aiwaf-wasm).');
  if (!atLeast(version, NATIVE_DEFAULT_WASM)) {
    return staysRegular(`the installed aiwaf-wasm ${version} is older than ${NATIVE_DEFAULT_WASM} (npm install aiwaf-wasm@latest).`);
  }
  let conversion;
  try {
    conversion = require('./nativeSettings').nativeOptionsFromSettings(rawOpts);
  } catch (error) {
    // Options the converter can't read stay with the regular middleware.
    return staysRegular(`its options couldn't be converted (${error && error.message}).`);
  }
  const differences = conversion.differences();
  if (!differences.length) return conversion;
  return staysRegular(`these options don't carry over to it exactly:\n${differences
    .map(note => `- ${note.setting}: ${note.outcome}. ${note.detail}`.trimEnd()).join('\n')}`);
}

// Why an app runs the regular middleware and not the native pipeline, said once per reason.
const reportedReasons = new Set();
function staysRegular(reason) {
  if (!reportedReasons.has(reason)) {
    reportedReasons.add(reason);
    console.info(`AIWAF: using the regular middleware, not the native pipeline, because ${reason}`);
  }
  return null;
}

// Store reads fail open, as exemption checks already do: a storage outage is reported once per
// kind and requests carry on unblocked, rather than every request failing.
const reportedStoreFailures = new Set();
function storeFailed(what, error) {
  if (reportedStoreFailures.has(what)) return;
  reportedStoreFailures.add(what);
  require('./telemetryHook').reportRuntimeException(error);
  console.warn(`AIWAF: ${what} failed (${error && error.message}); continuing without it. This is reported once.`);
}
// The exemption answer for a request, asked once: the payload check and the main check both need it.
const EXEMPT = Symbol('aiwaf.exempt');
const exemptRequest = (req, ip, path) => {
  const key = `${ip}\0${String(path || '').toLowerCase()}`;
  if (req[EXEMPT]?.key !== key) req[EXEMPT] = { key, result: exemptions.isExemptRequest(ip, path) };
  return req[EXEMPT].result;
};
const isBlocked = ip => Promise.resolve().then(() => blocklistManager.isBlocked(ip))
  .catch(error => { storeFailed('blocklist read', error); return false; });
// As isBlocked, and whether the blocklist answered at all: a failed read isn't an answer.
const readBlocklist = ip => Promise.resolve().then(() => blocklistManager.isBlocked(ip))
  .then(blocked => ({ answered: true, blocked: !!blocked }),
    error => { storeFailed('blocklist read', error); return { answered: false, blocked: false }; });
const recentRequests = limit => Promise.resolve().then(() => requestLogStore.recent(limit))
  .catch(error => { storeFailed('request log read', error); return []; });

module.exports = function aiwaf(rawOpts = {}) {
  const profiles = require('./profiles');
  const activeProfile = profiles.activate(rawOpts.AIWAF_PROFILE ?? rawOpts.profile);
  if (activeProfile === 'monitor' && rawOpts.AIWAF_NATIVE_PIPELINE === false) {
    console.warn('AIWAF monitor: running the regular JS middleware; nothing is blocked; what would be blocked is logged.');
  }
  if (rawOpts.AIWAF_NATIVE_PIPELINE === false) {
    const { AIWAF_NATIVE_PIPELINE: _off, ...regularOpts } = rawOpts;
    rawOpts = regularOpts;
  } else if (rawOpts.AIWAF_NATIVE_PIPELINE === undefined) {
    const conversion = automaticNative(rawOpts);
    if (conversion) {
      console.info(activeProfile === 'monitor'
        ? 'AIWAF: running the native WASM pipeline in monitor mode (shadow state; nothing is blocked).'
        : 'AIWAF: using the native pipeline, since every option carries over to it. '
          + 'Set AIWAF_NATIVE_PIPELINE: false (or the environment variable) to keep the regular middleware.');
      rawOpts = { ...rawOpts, AIWAF_NATIVE_PIPELINE: { fromSettings: true, conversion, automatic: rawOpts } };
    } else if (activeProfile === 'monitor') {
      console.warn('AIWAF monitor: running the regular JS middleware; nothing is blocked; what would be blocked is logged.');
    }
  }
  if (rawOpts.AIWAF_NATIVE_PIPELINE !== undefined) {
    let native = rawOpts.AIWAF_NATIVE_PIPELINE;
    const fromSettings = native === 'from_settings' || (native && typeof native === 'object' && native.fromSettings);
    if (fromSettings) {
      // Convert the regular options passed alongside; native options given here win, as in Python.
      const { AIWAF_NATIVE_PIPELINE: _ignored, ...regular } = rawOpts;
      const { fromSettings: _flag, profile: overrides, conversion: converted, automatic: _automatic, ...nativeOptions } = typeof native === 'object' ? native : {};
      const conversion = converted || require('./nativeSettings').nativeOptionsFromSettings(regular);
      conversion.log(nativeOptions.logger || console);
      native = { ...conversion.options, ...nativeOptions, profile: { ...conversion.profile, ...(overrides || {}) } };
      // Chosen automatically, it runs only if it can answer exactly as the regular middleware.
      if (rawOpts.AIWAF_NATIVE_PIPELINE.automatic) native.exact = true;
    } else if (Object.keys(rawOpts).some(key => key !== 'AIWAF_NATIVE_PIPELINE')) {
      throw new Error('Native pipeline uses a dedicated profile; do not mix legacy options');
    }
    const automatic = rawOpts.AIWAF_NATIVE_PIPELINE?.automatic;
    let ready = require('./nativePipeline')(native);
    if (automatic) {
      // Chosen automatically: if it can't start, the regular middleware runs instead, as it
      // would have without the switch. A native pipeline chosen explicitly keeps its error.
      ready = ready.catch(error => {
        console.warn(`AIWAF: the native pipeline couldn't start (${error.message}), so the regular middleware runs instead.`);
        const regular = aiwaf({ ...automatic, AIWAF_NATIVE_PIPELINE: false });
        // The native methods framework adapters call.
        Object.assign(regular, { inspectBody: () => null, close: () => {}, setModel: () => {},
          diagnostics: () => ({ native: false, engine: 'js', monitor: activeProfile === 'monitor', fallback: error.message }) });
        return regular;
      });
    }
    // Compatibility wrapper for framework adapters. Await ready during application startup.
    // A startup failure goes to next(error) for each request instead of an unhandled rejection.
    const middleware = (req, res, next) => ready.then(handler => handler(req, res, next)).catch(next);
    middleware.ready = ready;
    middleware.inspectPayload = async req => (await ready).inspectPayload(req);
    return middleware;
  }
  let opts = normalizeSettings(rawOpts);
  require('./telemetryHook').runtimeClient('express', activeProfile === 'monitor' ? 'monitor' : 'block',
    opts.AIWAF_REDIS_URL ? 'redis' : 'memory');
  const inspectSql = createInspector(opts);
  opts.AIWAF_MIDDLEWARES = normalizedMiddlewareList(opts.AIWAF_MIDDLEWARES);
  opts.AIWAF_DISABLE_MIDDLEWARES = normalizedMiddlewareList(opts.AIWAF_DISABLE_MIDDLEWARES) || [];
  const pathRules = getEffectivePathRules(opts.AIWAF_PATH_RULES, { manifestPath: opts.AIWAF_PATH_MANIFEST });
  const observeRisks = routeRisks.createObserver(opts);
  // AIWAF_RECORD_INPUTS (an option or the environment) records what each route's handler reads,
  // for init; without it this does nothing.
  const recordReads = require('./inputRecorder').recordInputs({ path: opts.AIWAF_RECORD_INPUTS });
  // The SQL check and route checks run in aiwaf-wasm. Requests wait for it, and fail if it's missing.
  const checksReady = wasmChecks.load();
  checksReady.catch(() => {});

  let enabledMiddlewares = planEnabledMiddlewares({
    orderedAvailable: [
      'geo_block',
      'ip_keyword_block',
      'rate_limit',
      'ai_anomaly',
      'honeypot',
      'uuid_tamper',
      'header_validation',
      'logging'
    ],
    requested: opts.AIWAF_MIDDLEWARES,
    disabled: opts.AIWAF_DISABLE_MIDDLEWARES,
    accessLog: opts.AIWAF_ACCESS_LOG,
    geoEnabledFlag: !!opts.AIWAF_GEO_BLOCK_ENABLED,
    staticBlockCountries: opts.AIWAF_GEO_BLOCK_COUNTRIES || [],
    dynamicBlockCountries: [],
    hasUuidRoutes: null
  });
  opts = applyAutoMiddlewareDefaults(opts, enabledMiddlewares, rawOpts);

  rateLimiter.init(opts);
  keywordDetector.init(opts);
  dynamicKeyword.init(opts);
  honeypotDetector.init(opts);
  uuidDetector.init(opts);
  anomalyDetector.init(opts);
  initFeatureUtils(opts);
  headerValidation.init(opts);
  const allowedBots = crawlerVerification.allowedBots(opts.AIWAF_ALLOWED_BOTS);
  const userAgentBlocked = crawlerVerification.ownUserAgentBlocks(opts);
  const botListFile = opts.AIWAF_BOT_LIST_REFRESH ? opts.AIWAF_BOT_LIST_FILE : null;
  geoBlocker.init(opts);
  middlewareLogger.init(opts);
  exemptions.init(opts);

  if (opts.AIWAF_CLEAR_STATE_ON_START) {
    Promise.allSettled([
      blocklistManager.clear(),
      requestLogStore.clear(),
      dynamicKeywordStore.clear()
    ]).catch(() => {});
  }

  const inspectPayload = async (req, res) => {
    const path = String(req.path || req.url || '/').split('?')[0].toLowerCase();
    const ip = getRequestIp(req, opts.AIWAF_TRUSTED_PROXIES, opts.AIWAF_PROXY_HEADER);
    const plan = createRoutePlan(path, pathRules, req.aiwafRoute || {});
    if (!enabledMiddlewares.has('ip_keyword_block') || !plan.shouldApply('ip_keyword_block')
        || await exemptRequest(req, ip, path)) return null;
    await checksReady;
    await inspectSql.prepare(req, !!observeRisks);
    const unparsed = observeRisks ? inspectSql.unparsed(req) : undefined;
    let finding = inspectSql(req, res);
    // A body too large to check is refused before the route checks copy it to the engine, whose
    // memory never shrinks. In the other modes they read all of it, or padding would hide an attack from
    // them: there, the limit of the parser that read the body caps the memory.
    if (finding?.status === 413 && finding.mode === 'block') return finding;
    const riskFinding = observeRisks ? observeRisks(req, unparsed) : null;
    if (riskFinding) return riskFinding;
    // The route's saved inputs review the general check's answer: see AIWAF_ROUTE_SCHEMA_MODE.
    if (observeRisks?.review && finding?.status !== 413 && finding?.source !== 'headers') {
      finding = finding?.source === 'path'
        ? observeRisks.reviewPath(req, finding, inspectSql.maxBytes)
        : observeRisks.review(req, finding, inspectSql.maxBytes, unparsed);
    }
    // A finding in a header or the path is only logged in monitor mode, so the query and body still get their review.
    if (observeRisks?.review && finding?.mode === 'monitor' && (finding.source === 'headers' || finding.source === 'path')) {
      finding = observeRisks.review(req, null, inspectSql.maxBytes, unparsed) || finding;
    }
    if (finding?.mode === 'monitor') {
      (opts.logger || console).warn?.({ event: 'aiwaf.payload', rule: finding.rule, mode: finding.mode });
      return null;
    }
    return finding;
  };
  const handle = async (req, res, handOn) => {
    // Recording starts as the request is handed on, so AIWAF's own reads aren't the handler's.
    const next = (...args) => recordReads(req, res, () => handOn(...args));
    const ip = getRequestIp(req, opts.AIWAF_TRUSTED_PROXIES, opts.AIWAF_PROXY_HEADER);
    // Geo checks and logging must judge the same address as this middleware.
    req.aiwafClientIp = ip;
    const path = String(req.path || req.url || '/').toLowerCase();
    const method = String(req.method || 'GET').toUpperCase();
    if (isAutoSelection(opts.AIWAF_MIDDLEWARES)) {
      enabledMiddlewares = planEnabledMiddlewares({
        orderedAvailable: [
          'geo_block',
          'ip_keyword_block',
          'rate_limit',
          'ai_anomaly',
          'honeypot',
          'uuid_tamper',
          'header_validation',
          'logging'
        ],
        requested: opts.AIWAF_MIDDLEWARES,
        disabled: opts.AIWAF_DISABLE_MIDDLEWARES,
        accessLog: opts.AIWAF_ACCESS_LOG,
        geoEnabledFlag: !!opts.AIWAF_GEO_BLOCK_ENABLED,
        staticBlockCountries: opts.AIWAF_GEO_BLOCK_COUNTRIES || [],
        dynamicBlockCountries: [],
        hasUuidRoutes: hasUuidRoutes(req.app)
      });
    }
    const routePlan = createRoutePlan(path, pathRules, req.aiwafRoute || {});
    const shouldApply = name => enabledMiddlewares.has(normalizeMiddlewareName(name)) && routePlan.shouldApply(name);
    // A block that can't be written is reported; the request is still denied.
    const blockIp = reason => Promise.resolve().then(() => blocklistManager.block(ip, reason, {
      extendedRequestInfo: extractExtendedRequestInfo(req, {
        enabled: opts.AIWAF_CAPTURE_EXTENDED_REQUEST_INFO,
        maxHeaders: opts.AIWAF_EXTENDED_INFO_MAX_HEADERS,
        maxValueLength: opts.AIWAF_EXTENDED_INFO_MAX_VALUE_LENGTH
      }) || {}
    })).catch(error => { storeFailed('blocklist write', error); return false; });
    
    // Debug: Log first character of path to ensure it's being captured
    if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
      console.error(`[AIWAF-DEBUG] method=${method} path=${path} req.path=${req.path} req.url=${req.url} ip=${ip} req.ip=${req.ip} x-forwarded-for=${req.headers?.['x-forwarded-for']}`);
    }

    if (shouldApply('logging')) {
      middlewareLogger.attach(req, res, { ip });
    }
    markRequestStart(req);

    const deny = (status, code, reason, country = '') => {
      const rule = String(reason || code || '').split(':', 1)[0];
      const stage = ({ blocklist: 'blocklist', geo_block: 'geo_block', rate_limit: 'rate_limit',
        flood_or_blocklist: 'rate_limit', anomaly: 'ai_anomaly', uuid: 'uuid_tamper',
        honeypot: 'honeypot', method_not_allowed: 'method_validation',
        static: 'ip_keyword_block', dynamic: 'ip_keyword_block',
        wasm_header: 'header_validation', wasm_url: 'ip_keyword_block',
        wasm_content: 'ip_keyword_block', wasm_recent: 'ip_keyword_block' })[rule] ||
        (require('./telemetryHook').RUNTIME_RULES?.has(rule) ? rule : null);
      if (stage) require('./telemetryHook').countRuntimeRule(stage,
        opts.AIWAF_PROFILE === 'monitor' ? 'monitor' : 'block');
      if (opts.AIWAF_PROFILE === 'monitor') {
        // A dry run: say what would be blocked, and let the request through.
        require('./profiles').wouldBlock(method, path, ip, status, reason || code);
        return next();
      }
      middlewareLogger.markBlocked(res, reason || code, country);
      if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
        console.error(`[AIWAF-BLOCK] status=${status} code=${code} reason=${reason} ip=${ip}`);
      }
      if (shouldReturnJson(req, opts)) {
        res.status(status).json({ error: code });
      } else {
        res.status(status).send(code);
      }
    };

    if (opts.AIWAF_METHOD_POLICY_ENABLED === true) {
      const allowed = (opts.AIWAF_ALLOWED_METHODS || ['GET', 'POST', 'HEAD', 'OPTIONS'])
        .map(m => String(m).toUpperCase());
      if (!allowed.includes(method)) {
        if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
          console.error(`[AIWAF-BLOCK-METHOD] method=${method} not in allowed=${allowed.join(',')}`);
        }
        await blockIp(`method_not_allowed:${method}`);
        return deny(405, 'blocked', `method_not_allowed:${method}`);
      }
    }

    if (await exemptRequest(req, ip, path)) {
      if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
        console.error(`[AIWAF-EXEMPT] path=${path}`);
      }
      return next();
    }

    // Whether the blocklist just answered that it doesn't list this address, so the rate check
    // needn't ask again. A failed read leaves that to the rate check, which follows the failure mode.
    const blocklist = shouldApply('ip_keyword_block') ? await readBlocklist(ip) : null;
    const blocklistChecked = !!blocklist?.answered;
    if (blocklist?.blocked) {
      if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
        console.error(`[AIWAF-BLOCK-BLOCKLIST] ip=${ip}`);
      }
      return deny(403, 'blocked', 'blocklist');
    }

    const payloadFinding = await inspectPayload(req, res);
    if (payloadFinding) return deny(payloadFinding.status, payloadFinding.rule, payloadFinding.rule);

    // A known bot confirmed by its IP ranges or DNS skips the header checks; one that only claims to
    // be a search crawler is refused. A refusal for the User-Agent alone doesn't blocklist the address.
    let confirmedCrawler = false;
    if (shouldApply('header_validation') && opts.AIWAF_HEADER_VALIDATION && opts.AIWAF_VERIFY_CRAWLERS !== false
      && !headerValidation.isStaticRequest(req.path || req.url || '')) {
      const verdict = await crawlerVerification.botVerdict(req.headers?.['user-agent'], ip, allowedBots, userAgentBlocked, botListFile);
      if (verdict === 'unverified') return deny(403, 'blocked', crawlerVerification.UNVERIFIED_CRAWLER_REASON);
      confirmedCrawler = verdict === 'verified';
    }

    if (shouldApply('header_validation') && !confirmedCrawler) {
      const headerReason = headerValidation.validate(req);
      if (headerReason) {
        if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
          console.error(`[AIWAF-BLOCK-HEADER] reason=${headerReason}`);
        }
        if (!crawlerVerification.isUserAgentOnly(headerReason)) await blockIp(headerReason);
        return deny(403, 'blocked', headerReason);
      }
    }

    const headerValidationApplies = shouldApply('header_validation') && !confirmedCrawler;
    const ipKeywordApplies = shouldApply('ip_keyword_block');
    const wasmValidationEnabled = opts.AIWAF_WASM_VALIDATION !== false && (headerValidationApplies || ipKeywordApplies);
    const wasmHeaderValidationEnabled = opts.AIWAF_WASM_HEADER_VALIDATION !== false;
    if (wasmValidationEnabled) {
      const pathForHeaders = req.path || req.url || '';
      const wasmConfig = headerValidation.getWasmConfig(req.method);
      const shouldSkipWasmHeaders = headerValidation.isStaticRequest(pathForHeaders);
      const headerWasmReason = (shouldSkipWasmHeaders || !wasmHeaderValidationEnabled || !headerValidationApplies)
        ? null
        : await wasmValidateHeaders(normalizeHeaders(req.headers || {}), wasmConfig);
      if (headerWasmReason) {
        if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
          console.error(`[AIWAF-BLOCK-WASM-HEADER] reason=${headerWasmReason}`);
        }
        if (!crawlerVerification.isUserAgentOnly(`wasm_header:${headerWasmReason}`)) {
          await blockIp(`wasm_header:${headerWasmReason}`);
        }
        return deny(403, 'blocked', `wasm_header:${headerWasmReason}`);
      }

      if (ipKeywordApplies) {
        const host = req.headers?.host || '';
        const urlPath = req.originalUrl || req.url || '/';
        const protocol = req.protocol || (req.headers?.['x-forwarded-proto'] || 'http');
        const fullUrl = host ? `${protocol}://${host}${urlPath}` : urlPath;
        const urlWasmReason = await wasmValidateUrl(fullUrl);
        if (urlWasmReason) {
          if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
            console.error(`[AIWAF-BLOCK-WASM-URL] reason=${urlWasmReason}`);
          }
          await blockIp(`wasm_url:${urlWasmReason}`);
          return deny(403, 'blocked', `wasm_url:${urlWasmReason}`);
        }

        if (req.body !== undefined && req.body !== null) {
          let content = req.body;
          if (Buffer.isBuffer(content)) {
            content = content.toString('utf8');
          } else if (typeof content === 'object') {
            try {
              content = JSON.stringify(content);
            } catch (err) {
              content = String(content);
            }
          } else {
            content = String(content);
          }

          if (content && content.length) {
            const contentWasmReason = await wasmValidateContent(content);
            if (contentWasmReason) {
              if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
                console.error(`[AIWAF-BLOCK-WASM-CONTENT] reason=${contentWasmReason}`);
              }
              await blockIp(`wasm_content:${contentWasmReason}`);
              return deny(403, 'blocked', `wasm_content:${contentWasmReason}`);
            }
          }
        }
      }

      if (opts.AIWAF_WASM_VALIDATE_RECENT && shouldApply('ai_anomaly')) {
        const recentRows = await recentRequests(200);
        const recent = recentRows
          .filter(row => row.ip_address === ip)
          .map(row => ({ path: row.path, status: Number(row.status || 0) }));
        if (recent.length) {
          const recentWasmReason = await wasmValidateRecent(recent);
          if (recentWasmReason) {
            if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
              console.error(`[AIWAF-BLOCK-WASM-RECENT] reason=${recentWasmReason}`);
            }
            await blockIp(`wasm_recent:${recentWasmReason}`);
            return deny(403, 'blocked', `wasm_recent:${recentWasmReason}`);
          }
        }
      }
    }

    if (shouldApply('geo_block')) {
      const geoResult = await geoBlocker.check(req);
      if (geoResult.blocked) {
        if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
          console.error(`[AIWAF-BLOCK-GEO] reason=${geoResult.reason}`);
        }
        await blockIp(geoResult.reason || 'geo_block');
        return deny(403, 'blocked', geoResult.reason || 'geo_block', geoResult.country);
      }
    }

    if (shouldApply('honeypot')) {
      const honeypotResult = honeypotDetector.evaluate(req, ip, path);
      if (honeypotResult.triggered) {
        if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
          console.error(`[AIWAF-BLOCK-HONEYPOT] reason=${honeypotResult.reason}`);
        }
        await blockIp(honeypotResult.reason || 'honeypot');
        const status = honeypotResult.statusCode || 403;
        const code = honeypotResult.errorCode || 'bot_detected';
        return deny(status, code, honeypotResult.reason || 'honeypot');
      }
    }

    if (shouldApply('rate_limit')) {
      try {
        const rateOverrides = routePlan.getOverrides('RATE_LIMIT');
        const flooded = await rateLimiter.record(ip, rateOverrides);

        if (await rateLimiter.isBlocked(ip, rateOverrides, flooded || !blocklistChecked)) {
          if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
            console.error(`[AIWAF-BLOCK-RATE] ip=${ip}`);
          }
          if (await isBlocked(ip)) {
            return deny(403, 'blocked', 'flood_or_blocklist');
          }
          return deny(429, 'too_many_requests', 'rate_limit');
        }
      } catch (error) {
        if (error.code === 'AIWAF_RATE_CACHE_UNAVAILABLE') {
          return deny(503, 'temporarily_unavailable', 'rate_cache_unavailable');
        }
        throw error;
      }
    }

    if (shouldApply('ip_keyword_block')) {
      const staticMatch = await keywordDetector.checkAccelerated(path);
      if (staticMatch && !exemptions.shouldSkipKeyword(staticMatch, path)) {
        if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
          console.error(`[AIWAF-BLOCK-STATIC-KW] match=${staticMatch}`);
        }
        await blockIp(`static:${staticMatch}`);
        return deny(403, 'blocked', `static:${staticMatch}`);
      }

      // A learned word from the app's own routes never blocks (learned by an older version, or
      // by training on logs where the route had no successful hits).
      const dynamicMatch = await dynamicKeyword.checkAccelerated(path, appRouteWords(req.app, req));
      if (dynamicMatch && !exemptions.shouldSkipKeyword(dynamicMatch, path)) {
        if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
          console.error(`[AIWAF-BLOCK-DYNAMIC-KW] match=${dynamicMatch}`);
        }
        await blockIp(`dynamic:${dynamicMatch}`);
        return deny(403, 'blocked', `dynamic:${dynamicMatch}`);
      }
    }

    if (shouldApply('uuid_tamper') && uuidDetector.applies(req, uuidRouteState(req.app, req.path || path))
      && await uuidDetector.isSuspicious(req)) {
      if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
        console.error(`[AIWAF-BLOCK-UUID]`);
      }
      await blockIp('uuid');
      return deny(403, 'blocked', 'uuid');
    }

    if (shouldApply('ai_anomaly') && !matchesKnownRoute(req.app, req.path || req.url || '/')) {
      if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
        console.error(`[AIWAF-ANOMALY-CHECK] path=${req.path || req.url} has no known route`);
      }
      const features = await extractFeatures(req);
      const isAnomaly = await anomalyDetector.isAnomalous(features);
      if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
        console.error(`[AIWAF-ANOMALY-RESULT] isAnomaly=${isAnomaly} hasModel=${anomalyDetector.hasModel()} isSufficient=${anomalyDetector.isModelSufficientlyTrained()}`);
      }
      if (isAnomaly && anomalyDetector.isModelSufficientlyTrained()) {
        // Analyze recent behavior before blocking.
        const now = Date.now();
        const recentData = (await recentRequests(5000))
          .filter(row => row.ip_address === ip)
          .map(row => ({
            timestamp: row.created_at ? new Date(row.created_at).getTime() : now,
            path: row.path,
            status: Number(row.status || 0),
            responseTime: Number(row.response_time_ms || 0)
          }))
          .filter(entry => now - entry.timestamp <= 5 * 60 * 1000);

        const stats = await anomalyDetector.analyzeRecentBehaviorAccelerated(recentData);
        if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
          console.error(`[AIWAF-ANOMALY-STATS] should_block=${stats?.should_block}`);
        }
        if (stats && stats.should_block) {
          const reason = `AI anomaly + scanning 404s (total:${stats.max_404s}, scanning:${stats.scanning_404s}, kw:${stats.avg_kw_hits.toFixed(1)}, burst:${stats.avg_burst.toFixed(1)})`;
          if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
            console.error(`[AIWAF-ANOMALY-BLOCKING] reason=${reason}`);
          }
          await blockIp(reason);
          return deny(403, 'blocked', 'anomaly');
        }
      } else if (!anomalyDetector.isModelSufficientlyTrained()) {
        // No sufficient model - skip aggressive anomaly detection
        // Fallback is disabled until we have at least 10k training samples
        if (process.env.AIWAF_DEBUG_MIDDLEWARE) {
          console.error(`[AIWAF-ANOMALY-FALLBACK-DISABLED] No sufficiently trained model available - skipping fallback`);
        }
      }
    }

    res.on('finish', () => {
      const statusCode = Number(res.statusCode || 0);
      anomalyDetector.maybeLearnKeyword(req.path || req.url || '', statusCode, opts, appRouteWords(req.app, req));
    });

    next();
  };
  // Express 4 doesn't await middleware, so an error here would otherwise be an unhandled
  // rejection, which ends the process, and the request would hang. It goes to next(error).
  const middleware = (req, res, next) => handle(req, res, next).catch(error => {
    if (!res.headersSent) next(error);
  });
  Object.defineProperty(middleware, Symbol.for('aiwaf.middleware'), { value: true });
  middleware.inspectPayload = inspectPayload;
  middleware.diagnostics = () => ({ native: false, engine: 'js', monitor: opts.AIWAF_PROFILE === 'monitor' });
  return middleware;
};

module.exports.NATIVE_DEFAULT_WASM = NATIVE_DEFAULT_WASM;
module.exports.matchesKnownRoute = matchesKnownRoute;
module.exports.appRouteWords = appRouteWords;
module.exports.uuidRouteState = uuidRouteState;
