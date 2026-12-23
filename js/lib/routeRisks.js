'use strict';

// Uses audit findings to check risky routes' inputs on live requests. The checks run in
// aiwaf-wasm. Matches are logged and, in block mode (the default), blocked. Log events never
// include request values.
const { computePolicyHash, loadManifest, writeManifest } = require('./pathManifest');
const { bodyBytes } = require('./sqlInjection');
const { isMultipart, asText } = require('./bodyPeek');
const wasmChecks = require('./wasmChecks');
const inputSchema = require('./inputSchema');
const { mergeInto } = inputSchema;
const inputSources = require('./inputSources');

// The operations a saved finding can name. The rules for each run in aiwaf-wasm.
const SINKS = [
  'sql', 'nosql', 'command', 'path', 'ssrf', 'code', 'template', 'deserialization', 'xss', 'redirect', 'ldap', 'xpath', 'xxe',
  'redos', 'prototype'
];

/** Returns the first rule for this operation that matches the value. Needs aiwaf-wasm loaded. */
function ruleFor(sink, value) {
  return wasmChecks.get().route_rule(String(sink), String(value)) ?? null;
}

/** The manifest with its routes matched without regard to case, as Express and Koa match them. */
const ignoreCase = manifest => (manifest && typeof manifest === 'object' ? { ...manifest, ignore_case: true } : null);

/** A path with its letters decoded as the routers of Fastify and AdonisJS do; they refuse one that can't be. */
function decodedPath(path) {
  try { return decodeURI(path.replace(/%25/g, '%2525')); } catch (_) { return path; }
}

/** The path below a prefix that the middleware is mounted on, and the whole one, as the manifest has it. */
function routePaths(req) {
  // The router's own reading of the path, where it decodes it first.
  const own = req.aiwafServedPath ?? String(req.path || req.url || '/').split('?')[0];
  return [own, (typeof req.baseUrl === 'string' ? req.baseUrl : '') + own];
}

const FORM = /^\s*application\/x-www-form-urlencoded\s*(?:;|$)/i;

/**
 * A body that no parser has read, marked with a leading & when it was sent as a form, so that the
 * review reads it as one whatever it starts with. JSON sent with a form's type is read as
 * JSON, and with an & both ways.
 */
function sentAs(req, body) {
  if (!FORM.test(String(req.headers?.['content-type'] || '')) || !(typeof body === 'string' || body instanceof Uint8Array)) return body;
  const bytes = Buffer.from(body);
  const start = bytes.toString('latin1').trimStart()[0];
  return !start || ((start === '{' || start === '[') && !bytes.includes('&')) ? body : Buffer.concat([Buffer.from('&'), bytes]);
}

/** Compiles a manifest's saved risks in aiwaf-wasm. Needs aiwaf-wasm loaded. */
function compileRisks(manifest) {
  return new (wasmChecks.get().RouteRiskChecker)(JSON.stringify(ignoreCase(manifest)));
}

// Turns a parsed query object back into name=value pairs, as in user[$ne]=1.
function queryString(query, prefix = '', out = []) {
  if (query === null || query === undefined) return out;
  if (typeof query !== 'object') {
    out.push(`${encodeURIComponent(prefix)}=${encodeURIComponent(String(query))}`);
    return out;
  }
  for (const [key, value] of Object.entries(query)) queryString(value, prefix ? `${prefix}[${key}]` : key, out);
  return out;
}

// The body as bytes, read as a multipart form only when it is one.
const requestBody = (req, body) => (isMultipart(req) ? body : asText(bodyBytes(body) || Buffer.alloc(0)));

/** Checks one request against a compiled checker and returns its matches. */
function inspectRisks(checker, path, query, body) {
  const text = typeof query === 'string' ? query : queryString(query).join('&');
  return JSON.parse(checker.inspect(String(path || '/'), text, bodyBytes(body) || Buffer.alloc(0)));
}

/**
 * Strict inputs (AIWAF_STRICT_INPUTS, off by default): on a route whose saved input list is
 * complete, a query or body name the route never reads is an unexpected input, logged in the
 * route schema's monitor mode and blocked in enforce mode. AIWAF_STRICT_INPUTS_ALLOW adds names
 * to always allow (a trailing * matches any rest) to the engine's own: CSRF tokens, utm_*,
 * fbclid, gclid, msclkid and _. Returns { allow } when on, or null.
 */
function strictInputs(options = {}) {
  const raw = options.AIWAF_STRICT_INPUTS ?? process.env.AIWAF_STRICT_INPUTS ?? '';
  const on = raw === true || ['1', 'true', 'yes', 'on'].includes(String(raw).trim().toLowerCase());
  if (!on) return null;
  const names = (value, setting) => {
    const listed = value ?? process.env[setting] ?? [];
    return (Array.isArray(listed) ? listed : String(listed).split(',')).map(name => String(name).trim()).filter(Boolean);
  };
  // AIWAF_STRICT_INPUTS_EXEMPT: path prefixes strict inputs skips, as /webhooks/ or /legacy/*.
  return { allow: names(options.AIWAF_STRICT_INPUTS_ALLOW, 'AIWAF_STRICT_INPUTS_ALLOW'),
    exempt: names(options.AIWAF_STRICT_INPUTS_EXEMPT, 'AIWAF_STRICT_INPUTS_EXEMPT') };
}

/** The manifest the engine gets: with strict_inputs added when strict inputs is on. */
const withStrict = (manifest, strict) => (strict && manifest && typeof manifest === 'object' ? { ...manifest, strict_inputs: strict } : manifest);

const hasRisks = manifest => Object.values((manifest && manifest.routes) || {})
  .some(entry => entry && Array.isArray(entry.injection_risks) && entry.injection_risks.length);
const hasInputs = manifest => Object.values((manifest && manifest.routes) || {})
  .some(entry => entry && entry.inputs && typeof entry.inputs === 'object' && !Array.isArray(entry.inputs));

/**
 * Reviews a request against the inputs init saved for its route, after the general check found
 * `found` (a rule, or null). Returns {action: 'mismatch', route, input, type},
 * {action: 'relax', route, rule}, or null to keep the general check's answer. See aiwaf-rust.
 */
function reviewRequest(checker, path, query, body, maxBytes, found, method = '') {
  const text = typeof query === 'string' ? query : queryString(query).join('&');
  const bytes = bodyBytes(body) || Buffer.alloc(0);
  // With the method, strict inputs check that method's own list; older engines only have review.
  if (method && typeof checker.review_method === 'function') {
    return JSON.parse(checker.review_method(String(method), String(path || '/'), text, bytes, maxBytes, found || ''));
  }
  return JSON.parse(checker.review(String(path || '/'), text, bytes, maxBytes, found || ''));
}

/**
 * Returns a function that checks a request, or null when there's nothing to check. The function
 * returns a blocking finding in block mode, and null otherwise.
 */
function createObserver(options = {}) {
  const mode = String(options.AIWAF_INJECTION_RISK_MODE ?? process.env.AIWAF_INJECTION_RISK_MODE ?? 'block').trim().toLowerCase();
  if (!['block', 'log', 'off'].includes(mode)) throw new Error('AIWAF_INJECTION_RISK_MODE must be block, log, or off');
  let schema = String(options.AIWAF_ROUTE_SCHEMA_MODE ?? process.env.AIWAF_ROUTE_SCHEMA_MODE ?? 'monitor').trim().toLowerCase();
  if (!['enforce', 'monitor', 'off'].includes(schema)) throw new Error('AIWAF_ROUTE_SCHEMA_MODE must be enforce, monitor, or off');
  const strict = schema === 'off' ? null : strictInputs(options);
  const manifest = withStrict(loadManifest(options.AIWAF_PATH_MANIFEST || undefined), strict);
  if (!hasInputs(manifest)) schema = 'off';
  if ((mode === 'off' || !hasRisks(manifest)) && schema === 'off') return null;
  let checker = null;
  const logger = options.logger || console;
  // Adapters can inspect twice: before and after the body is parsed.
  const logged = new WeakMap();
  const target = req => {
    const raw = String(req.originalUrl || req.url || '').split('?').slice(1).join('?');
    // Compiled on first use, after the middleware has loaded aiwaf-wasm.
    if (!checker) {
      checker = compileRisks(manifest);
      if (strict && strict.exempt.length && checker.strict_exempt !== true) {
        // An older engine would check the exempt paths too: better none at all.
        const { strict_inputs: _unchecked, ...plain } = manifest;
        checker = compileRisks(plain);
        try {
          logger.warn?.('AIWAF: AIWAF_STRICT_INPUTS_EXEMPT needs aiwaf-wasm 0.2.13 or newer, so strict inputs aren\'t checked rather than checked on exempt paths. Run: npm install aiwaf-wasm@latest');
        } catch (_) { /* Logging must not decide the outcome. */ }
      } else if (strict && schema !== 'off' && checker.strict !== true) {
        try {
          logger.warn?.('AIWAF: strict inputs need aiwaf-wasm 0.2.12 or newer, so they aren\'t checked. Run: npm install aiwaf-wasm@latest');
        } catch (_) { /* Logging must not decide the outcome. */ }
      }
    }
    // An app of its own under a prefix has a manifest without it.
    const [own, whole] = routePaths(req);
    return [checker.routed?.(whole) ? whole : own, raw || req.query];
  };
  // body: one that no parser has read yet, which the caller read.
  const observe = (req, body = req.body) => {
    if (mode === 'off') return null;
    let events;
    try {
      const [path, query] = target(req);
      events = inspectRisks(checker, path, query, requestBody(req, sentAs(req, body)));
    } catch (_) {
      // A failing check must not break the request. Other protections still apply.
      return null;
    }
    if (!events.length) return null;
    const seen = logged.get(req) || new Set();
    logged.set(req, seen);
    for (const event of events) {
      const key = JSON.stringify(event);
      if (seen.has(key)) continue;
      seen.add(key);
      try {
        logger.warn?.({ event: 'aiwaf.injection_risk', mode, method: String(req.method || ''), ...event });
      } catch (_) { /* Logging must not decide the outcome. */ }
    }
    return mode === 'block' ? { rule: events[0].rule, status: 403, mode: 'block' } : null;
  };
  if (schema !== 'off') {
    /**
     * The general check's finding (or null), after the route's saved inputs review it: enforce
     * blocks a typed input of another type and drops findings the schema clears; monitor logs.
     */
    const decide = (req, finding, run) => {
      let result;
      try {
        result = run();
      } catch (_) {
        return finding;
      }
      if (!result) return finding;
      const { action, route } = result;
      const detail = action === 'mismatch' ? { input: result.input, type: result.type }
        : action === 'unexpected' ? { input: result.input } : { rule: result.rule };
      const event = { event: 'aiwaf.route_schema', mode: schema, method: String(req.method || ''), route, action, ...detail };
      try { logger.warn?.(event); } catch (_) { /* Logging must not decide the outcome. */ }
      if (schema !== 'enforce') return finding;
      if (action === 'mismatch') return { rule: 'schema_type_mismatch', status: 403, mode: 'block' };
      return action === 'unexpected' ? { rule: 'schema_unexpected_input', status: 403, mode: 'block' } : null;
    };
    observe.review = (req, finding, maxBytes, body = req.body) => decide(req, finding, () => {
      const [path, query] = target(req);
      const found = finding && finding.status === 403 ? finding.rule : null;
      return reviewRequest(checker, path, query, requestBody(req, sentAs(req, body)), maxBytes, found, String(req.method || ''));
    });
    /** A finding from the URL path, reviewed against the route's parameters. */
    observe.reviewPath = (req, finding, maxBytes) => (finding.status !== 403 ? finding : decide(req, finding, () => {
      const [path] = target(req);
      return JSON.parse(checker.review_path(path, maxBytes, finding.rule));
    }));
  }
  return observe;
}

function inputFromSource(source) {
  const text = String(source || '');
  let match = /^@\w+ (.+)$/.exec(text);
  if (match) return match[1];
  match = /\('(.+?)'\)$/.exec(text);
  if (match) return match[1];
  match = /(?:\.|^request )(?:body|params|payload|query)\.([^.]+)$/.exec(text);
  return match ? match[1] : '';
}

const trimRoute = path => (path.length > 1 ? path.replace(/\/+$/, '') : path);

function mountMatchesRoute(mountPrefix, routePath) {
  const route = trimRoute(String(routePath || '/').split('?')[0]) || '/';
  const mount = trimRoute(String(mountPrefix || ''));
  if (!mount || mount === '/') return true;
  const mountSegs = mount.split('/').filter(Boolean);
  const routeSegs = route.split('/').filter(Boolean);
  if (routeSegs.length < mountSegs.length) return false;
  for (let i = 0; i < mountSegs.length; i += 1) {
    if (mountSegs[i].startsWith(':')) continue;
    if (mountSegs[i] !== routeSegs[i]) return false;
  }
  return true;
}

function applySharedEntry(routes, path, entry) {
  mergeInto(routes, path, entry);
  const route = routes[path];
  route._input_shared = [...new Set([...(route._input_shared || []), ...Object.keys(entry.inputs || {})])].sort();
  const methods = (route.methods || []).map(method => String(method).toUpperCase());
  if (!methods.length || (!Object.keys(entry.inputs || {}).length && !Object.keys(entry.locations || {}).length)) return;
  route._input_methods = route._input_methods || {};
  route._input_types = route._input_types || {};
  route._input_locations = route._input_locations || {};
  route._input_unlocated = route._input_unlocated || {};
  for (const method of methods) {
    const names = new Set([...(route._input_methods[method] || []), ...Object.keys(entry.inputs || {})]);
    route._input_methods[method] = [...names].sort();
    const types = (route._input_types[method] = route._input_types[method] || {});
    for (const [name, kind] of Object.entries(entry.inputs || {})) inputSchema.merge(types, name, kind);
    const where = (route._input_locations[method] = route._input_locations[method] || {});
    for (const [location, located] of Object.entries(entry.locations || {})) {
      where[location] = where[location] || {};
      for (const [name, kind] of Object.entries(located)) inputSchema.merge(where[location], name, kind);
    }
    route._input_unlocated[method] = [...new Set([...(route._input_unlocated[method] || []), ...(entry.unlocated || [])])].sort();
  }
}

function fileRoute(filename) {
  const file = String(filename).replace(/\\/g, '/');
  let match = /(?:^|\/)pages(\/api\/.*?)(?:\/index)?\.[cm]?[jt]sx?$/.exec(file);
  if (match) return match[1].replace(/\[\.{3}([^\]]+)\]/g, ':$1*').replace(/\[([^\]]+)\]/g, ':$1');
  match = /(?:^|\/)app(\/.*?)\/route\.[cm]?[jt]sx?$/.exec(file);
  return match ? match[1].replace(/\[\.{3}([^\]]+)\]/g, ':$1*').replace(/\[([^\]]+)\]/g, ':$1') : '';
}

function routesFor(finding, routes) {
  const entry = String(finding.function || '').split(' -> ')[0];
  const paths = Object.keys(routes);
  const sourceFile = finding.entry_file || finding.file;
  if (sourceFile) {
    const resolved = require('path').resolve(sourceFile);
    const linked = paths.filter(route => routes[route].source_file === resolved);
    if (linked.length) return linked;
  }
  const fromSource = (/^\S+ (\/\S*)$/.exec(entry) || [])[1] || fileRoute(finding.entry_file || finding.file);
  if (fromSource) {
    const wanted = trimRoute(fromSource);
    const exact = paths.filter(path => trimRoute(path) === wanted);
    if (exact.length) return exact;
    // A router mounted under a prefix. Only trust this when one route fits.
    const mounted = paths.filter(path => trimRoute(path).endsWith(wanted));
    if (mounted.length === 1) return mounted;
    if (entry.includes(' ')) return [];
  }
  // A class method (UsersController.index, as AdonisJS and Nest name views) matches its own view.
  if (/^[A-Za-z_$][\w$]*\.[A-Za-z_$][\w$]*$/.test(entry)) {
    const exact = paths.filter(path => String(routes[path]?.view || '').replace(/^bound /, '') === entry
      || (routes[path]?.views || []).includes(entry));
    if (exact.length) return exact;
  }
  // JavaScript views are bare function names, so a name used twice can't be trusted.
  const name = entry.split('.').pop();
  const named = paths.filter(path => {
    const view = String(routes[path]?.view || '').replace(/^bound /, '');
    // The route's view is its last handler; the others it records by name, with their methods.
    return (view && view.split('.').pop() === name) || Object.hasOwn(routes[path]?.handler_methods || {}, name);
  });
  return named.length === 1 ? named : [];
}

/**
 * Replaces saved risks in a manifest with this report's findings, and counts the results. sources,
 * from inputSources.sourcesFromEnvironment, adds declared, OpenAPI and recorded inputs.
 */
function applyReport(report, manifest, sources = {}) {
  const routes = manifest && manifest.routes;
  if (!routes || typeof routes !== 'object' || Array.isArray(routes)) throw new Error('The manifest has no routes');
  for (const entry of Object.values(routes)) {
    if (entry && typeof entry === 'object') {
      delete entry.injection_risks;
      delete entry.inputs;
      delete entry.inputs_complete;
      delete entry.inputs_incomplete;
      delete entry.inputs_by_method;
      delete entry.inputs_nested;
      delete entry.inputs_types_by_method;
      delete entry.inputs_types_by_location;
    }
  }
  let linked = 0;
  let unlinked = 0;
  const collected = new Map();
  for (const finding of report.findings || []) {
    const matches = routesFor(finding, routes);
    if (matches.length) linked += 1;
    else unlinked += 1;
    for (const path of matches) {
      const risk = { sink: String(finding.sink), input: inputFromSource(finding.source), confidence: String(finding.confidence) };
      if (!collected.has(path)) collected.set(path, new Map());
      collected.get(path).set(`${risk.sink}\0${risk.input}`, risk);
    }
  }
  for (const [path, risks] of collected) {
    routes[path].injection_risks = [...risks.keys()].sort().map(key => risks.get(key));
  }
  // What each route reads, with types. A route whose handlers weren't all found gets none.
  const read = new Set();
  // Names the source defines once: a handler a factory makes for several routes, as
  // makeExport(format) for each format, shares its name across them, so it links to each.
  const defined = {};
  for (const definition of report.definitions || []) defined[definition.function] = (defined[definition.function] || 0) + 1;
  const linkedTo = item => {
    const linked = routesFor(item, routes);
    const name = String(item.function || '');
    if (linked.length || defined[name] !== 1 || name.includes('.') || name.includes(' ')) return linked;
    return Object.keys(routes).filter(path => {
      const view = String((routes[path] && routes[path].view) || '').replace(/^bound /, '');
      return view && view === name;
    });
  };
  // A request hook's reads (fastify.addHook('preHandler', ...)) are every route's: the app
  // doesn't say which routes a hook's scope holds, so each route allows its names, with their
  // types. Its own handler still has to be read for the route to count as audited.
  for (const entry of (report.inputs || []).filter(item => item && item.hook)) {
    for (const path of Object.keys(routes)) {
      if (!routes[path] || typeof routes[path] !== 'object') continue;
      applySharedEntry(routes, path, entry);
    }
  }
  // Express mounted middleware (app.use('/api', fn) / router.use(fn)): apply its reads to every
  // route it covers, and mark covered routes incomplete when a mounted middleware can't be read.
  const hasLiveMounted = Object.values(routes).some(entry => entry && typeof entry === 'object' && Array.isArray(entry.mounted_middleware));
  const resolvedMounted = new WeakMap();
  const markResolved = (route, index) => {
    let set = resolvedMounted.get(route);
    if (!set) {
      set = new Set();
      resolvedMounted.set(route, set);
    }
    set.add(index);
  };
  const mountedEntries = (report.inputs || []).filter(item => item && !item.hook && item.use_mounts !== undefined);
  for (const entry of mountedEntries) {
    const entryName = !String(entry.function || '').includes(' ') ? String(entry.function || '').split('.').pop() : '';
    const isSubRouterRoot = Array.isArray(entry.use_mounts) && entry.use_mounts.length === 1 && entry.use_mounts[0] === ''
      && /^(?:router|subRouter)\./i.test(String(entry.function || ''));
    for (const [path, route] of Object.entries(routes)) {
      if (!route || typeof route !== 'object') continue;
      if (hasLiveMounted) {
        const list = route.mounted_middleware || [];
        let matchedAny = false;
        list.forEach((mw, index) => {
          const hashMatch = Boolean(mw.hash && entry._sourceHash && mw.hash === entry._sourceHash);
          const nameMatch = Boolean(mw.name && entryName && mw.name === entryName);
          if (!hashMatch && !nameMatch) return;
          markResolved(route, index);
          matchedAny = true;
        });
        if (matchedAny) applySharedEntry(routes, path, entry);
      } else if (!isSubRouterRoot) {
        const matches = entry.use_mounts === null || entry.use_mounts.some(mount => mountMatchesRoute(mount, path));
        if (matches) applySharedEntry(routes, path, entry);
      }
    }
  }
  if (hasLiveMounted) {
    const byHash = new Map();
    const byName = new Map();
    for (const entry of (report.inputs || []).filter(item => item && !item.hook)) {
      if (entry._sourceHash) {
        const list = byHash.get(entry._sourceHash) || [];
        list.push(entry);
        byHash.set(entry._sourceHash, list);
      }
      const fn = String(entry.function || '');
      if (fn && !fn.includes(' ')) {
        const short = fn.split('.').pop();
        const list = byName.get(short) || [];
        list.push(entry);
        byName.set(short, list);
      }
    }
    const defCounts = new Map();
    for (const def of report.definitions || []) {
      const fn = String((def && def.function) || '');
      if (fn) defCounts.set(fn.split('.').pop(), (defCounts.get(fn.split('.').pop()) || 0) + 1);
    }
    for (const [path, route] of Object.entries(routes)) {
      if (!route || typeof route !== 'object' || !Array.isArray(route.mounted_middleware)) continue;
      const done = resolvedMounted.get(route) || new Set();
      route.mounted_middleware.forEach((mw, index) => {
        if (done.has(index)) return;
        if (mw.declared) {
          applySharedEntry(routes, path, {
            function: mw.name || 'mounted_middleware',
            inputs: mw.declared.inputs || {},
            complete: mw.declared.complete !== false,
            reasons: mw.declared.complete === false ? [] : []
          });
          if (mw.declared.complete === false) {
            route.inputs_complete = false;
            route.inputs_incomplete = [
              ...(route.inputs_incomplete || []),
              { code: 'middleware', detail: `mounted middleware ${mw.name || 'here'} declaration is incomplete` }
            ].slice(0, 20);
          }
          markResolved(route, index);
          return;
        }
        if (mw.framework && Array.isArray(mw.framework.covers) && mw.framework.covers.includes('middleware')) {
          applySharedEntry(routes, path, {
            function: mw.name || 'mounted_middleware',
            inputs: mw.framework.inputs || {},
            locations: mw.framework.locations || undefined,
            complete: !(mw.framework.reasons && mw.framework.reasons.length),
            reasons: mw.framework.reasons || []
          });
          markResolved(route, index);
          return;
        }
        const hashMatches = mw.hash ? (byHash.get(mw.hash) || []) : [];
        if (hashMatches.length === 1) {
          applySharedEntry(routes, path, hashMatches[0]);
          markResolved(route, index);
          return;
        }
        const nameMatches = mw.name ? (byName.get(mw.name) || []) : [];
        if (nameMatches.length === 1) {
          applySharedEntry(routes, path, nameMatches[0]);
          markResolved(route, index);
          return;
        }
        if (mw.name && defCounts.get(mw.name) === 1 && !nameMatches.length) {
          markResolved(route, index);
          return;
        }
        route.inputs_complete = false;
        const detail = `mounted middleware ${mw.name || 'here'} may read the request`;
        const reasons = route.inputs_incomplete || [];
        if (!reasons.some(item => item.code === 'middleware' && item.detail === detail)) {
          reasons.push({ code: 'middleware', detail });
          route.inputs_incomplete = reasons.slice(0, 20);
        }
      });
    }
  }
  for (const entry of (report.inputs || []).filter(item => item && !item.hook && item.use_mounts === undefined)) {
    // The method a handler serves, from its label, as app.get /items; unknown for a named one.
    const labelled = (/^(?:\S+\.)?(get|post|put|patch|delete|head|options) \//i.exec(String(entry.function || '')) || [])[1];
    for (const path of linkedTo(entry)) {
      read.add(path);
      mergeInto(routes, path, entry);
      const route = routes[path];
      // Or, for a handler passed by name, the methods the app routed it for.
      const named = (route.handler_methods || {})[String(entry.function || '').split('.').pop()];
      const branched = Array.isArray(entry.method_reads) && entry.method_reads.length;
      // A handler that branches on the request's method serves the route's methods, each with
      // only the reads its branch can reach.
      const methods = labelled ? [labelled.toUpperCase()] : (named && named.length ? named
        : branched ? (route.methods || []).map(method => String(method).toUpperCase()) : []);
      if (branched && methods.length) {
        route._input_methods = route._input_methods || {};
        route._input_types = route._input_types || {};
        route._input_locations = route._input_locations || {};
        route._input_unlocated = route._input_unlocated || {};
        const sited = new Set(entry.method_reads.map(read => read.name));
        for (const method of methods) {
          const reads = entry.method_reads.filter(read => (!read.only || read.only.includes(method))
            && !(read.except || []).includes(method));
          const names = new Set([...(route._input_methods[method] || []), ...reads.map(read => read.name),
            ...Object.keys(entry.inputs || {}).filter(name => !sited.has(name))]);
          route._input_methods[method] = [...names].sort();
          const types = (route._input_types[method] = route._input_types[method] || {});
          const where = (route._input_locations[method] = route._input_locations[method] || {});
          const unlocated = new Set(route._input_unlocated[method] || []);
          for (const read of reads) {
            inputSchema.merge(types, read.name, read.kind);
            if (read.where) inputSchema.merge((where[read.where] = where[read.where] || {}), read.name, read.kind);
            else unlocated.add(read.name);
          }
          // Names read some other way (a validator, a hook) are every method's, at no known location.
          for (const [name, kind] of Object.entries(entry.inputs || {})) {
            if (sited.has(name)) continue;
            inputSchema.merge(types, name, kind);
            unlocated.add(name);
          }
          route._input_unlocated[method] = [...unlocated].sort();
        }
      } else if (methods.length) {
        route._input_methods = route._input_methods || {};
        route._input_types = route._input_types || {};
        route._input_locations = route._input_locations || {};
        route._input_unlocated = route._input_unlocated || {};
        for (const method of methods) {
          const names = new Set([...(route._input_methods[method] || []), ...Object.keys(entry.inputs || {})]);
          route._input_methods[method] = [...names].sort();
          // This method's own types and locations, kept apart from the other methods' reads.
          const types = (route._input_types[method] = route._input_types[method] || {});
          for (const [name, kind] of Object.entries(entry.inputs || {})) inputSchema.merge(types, name, kind);
          const where = (route._input_locations[method] = route._input_locations[method] || {});
          for (const [location, located] of Object.entries(entry.locations || {})) {
            where[location] = where[location] || {};
            for (const [name, kind] of Object.entries(located)) inputSchema.merge(where[location], name, kind);
          }
          route._input_unlocated[method] = [...new Set([...(route._input_unlocated[method] || []), ...(entry.unlocated || [])])].sort();
        }
      } else {
        route._input_shared = [...new Set([...(route._input_shared || []), ...Object.keys(entry.inputs || {})])].sort();
      }
    }
  }
  // A handler defined in the audited source was read even when it reads nothing itself.
  for (const definition of report.definitions || []) {
    for (const path of linkedTo(definition)) read.add(path);
  }
  // A framework list for a handler the audit didn't read still goes in, as incomplete
  // (finalize skips a route it can't tell was read otherwise).
  for (const [path, entry] of Object.entries(routes)) {
    const framework = entry && typeof entry === 'object' ? entry.declared_inputs : null;
    if (read.has(path) || !framework || typeof framework !== 'object' || framework.standalone) continue;
    entry.inputs_complete = false;
    entry.inputs_incomplete = [{ code: 'unread_view', detail: `the audit didn't read ${entry.view || 'its handler'}` }];
  }
  const completeness = inputSources.finalize(routes, sources || {});
  // A route none of whose handlers the audit read has inputs only from the framework or a
  // declaration: complete as a list, but its risks weren't looked for. So it isn't complete.
  for (const [path, entry] of Object.entries(routes)) {
    if (!entry || typeof entry !== 'object' || read.has(path) || !entry.inputs || entry.inputs_complete !== true) continue;
    entry.inputs_complete = false;
    entry.inputs_incomplete = [{ code: 'unread_view', detail: `the audit didn't read ${entry.view || 'its handler'}` }];
    delete entry.inputs_by_method;
    delete entry.inputs_nested;
    completeness.complete -= 1;
    completeness.incomplete += 1;
    completeness.reasons.unread_view = (completeness.reasons.unread_view || 0) + 1;
  }
  const typed = Object.values(routes).filter(entry => entry && typeof entry === 'object' && entry.inputs).length;
  manifest.injection_audit = {
    generated_at: new Date().toISOString().replace(/\.\d{3}Z$/, 'Z'),
    files_scanned: Number(report.files_scanned || 0),
    linked_findings: linked,
    unlinked_findings: unlinked,
    routes_with_inputs: typed,
    routes_with_complete_inputs: completeness.complete
  };
  if (Object.keys(completeness.reasons).length) {
    manifest.injection_audit.incomplete_input_reasons = Object.fromEntries(Object.entries(completeness.reasons).sort());
  }
  return { routes: collected.size, linked, unlinked, inputs: typed };
}

function updateManifest(report, manifestPath) {
  const manifest = loadManifest(manifestPath);
  if (!manifest) throw new Error(`Manifest not found or unreadable: ${manifestPath}. Generate it first with init.`);
  const counts = applyReport(report, manifest);
  if (typeof computePolicyHash === 'function') manifest.policy_hash = computePolicyHash(manifest);
  writeManifest(manifest, manifestPath);
  return counts;
}

function formatCounts(counts, manifestPath) {
  const saved = `Saved ${counts.linked} possible injection paths to ${counts.routes} routes in ${manifestPath}.`;
  return counts.unlinked
    ? `${saved} ${counts.unlinked} couldn't be tied to a route, so they get no route-specific checks.`
    : saved;
}

module.exports = {
  ignoreCase, routePaths, decodedPath, SINKS,
  applyReport,
  compileRisks,
  createObserver,
  formatCounts,
  inputFromSource,
  inspectRisks,
  reviewRequest,
  ruleFor,
  strictInputs,
  updateManifest,
  withStrict
};
