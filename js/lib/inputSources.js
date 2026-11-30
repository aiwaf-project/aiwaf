'use strict';

// Where a route's inputs come from besides reading its code, and how they're combined. init reads
// each handler's code for what it reads (see inputSchema.js); this completes what that can't see,
// then decides each route's inputs_complete:
//
// 0. What the framework knows at runtime: Fastify and Hapi route schemas, Nest DTOs (see
//    frameworkInputs.js), saved on the route as declared_inputs while the manifest is built.
// 1. Declarations: aiwaf.inputs({ q: 'text', page: 'int' })(handler), or .aiwaf/inputs.json.
// 2. An OpenAPI spec (AIWAF_OPENAPI_SPEC).
// 3. Inputs recorded while tests or staging traffic ran (see inputRecorder.js). These only add
//    names, and a name the code read that the analysis didn't find makes the route incomplete.
//
// A declaration or a closed OpenAPI operation is authoritative: the route is complete with what it
// lists plus anything the code was seen reading. The same rules as Python's input_sources.

const fs = require('fs');
const path = require('path');
const { merge } = require('./inputSchema');

const KINDS = new Set(['int', 'float', 'bool', 'uuid', 'text']);
const MARK = Symbol.for('aiwaf.inputs');
const WHOLE = '*';
const MAX_REASONS = 20;

function kindOf(value) {
  if (value === Number) return 'float';
  if (value === Boolean) return 'bool';
  if (value === String) return 'text';
  const name = String(value || '').trim().toLowerCase();
  if (KINDS.has(name)) return name;
  if (name === 'integer' || name === 'bigint') return 'int';
  if (name === 'number') return 'float';
  if (name === 'boolean') return 'bool';
  return 'text';
}

/**
 * Declare a handler's query and body inputs, for when reading its code can't find them all:
 * app.get('/search', aiwaf.inputs({ q: 'text', page: 'int' })(handler)). Types are int, float,
 * bool, uuid or text (or Number, Boolean, String). complete: false only adds the names. Or pass
 * the schema the handler validates with (zod, Joi, or a DTO class): aiwaf.inputs(Search)(handler);
 * one that allows names it doesn't list only adds them.
 */
function inputs(fields = {}, options = {}) {
  const framework = require('./frameworkInputs');
  let declared;
  if (framework.isSchema(fields)) {
    // A zod or Joi schema, or a DTO class: its names, complete unless it allows others.
    const reasons = [];
    const found = framework.fieldsOf(fields, 'declared', reasons) || {};
    declared = { inputs: found, complete: options.complete === undefined ? reasons.length === 0 : options.complete !== false };
  } else {
    declared = {
      inputs: Object.fromEntries(Object.entries(fields).map(([name, kind]) => [name, kindOf(kind)])),
      complete: options.complete !== false
    };
  }
  return handler => {
    if (typeof handler === 'function') handler[MARK] = declared;
    return handler;
  };
}

/** The aiwaf.inputs declaration on any of a route's handlers, or null. */
function declaredOn(...handlers) {
  for (const handler of handlers.flat()) {
    const declared = handler && handler[MARK];
    if (declared) return { inputs: { ...declared.inputs }, complete: declared.complete };
  }
  return null;
}

const PARAMETER = /^(?:<[^>]+>|\{[^}]+\}|:[A-Za-z_]\w*\??|\*\w*|\[[^\]]+\])$/;

const PATH_PARAMETER = /<(?:[^:>]+:)?([^>]+)>|\{([^}:]+)(?::[^}]*)?\}|:([A-Za-z_]\w*)\??|\[(?:\.\.\.)?([^\]]+)\]/g;

/** The parameter names in a route, as id in /a/<int:id>, /a/{id}, /a/:id or /a/[id]. */
function pathParameters(route) {
  return [...String(route).matchAll(PATH_PARAMETER)].map(match => match.slice(1).find(Boolean));
}

/** A route template with every parameter written {}, so /a/:id, /a/{id} and /a/<int:id> match. */
function canonical(route) {
  const parts = String(route || '').split('?')[0].trim().split('/').filter(Boolean);
  return `/${parts.map(part => (PARAMETER.test(part) ? '{}' : part)).join('/')}`;
}

function openapiKind(schema) {
  let kind = schema && schema.type;
  if (Array.isArray(kind)) {
    const kinds = kind.filter(item => item !== 'null');
    kind = kinds.length === 1 ? kinds[0] : null;
  }
  if (kind === 'integer') return 'int';
  if (kind === 'number') return 'float';
  if (kind === 'boolean') return 'bool';
  if (kind === 'string' && schema.format === 'uuid') return 'uuid';
  if (kind === 'array' && schema.items && typeof schema.items === 'object') return openapiKind(schema.items);
  return 'text';
}

const reason = (code, detail) => ({ code, detail });
const OPENAPI_METHODS = new Set(['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'HEAD', 'OPTIONS']);

/** Each operation's query and body inputs in an OpenAPI 3 spec, by canonical path and method. */
function openapiInputs(spec) {
  const resolve = (node, depth = 0) => {
    while (node && typeof node === 'object' && node.$ref !== undefined && depth < 16) {
      const ref = String(node.$ref);
      if (!ref.startsWith('#/')) return null;
      let target = spec;
      for (const part of ref.slice(2).split('/')) {
        target = target && typeof target === 'object' ? target[part.replace(/~1/g, '/').replace(/~0/g, '~')] : undefined;
      }
      node = target;
      depth += 1;
    }
    return node && typeof node === 'object' ? node : null;
  };
  const properties = (input, reasons, flags = {}, depth = 0) => {
    const schema = resolve(input);
    if (!schema || depth > 8) {
      reasons.push(reason('external_class', "the body schema can't be resolved"));
      return {};
    }
    const found = {};
    const combined = ['allOf', 'oneOf', 'anyOf'].filter(key => Array.isArray(schema[key]));
    for (const key of combined) for (const part of schema[key]) Object.assign(found, properties(part, reasons, flags, depth + 1));
    if (combined.length && !schema.properties) return found;
    if ((schema.type || 'object') !== 'object') {
      reasons.push(reason('container_whole', "the body isn't an object with named properties"));
      return found;
    }
    if (schema.additionalProperties !== false) {
      if (schema.additionalProperties === true) flags.explicitOpen = true;
      reasons.push(reason('container_whole', "the body schema allows properties it doesn't name"));
    }
    for (const [name, value] of Object.entries(schema.properties || {})) found[name] = openapiKind(resolve(value) || {});
    return found;
  };
  const result = {};
  for (const [route, rawItem] of Object.entries(spec.paths || {})) {
    const item = resolve(rawItem) || {};
    const common = item.parameters || [];
    for (const [method, operation] of Object.entries(item)) {
      if (!OPENAPI_METHODS.has(method.toUpperCase()) || !operation || typeof operation !== 'object') continue;
      const found = {};
      const reasons = [];
      const flags = { explicitOpen: false };
      for (const rawParameter of [...common, ...(operation.parameters || [])]) {
        const parameter = resolve(rawParameter);
        if (!parameter) {
          reasons.push(reason('external_class', "a parameter reference can't be resolved"));
          continue;
        }
        if (parameter.in !== 'query') continue;
        const schema = resolve(parameter.schema) || {};
        if (schema.type === 'object' && parameter.explode !== false && !schema.properties) {
          reasons.push(reason('container_whole', `query parameter ${parameter.name} is a free-form object`));
          continue;
        }
        found[String(parameter.name)] = openapiKind(schema);
      }
      // Keep the query-only contract non-enumerably so implicit HEAD can inherit GET's query inputs
      // without changing the shape of parsed OpenAPI entries.
      const query = { inputs: { ...found }, complete: reasons.length === 0, reasons: [...reasons] };
      const body = resolve(operation.requestBody);
      for (const [media, content] of Object.entries((body && body.content) || {})) {
        const type = media.split(';')[0].trim();
        if (['application/json', 'application/x-www-form-urlencoded', 'multipart/form-data'].includes(type) || type.endsWith('+json')) {
          for (const [name, kind] of Object.entries(properties((content || {}).schema, reasons, flags))) merge(found, name, kind);
        } else {
          reasons.push(reason('raw_body', `the body is ${media}`));
        }
      }
      const key = canonical(route);
      result[key] = result[key] || {};
      const entry = { inputs: found, complete: reasons.length === 0, reasons };
      Object.defineProperty(entry, 'query', { value: query, enumerable: false });
      Object.defineProperty(entry, 'explicitOpen', { value: flags.explicitOpen, enumerable: false });
      result[key][method.toUpperCase()] = entry;
    }
  }
  return result;
}

/** An OpenAPI spec from a JSON file, or YAML when the yaml package is installed. */
function loadSpec(file) {
  const text = fs.readFileSync(file, 'utf8');
  let loaded;
  if (/\.ya?ml$/i.test(file)) {
    let yaml;
    try {
      yaml = require('yaml');
    } catch (_error) {
      throw new Error(`${file} is YAML; install the yaml package, or give a JSON spec`);
    }
    loaded = yaml.parse(text);
  } else {
    loaded = JSON.parse(text);
  }
  if (!loaded || typeof loaded !== 'object' || !loaded.paths) throw new Error(`${file} isn't an OpenAPI spec: it has no paths`);
  return loaded;
}

class ConfiguredSourceError extends Error {
  constructor(message) {
    super(message);
    this.name = 'ConfiguredSourceError';
    this.configured = true;
  }
}

/** Recorded reads (see inputRecorder.js), by canonical route to { name: type }; * is a whole read. */
function loadObservations(file, options = {}) {
  const found = {};
  let nonEmpty = 0;
  let validJson = 0;
  for (const line of fs.readFileSync(file, 'utf8').split(/\r?\n/)) {
    if (!line.trim()) continue;
    nonEmpty += 1;
    let item;
    try {
      item = JSON.parse(line);
    } catch (_error) {
      continue;
    }
    validJson += 1;
    if (!item || typeof item !== 'object' || Array.isArray(item) || !item.route || !item.key) continue;
    const route = canonical(item.route);
    found[route] = found[route] || {};
    const key = String(item.key);
    if (key === WHOLE) found[route][WHOLE] = WHOLE;
    else merge(found[route], key, kindOf(item.type || 'text'));
  }
  if (options.strict && nonEmpty > 0 && validJson === 0) {
    throw new Error(`${file} isn't valid JSONL`);
  }
  return found;
}

const DECLARATION_TYPES = new Set([
  'int', 'integer', 'long', 'bigint', 'float', 'number', 'double', 'decimal',
  'bool', 'boolean', 'uuid', 'text', 'string'
]);
const DECLARATION_ROUTE_KEYS = new Set(['inputs', 'complete']);
const isPlainObject = value => Boolean(value && typeof value === 'object' && !Array.isArray(value));
function declarationError(message) {
  const error = new Error(message);
  error.declarationValidation = true;
  return error;
}

/** .aiwaf/inputs.json: { "/route": { "inputs": {...}, "complete": true } }, optionally under "routes". */
function loadDeclarations(file) {
  const loaded = JSON.parse(fs.readFileSync(file, 'utf8'));
  if (!isPlainObject(loaded)) {
    throw declarationError(`${file} must be a JSON object`);
  }
  const hasRoutesKey = Object.prototype.hasOwnProperty.call(loaded, 'routes');
  if (hasRoutesKey) {
    for (const topKey of Object.keys(loaded)) {
      if (topKey !== 'routes') {
        throw declarationError(`${file} has unknown top-level key "${topKey}" (expected: routes)`);
      }
    }
  }
  const routes = hasRoutesKey ? loaded.routes : loaded;
  if (!isPlainObject(routes)) {
    throw declarationError(`${file} "routes" must be a JSON object`);
  }
  const declared = {};
  for (const [route, spec] of Object.entries(routes)) {
    if (!String(route || '').trim()) {
      throw declarationError(`${file} contains an empty route key`);
    }
    if (!isPlainObject(spec)) {
      throw declarationError(`${file} route "${route}" must be a JSON object`);
    }
    for (const key of Object.keys(spec)) {
      if (!DECLARATION_ROUTE_KEYS.has(key)) {
        throw declarationError(`${file} route "${route}" has unknown key "${key}" (expected: inputs, complete)`);
      }
    }
    if (Object.prototype.hasOwnProperty.call(spec, 'complete') && typeof spec.complete !== 'boolean') {
      throw declarationError(`${file} route "${route}" field "complete" must be a boolean`);
    }
    const rawInputs = Object.prototype.hasOwnProperty.call(spec, 'inputs') ? spec.inputs : {};
    if (!isPlainObject(rawInputs)) {
      throw declarationError(`${file} route "${route}" field "inputs" must be a JSON object`);
    }
    const normalized = {};
    for (const [name, kind] of Object.entries(rawInputs)) {
      if (!String(name || '').trim()) {
        throw declarationError(`${file} route "${route}" contains an empty input field name`);
      }
      if (typeof kind !== 'string' || !DECLARATION_TYPES.has(kind.trim().toLowerCase())) {
        throw declarationError(`${file} route "${route}" input "${name}" has invalid type ${JSON.stringify(kind)}`);
      }
      normalized[name] = kindOf(kind);
    }
    declared[canonical(route)] = {
      inputs: normalized,
      complete: spec.complete !== false
    };
  }
  return declared;
}

/** Combine every source into each route's inputs, inputs_complete and inputs_incomplete. */
function finalize(routes, sources = {}) {
  const counts = { complete: 0, incomplete: 0, declared: 0, openapi: 0, observed: 0, reasons: {} };
  for (const [route, data] of Object.entries(routes)) {
    if (!data || typeof data !== 'object' || Array.isArray(data)) continue;
    const framework = data.declared_inputs;
    const declaration = data.input_declaration;
    // Which method reads what: the code reading's and the framework's, per method. Names from
    // anywhere else are shared by every method.
    const claims = {};
    for (const source of [data._input_methods, data.declared_methods]) {
      for (const [method, names] of Object.entries(source || {})) {
        claims[method.toUpperCase()] = new Set([...(claims[method.toUpperCase()] || []), ...names]);
      }
    }
    // Which methods the framework declares each name for, and which methods' code reads it: a
    // framework type only holds over the code's reading of the methods it declares it for.
    const declaredFor = {};
    for (const [method, names] of Object.entries(data.declared_methods || {})) {
      for (const name of names) (declaredFor[name] = declaredFor[name] || new Set()).add(method.toUpperCase());
    }
    const codeFor = {};
    for (const [method, names] of Object.entries(data._input_methods || {})) {
      for (const name of names) (codeFor[name] = codeFor[name] || new Set()).add(method.toUpperCase());
    }
    const allMethods = (data.methods || []).map(method => String(method).toUpperCase());
    for (const name of data._input_shared || []) codeFor[name] = new Set(allMethods.length ? allMethods : ['*']);
    const typeHolds = name => {
      if (!(name in (data.inputs || {}))) return true; // The code doesn't read it: nothing to weaken.
      const declared = declaredFor[name];
      const reads = codeFor[name];
      if (!declared) return allMethods.length <= 1; // One method: the framework's is the only reading.
      return Boolean(reads) && [...reads].every(method => declared.has(method));
    };
    const shared = new Set(data._input_shared || []);
    const nested = data._nested || {};
    const flat = new Set(data._flat || []);
    const declaredTypes = data.declared_types || {};
    const declaredLocations = data.declared_locations || null;
    // What each method's own code reads, by type and by location, and the names it reads where
    // the location isn't known.
    const codeTypes = data._input_types || {};
    const codeLocations = data._input_locations || {};
    const codeUnlocated = data._input_unlocated || {};
    for (const key of ['declared_inputs', 'input_declaration', 'declared_methods', 'declared_types', 'declared_locations', '_input_methods',
      '_input_shared', '_nested', '_flat', '_input_types', '_input_locations', '_input_unlocated']) delete data[key];
    let read = 'inputs_complete' in data;
    const found = { ...(data.inputs || {}) };
    let reasons = [...(data.inputs_incomplete || [])];
    if (framework && typeof framework === 'object') {
      const covered = new Set(framework.covers || []);
      reasons = reasons.filter(item => !covered.has(item.code)).concat(framework.reasons || []);
      const frameworkNested = framework.nested || {};
      for (const [name, kind] of Object.entries(framework.inputs || {})) {
        // A type the framework validates (a schema's integer, a pipe's int) holds whatever the
        // handler's own read says: the value reaching it has been checked, or coerced, already.
        if (kind && kind !== 'text' && typeHolds(name)) found[name] = kind;
        else merge(found, name, kind);
        if (!Object.keys(frameworkNested).some(path => path.split('.')[0].replace(/\[\]$/, '') === name)) flat.add(name);
      }
      // The framework validates these objects' keys (a closed schema), so they stand even where
      // reading the code found only the whole field.
      for (const [name, keys] of Object.entries(frameworkNested)) {
        nested[name] = [...new Set([...(nested[name] || []), ...keys])];
        flat.delete(name.split('.')[0].replace(/\[\]$/, ''));
      }
      read = read || Boolean(framework.standalone);
    }
    const key = canonical(route);
    let authoritative = false;
    let declaredOpen = false;
    for (const declared of [declaration, (sources.declarations || {})[key]]) {
      if (!declared || typeof declared !== 'object') continue;
      for (const [name, kind] of Object.entries(declared.inputs || {})) {
        found[name] = kind;
        shared.add(name);
        flat.add(name);
      }
      if (declared.complete === false) {
        declaredOpen = true;
      } else {
        authoritative = true;
        declaredOpen = false;
      }
      read = true;
      counts.declared += 1;
    }
    const operations = (sources.openapi || {})[key];
    const implicit = new Set((data.implicit_methods || []).map(method => String(method).toUpperCase()));
    // Each method's OpenAPI types, which weaken that method's code types like any other reading.
    const openapiTypes = {};
    if (operations) {
      const methods = (data.methods && data.methods.length ? data.methods : Object.keys(operations))
        .map(method => String(method).toUpperCase());
      const resolved = [];
      let matchedAny = false;
      for (const method of methods) {
        let operation = operations[method];
        if (operation) {
          matchedAny = true;
        } else if (method === 'HEAD' && implicit.has('HEAD') && operations.GET) {
          operation = operations.GET.query || operations.GET;
          matchedAny = true;
        } else if (method === 'OPTIONS' && implicit.has('OPTIONS')) {
          // Framework-generated OPTIONS accepts no query or body contract of its own.
          resolved.push({ complete: true });
          continue;
        }
        if (!operation) continue;
        resolved.push(operation);
        for (const [name, kind] of Object.entries(operation.inputs || {})) {
          merge(found, name, kind);
          merge((openapiTypes[method] = openapiTypes[method] || {}), name, kind);
          claims[method] = new Set([...(claims[method] || []), name]);
        }
        for (const item of operation.reasons || []) {
          if (!reasons.some(existing => existing.code === item.code && existing.detail === item.detail)) reasons.push(item);
        }
      }
      if (matchedAny && resolved.length === methods.length) {
        if (resolved.every(operation => operation.complete)) {
          authoritative = true;
          declaredOpen = false;
        } else if (!authoritative && resolved.some(operation => operation.explicitOpen)
            && resolved.every(operation => operation.complete || operation.explicitOpen)) {
          declaredOpen = true;
        }
      }
      read = true;
      counts.openapi += 1;
    }
    if (authoritative) {
      reasons = [];
      declaredOpen = false;
    }
    const seen = (sources.observations || {})[key] || {};
    if (Object.keys(seen).length) counts.observed += 1;
    for (const [name, kind] of Object.entries(seen)) {
      if (name === WHOLE) {
        reasons.push(reason('container_whole', 'the code was seen reading a query or body container whole'));
        continue;
      }
      if (!(name in found) && read) reasons.push(reason('observed', `${name} was read while recording, but the analysis didn't find it`));
      merge(found, name, kind);
      shared.add(name);
      read = true;
    }
    if (!read) continue;
    // A route's own parameters come from the path, not the query or body.
    for (const name of pathParameters(route)) delete found[name];
    data.inputs = found;
    data.inputs_complete = reasons.length === 0;
    if (!data.inputs_complete && declaredOpen) data.inputs_declared_open = true;
    else delete data.inputs_declared_open;
    if (reasons.length) {
      data.inputs_incomplete = reasons.slice(0, MAX_REASONS);
      counts.incomplete += 1;
      for (const item of reasons) counts.reasons[item.code] = (counts.reasons[item.code] || 0) + 1;
    } else {
      delete data.inputs_incomplete;
      counts.complete += 1;
    }
    // Keys inside an input, when every reading of it reads constant keys.
    // A key path's first name, as customer in customer.address or lines in lines[], is the input.
    const topOf = name => name.split('.')[0].replace(/\[\]$/, '');
    const inner = Object.fromEntries(Object.entries(nested).filter(([name]) => topOf(name) in found && !flat.has(topOf(name))));
    if (Object.keys(inner).length && data.inputs_complete) data.inputs_nested = inner;
    else delete data.inputs_nested;
    const methods = byMethod(found, data.methods || [], claims, shared);
    if (methods && data.inputs_complete) data.inputs_by_method = methods;
    else delete data.inputs_by_method;
    // A method's own type for a name, where it isn't the route's (a POST's integer next to a GET's
    // text): engines that read inputs_types_by_method check it for that method alone.
    const ownTypes = {};
    for (const [method, types] of Object.entries(declaredTypes)) {
      for (const [name, kind] of Object.entries(types)) {
        if (kind === 'text' || !(name in found) || found[name] === kind) continue;
        (ownTypes[method] = ownTypes[method] || {})[name] = kind;
      }
    }
    // And a method's type from its own code (a GET's integer page beside a POST's text page),
    // for names only code reads. A declared type for that method is kept instead; a name some
    // reading shares with every method (a hook, a declaration, a recording) isn't split.
    const codeOnly = name => name in found && !shared.has(name);
    for (const [method, types] of Object.entries(codeTypes)) {
      for (const [name, read] of Object.entries(types)) {
        if (!codeOnly(name) || (declaredTypes[method] && name in declaredTypes[method])) continue;
        let kind = read;
        if (openapiTypes[method] && name in openapiTypes[method]) kind = openapiTypes[method][name] === kind ? kind : 'text';
        // The method also takes the name where the framework declares it (a body limit that's
        // text): its type has to fit those values too.
        for (const types of Object.values((declaredLocations || {})[method] || {})) {
          if (name in types && types[name] !== kind) kind = 'text';
        }
        if (kind === 'text' || found[name] === kind) continue;
        (ownTypes[method] = ownTypes[method] || {})[name] = kind;
      }
    }
    for (const [method, types] of Object.entries(openapiTypes)) {
      for (const [name, kind] of Object.entries(types)) {
        if (!codeOnly(name) || (declaredTypes[method] && name in declaredTypes[method])) continue;
        if (codeTypes[method] && name in codeTypes[method]) continue;
        if (kind === 'text' || found[name] === kind) continue;
        (ownTypes[method] = ownTypes[method] || {})[name] = kind;
      }
    }
    if (Object.keys(ownTypes).length) data.inputs_types_by_method = ownTypes;
    else delete data.inputs_types_by_method;
    // A location's type for a name, where it isn't what the method checks otherwise (a query
    // limit that's an integer next to a JSON limit that's text): checked for values sent there.
    const declared = declaredLocations || (framework && framework.locations
      ? Object.fromEntries((data.methods || []).map(method => [String(method).toUpperCase(), framework.locations])) : {});
    // The framework's locations, then each method's code reads at a location the framework
    // doesn't type: only for names only code reads, and never one the method also reads where
    // the location isn't known (req.param), since that read takes any location's value.
    const locations = JSON.parse(JSON.stringify(declared));
    // Where the framework declares a name for a method at a location, that location's type is the
    // framework's: the code's reading never overrides it there, though it still types the other
    // locations (a declared body limit beside a query limit the code reads as an integer). A
    // framework that gives a method's names without their locations decides them for the method.
    const declaresFor = (method, where, name) => {
      const located = declared[method];
      if (located && Object.values(located).some(types => name in types)) return Boolean(located[where] && name in located[where]);
      return Boolean((declaredTypes[method] && name in declaredTypes[method]) || (declaredFor[name] && declaredFor[name].has(method)));
    };
    for (const [method, byWhere] of Object.entries(codeLocations)) {
      const unlocated = new Set(codeUnlocated[method] || []);
      for (const [where, types] of Object.entries(byWhere)) {
        for (const [name, kind] of Object.entries(types)) {
          if (!codeOnly(name) || unlocated.has(name) || declaresFor(method, where, name)) continue;
          const own = ((locations[method] = locations[method] || {})[where] = locations[method][where] || {});
          if (!(name in own)) own[name] = kind;
        }
      }
    }
    const byLocation = {};
    for (const [method, byWhere] of Object.entries(locations)) {
      for (const [where, types] of Object.entries(byWhere)) {
        for (const [name, kind] of Object.entries(types)) {
          const otherwise = (ownTypes[method] && ownTypes[method][name]) || found[name];
          if (!(name in found) || kind === otherwise) continue;
          ((byLocation[method] = byLocation[method] || {})[where] = byLocation[method][where] || {})[name] = kind;
        }
      }
    }
    if (Object.keys(byLocation).length) data.inputs_types_by_location = byLocation;
    else delete data.inputs_types_by_location;
  }
  return counts;
}

/**
 * Each method's names, when the route's complete list is read by different methods' code: a
 * method takes the names its own code reads, and every name no method's code claims. Null when
 * every method reads them all.
 */
function byMethod(found, methods, claims, shared) {
  const all = [...new Set(methods.map(method => String(method).toUpperCase()))].sort();
  if (all.length < 2 || !Object.keys(claims).length) return null;
  const claimed = new Set(Object.values(claims).flatMap(names => [...names]));
  const result = Object.fromEntries(all.map(method => [method, Object.keys(found)
    .filter(name => (claims[method] && claims[method].has(name)) || shared.has(name) || !claimed.has(name)).sort()]));
  return Object.values(result).some(names => names.length < Object.keys(found).length) ? result : null;
}

function resolveSourcePath(explicit, root, defaultParts) {
  if (!explicit) return path.join(root, ...defaultParts);
  if (path.isAbsolute(explicit) || fs.existsSync(explicit)) return explicit;
  const fromRoot = path.join(root, explicit);
  return fs.existsSync(fromRoot) ? fromRoot : explicit;
}

function loadConfigured(label, target, loader) {
  if (!fs.existsSync(target) || !fs.statSync(target).isFile()) {
    throw new ConfiguredSourceError(`${label} could not be loaded: ${target} does not exist`);
  }
  try {
    return loader(target);
  } catch (error) {
    throw new ConfiguredSourceError(`${label} (${target}) could not be loaded: ${error.message || error}`);
  }
}

/**
 * The declaration file, OpenAPI spec and recorded inputs init should read, where present:
 * AIWAF_INPUTS_FILE (default .aiwaf/inputs.json), AIWAF_OPENAPI_SPEC (no default) and
 * AIWAF_OBSERVED_INPUTS (default .aiwaf/observed_inputs.jsonl, which the recorder writes).
 */
function sourcesFromEnvironment(root = '.', env = process.env) {
  let base = root || '.';
  try {
    if (fs.existsSync(base) && fs.statSync(base).isFile()) base = path.dirname(base);
  } catch (_) { /* keep base as given */ }
  const sources = {};
  const declarations = resolveSourcePath(env.AIWAF_INPUTS_FILE, base, ['.aiwaf', 'inputs.json']);
  if (env.AIWAF_INPUTS_FILE) sources.declarations = loadConfigured('AIWAF_INPUTS_FILE', declarations, loadDeclarations);
  else if (fs.existsSync(declarations)) {
    try {
      sources.declarations = loadDeclarations(declarations);
    } catch (error) {
      if (error && error.declarationValidation) {
        throw new ConfiguredSourceError(`AIWAF_INPUTS_FILE (${declarations}) could not be loaded: ${error.message || error}`);
      }
      throw error;
    }
  }
  if (env.AIWAF_OPENAPI_SPEC) {
    const spec = resolveSourcePath(env.AIWAF_OPENAPI_SPEC, base, []);
    sources.openapi = loadConfigured('AIWAF_OPENAPI_SPEC', spec, file => openapiInputs(loadSpec(file)));
  }
  const observed = resolveSourcePath(env.AIWAF_OBSERVED_INPUTS, base, ['.aiwaf', 'observed_inputs.jsonl']);
  if (env.AIWAF_OBSERVED_INPUTS) sources.observations = loadConfigured('AIWAF_OBSERVED_INPUTS', observed, file => loadObservations(file, { strict: true }));
  else if (fs.existsSync(observed)) sources.observations = loadObservations(observed);
  return sources;
}

const NOT_AUDITED = reason('not_audited',
  "init ran without the injection audit (--no-audit, or the scan failed), so the route's risks aren't known; its types are checked, but the list isn't treated as complete");

/**
 * Without the injection audit (--no-audit, or a scan that failed), the framework's and declared
 * inputs still go into the manifest, but never as complete: a complete list with no saved risks
 * tells the engine the route reaches no risky call, which only the audit can say. So the types
 * are checked, and strict inputs and the relaxed SQL rules stay off for these routes.
 */
function finalizeWithoutCode(routes, sources = {}) {
  // A framework list that isn't complete on its own still goes in (finalize skips a route it
  // can't tell was read otherwise).
  for (const data of Object.values(routes || {})) {
    if (!data || typeof data !== 'object' || Array.isArray(data)) continue;
    const framework = data.declared_inputs;
    if (framework && typeof framework === 'object' && !framework.standalone) {
      data.inputs_complete = false;
      data.inputs_incomplete = [NOT_AUDITED];
    }
  }
  const counts = finalize(routes, sources);
  for (const data of Object.values(routes || {})) {
    if (!data || typeof data !== 'object' || Array.isArray(data) || !('inputs' in data)) continue;
    data.inputs_complete = false;
    const reasons = (data.inputs_incomplete || []).filter(item => item.code !== 'not_audited');
    data.inputs_incomplete = [NOT_AUDITED, ...reasons].slice(0, MAX_REASONS);
    delete data.inputs_by_method;
    delete data.inputs_nested;
  }
  return counts;
}

module.exports = {
  ConfiguredSourceError,
  WHOLE,
  finalizeWithoutCode,
  canonical,
  declaredOn,
  finalize,
  inputs,
  kindOf,
  loadDeclarations,
  loadObservations,
  loadSpec,
  openapiInputs,
  pathParameters,
  schemaKind: openapiKind,
  sourcesFromEnvironment
};
