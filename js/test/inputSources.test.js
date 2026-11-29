const fs = require('fs');
const os = require('os');
const path = require('path');
const express = require('express');
const aiwaf = require('../index');
const sources = require('../lib/inputSources');

const SPEC = {
  openapi: '3.0.3',
  paths: {
    '/items/{id}': {
      parameters: [{ $ref: '#/components/parameters/Verbose' }],
      get: { parameters: [
        { name: 'id', in: 'path', schema: { type: 'integer' } },
        { name: 'page', in: 'query', schema: { type: 'integer' } },
        { name: 'tags', in: 'query', schema: { type: 'array', items: { type: 'string', format: 'uuid' } } }
      ] },
      put: { requestBody: { content: { 'application/json': { schema: { $ref: '#/components/schemas/Item' } } } } },
      summary: 'not an operation'
    },
    '/open': { post: {
      parameters: [{ name: 'filter', in: 'query', schema: { type: 'object' } }, { $ref: '#/missing' }],
      requestBody: { content: {
        'application/json': { schema: { type: 'object', additionalProperties: true, properties: { a: { type: ['number', 'null'] } } } },
        'text/plain': { schema: { type: 'string' } }
      } }
    } },
    '/union': { post: { requestBody: { content: {
      'application/x-www-form-urlencoded': { schema: { oneOf: [{ type: 'object', additionalProperties: false, properties: { x: { type: 'boolean' } } }, { $ref: '#/components/schemas/Item' }] } },
      'application/merge-patch+json': { schema: { type: 'array' } }
    } } } },
    '/broken': { post: { requestBody: { content: { 'application/json': { schema: { $ref: 'other.json#/X' } } } } } }
  },
  components: {
    parameters: { Verbose: { name: 'verbose', in: 'query', schema: { type: 'boolean' } } },
    schemas: { Item: { allOf: [{ type: 'object', additionalProperties: false, properties: { name: { type: 'string' } } }, { additionalProperties: false, properties: { qty: { type: 'integer' } } }] } }
  }
};

const temp = () => fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-inputs-'));

test('kinds and canonical paths', () => {
  expect([Number, Boolean, String, 'integer', 'bigint', 'number', 'boolean', 'uuid', 'other', undefined].map(sources.kindOf))
    .toEqual(['float', 'bool', 'text', 'int', 'int', 'float', 'bool', 'uuid', 'text', 'text']);
  expect(sources.canonical('/posts/:id')).toBe('/posts/{}');
  expect(sources.canonical('posts/<int:id>/')).toBe('/posts/{}');
  expect(sources.canonical('/files/[slug]?x=1')).toBe('/files/{}');
  expect(sources.canonical()).toBe('/');
});

test('aiwaf.inputs declares a handler, read from any handler on an Express route', () => {
  const handler = aiwaf.inputs({ q: 'text', page: Number })((req, res) => res.end());
  expect(sources.declaredOn([handler])).toEqual({ inputs: { q: 'text', page: 'float' }, complete: true });
  expect(aiwaf.inputs({ a: 'int' }, { complete: false })('not a function')).toBe('not a function');
  expect(sources.declaredOn([], null)).toBeNull();
  const app = express();
  app.get('/search', (req, res, next) => next(), handler);
  const { extractExpressRoutes } = require('../lib/pathManifest');
  expect(extractExpressRoutes(app)['/search'].input_declaration).toEqual({ inputs: { q: 'text', page: 'float' }, complete: true });
});

test('OpenAPI operations list query and body inputs', () => {
  const found = sources.openapiInputs(SPEC);
  expect(found['/items/{}'].GET).toEqual({ inputs: { verbose: 'bool', page: 'int', tags: 'uuid' }, complete: true, reasons: [] });
  expect(found['/items/{}'].PUT.inputs).toEqual({ verbose: 'bool', name: 'text', qty: 'int' });
  const opened = found['/open'].POST;
  expect(opened.inputs).toEqual({ a: 'float' });
  expect(opened.reasons.map(item => item.code)).toEqual(['container_whole', 'external_class', 'container_whole', 'raw_body']);
  expect(found['/union'].POST.inputs).toEqual({ x: 'bool', name: 'text', qty: 'int' });
  expect(found['/union'].POST.reasons.map(item => item.code)).toEqual(['container_whole']);
  expect(found['/broken'].POST.reasons[0].code).toBe('external_class');
  expect(sources.openapiInputs({})).toEqual({});
});

test('specs, recordings and declaration files load', () => {
  const folder = temp();
  const spec = path.join(folder, 'openapi.json');
  fs.writeFileSync(spec, JSON.stringify(SPEC));
  expect(sources.loadSpec(spec).paths).toBeTruthy();
  fs.writeFileSync(path.join(folder, 'bad.json'), '{}');
  expect(() => sources.loadSpec(path.join(folder, 'bad.json'))).toThrow(/no paths/);
  fs.writeFileSync(path.join(folder, 'spec.yaml'), 'paths: {}\n');
  let yamlInstalled = true;
  try { require.resolve('yaml'); } catch (_error) { yamlInstalled = false; }
  if (yamlInstalled) expect(sources.loadSpec(path.join(folder, 'spec.yaml'))).toEqual({ paths: {} });
  else expect(() => sources.loadSpec(path.join(folder, 'spec.yaml'))).toThrow(/yaml package/);
  const seen = path.join(folder, 'seen.jsonl');
  fs.writeFileSync(seen, [
    JSON.stringify({ route: '/search/', key: 'q' }), JSON.stringify({ route: '/search', key: '*' }),
    JSON.stringify({ route: '/posts/:id', key: 'page', type: 'int' }), 'not json', JSON.stringify(['x']), JSON.stringify({ route: '/x' })
  ].join('\n'));
  expect(sources.loadObservations(seen)).toEqual({ '/search': { q: 'text', '*': '*' }, '/posts/{}': { page: 'int' } });
  const declared = path.join(folder, 'inputs.json');
  fs.writeFileSync(declared, JSON.stringify({ routes: { '/a/:id': { inputs: { n: 'int' } }, '/b': { complete: false } } }));
  expect(sources.loadDeclarations(declared)).toEqual({ '/a/{}': { inputs: { n: 'int' }, complete: true }, '/b': { inputs: {}, complete: false } });
  for (const invalid of ['[]', 'null', '3', JSON.stringify({ routes: [] }), JSON.stringify({ '/c': 'skipped' }), JSON.stringify({ '/c': { inputs: [] } }), JSON.stringify({ '/c': { inputs: { n: 123 } } }), JSON.stringify({ '/c': { inputs: { n: 'unknown' } } }), JSON.stringify({ '/c': { complete: 'yes' } })]) {
    fs.writeFileSync(declared, invalid);
    expect(() => sources.loadDeclarations(declared)).toThrow();
  }
});

test('finalize combines every source', () => {
  const routes = {
    '/read': { inputs: { q: 'text' }, inputs_complete: true },
    '/decorated': { inputs: { q: 'text' }, inputs_complete: false, inputs_incomplete: [{ code: 'helper', detail: 'x' }],
      input_declaration: { inputs: { q: 'int' }, complete: true } },
    '/filed/:id': { methods: ['GET'] },
    '/spec': { methods: ['GET', 'POST'], inputs: {}, inputs_complete: false, inputs_incomplete: [{ code: 'helper', detail: 'x' }] },
    '/partial': { methods: ['GET', 'POST'] },
    '/seen': { inputs: { q: 'text' }, inputs_complete: true },
    '/whole': { inputs: {}, inputs_complete: true },
    '/only-seen': {},
    '/untouched': { view: 'x' },
    '/odd': 'not an object'
  };
  const counts = sources.finalize(routes, {
    declarations: { '/filed/{}': { inputs: { n: 'int' }, complete: true } },
    openapi: {
      '/spec': { GET: { inputs: { a: 'int' }, complete: true, reasons: [] }, POST: { inputs: { b: 'text' }, complete: true, reasons: [] } },
      '/partial': { GET: { inputs: { a: 'int' }, complete: true, reasons: [] } }
    },
    observations: { '/seen': { q: 'text', extra: 'text' }, '/whole': { '*': '*' }, '/only-seen': { k: 'text' } }
  });
  expect(routes['/decorated']).toEqual({ inputs: { q: 'int' }, inputs_complete: true });
  expect(routes['/filed/:id'].inputs).toEqual({ n: 'int' });
  expect(routes['/spec'].inputs_complete).toBe(true);
  expect(routes['/partial'].inputs).toEqual({ a: 'int' });
  expect(routes['/seen'].inputs_incomplete[0].code).toBe('observed');
  expect(routes['/whole'].inputs_incomplete[0].code).toBe('container_whole');
  expect(routes['/only-seen']).toEqual({ inputs: { k: 'text' }, inputs_complete: true });
  expect(routes['/untouched'].inputs).toBeUndefined();
  expect(counts).toMatchObject({ declared: 2, openapi: 2, observed: 3, reasons: { observed: 1, container_whole: 1 } });
  expect(sources.finalize({ '/x': { methods: [] } }, { openapi: { '/x': { GET: { inputs: {}, complete: true } } } }).complete).toBe(1);
});

test('sources come from the environment', () => {
  const folder = temp();
  expect(sources.sourcesFromEnvironment(folder, {})).toEqual({});
  fs.mkdirSync(path.join(folder, '.aiwaf'));
  fs.writeFileSync(path.join(folder, '.aiwaf', 'inputs.json'), JSON.stringify({ '/a': { inputs: { q: 'text' } } }));
  fs.writeFileSync(path.join(folder, '.aiwaf', 'observed_inputs.jsonl'), JSON.stringify({ route: '/a', key: 'q' }));
  fs.writeFileSync(path.join(folder, 'spec.json'), JSON.stringify(SPEC));
  const found = sources.sourcesFromEnvironment(folder, { AIWAF_OPENAPI_SPEC: path.join(folder, 'spec.json') });
  expect(Object.keys(found).sort()).toEqual(['declarations', 'observations', 'openapi']);
});

test('init applies declarations and reports completeness', () => {
  const folder = temp();
  fs.writeFileSync(path.join(folder, 'app.js'), "app.get('/search', function search(req, res) { return helper(req); });\n");
  const { auditIntoManifest } = require('../lib/pathManifest');
  const manifest = { routes: {
    '/search': { view: 'search', methods: ['GET'], input_declaration: { inputs: { q: 'text' }, complete: true } },
    '/other': { view: 'other', input_declaration: { inputs: {}, complete: true } }
  } };
  const previous = process.cwd();
  process.chdir(folder);
  try {
    auditIntoManifest(manifest, folder);
  } finally {
    process.chdir(previous);
  }
  expect(manifest.routes['/search']).toMatchObject({ inputs: { q: 'text' }, inputs_complete: true });
  expect(manifest.routes['/search'].input_declaration).toBeUndefined();
  // /other's handler isn't in the audited source, so its risks weren't looked for.
  expect(manifest.injection_audit.routes_with_complete_inputs).toBe(1);
  expect(manifest.routes['/other']).toMatchObject({ inputs: {}, inputs_complete: false });
  expect(manifest.routes['/other'].inputs_incomplete.map(item => item.code)).toEqual(['unread_view']);
  const skipped = { routes: { '/x': { input_declaration: {} } } };
  expect(auditIntoManifest(skipped, null)).toBeNull();
  expect(skipped.routes['/x'].input_declaration).toBeUndefined();
});

test('a bad source file is reported, and the audit still runs', () => {
  const folder = temp();
  fs.writeFileSync(path.join(folder, 'app.js'), "app.get('/search', function search(req, res) { return req.query.q; });\n");
  fs.mkdirSync(path.join(folder, '.aiwaf'));
  fs.writeFileSync(path.join(folder, '.aiwaf', 'inputs.json'), 'not json');
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  const previous = process.cwd();
  process.chdir(folder);
  try {
    const manifest = { routes: { '/search': { view: 'search' } } };
    require('../lib/pathManifest').auditIntoManifest(manifest, folder);
    expect(manifest.routes['/search'].inputs_complete).toBe(true);
    expect(warn.mock.calls[0][0]).toMatch(/Declared, OpenAPI or recorded inputs skipped/);
  } finally {
    process.chdir(previous);
    warn.mockRestore();
  }
});

test('path parameters are never query or body inputs', () => {
  expect(sources.pathParameters('/a/<int:id>/{item_id}/{x:int}/:name/:opt?/[page]/[...rest]')).toEqual(['id', 'item_id', 'x', 'name', 'opt', 'page', 'rest']);
  const routes = { '/items/:id': { inputs: { id: 'text', q: 'text' }, inputs_complete: true } };
  sources.finalize(routes);
  expect(routes['/items/:id'].inputs).toEqual({ q: 'text' });
});

test('a type the framework validates holds over an untyped read of the same name', () => {
  const { finalize, finalizeWithoutCode } = require('../lib/inputSources');
  const routes = {
    '/orders': {
      inputs: { sku: 'text', quantity: 'text', note: 'int' }, inputs_complete: true,
      declared_inputs: { inputs: { sku: 'text', quantity: 'int', note: 'text' }, covers: [], reasons: [], standalone: false }
    }
  };
  finalize(routes);
  expect(routes['/orders'].inputs).toEqual({ sku: 'text', quantity: 'int', note: 'text' });
  expect(routes['/orders'].inputs_complete).toBe(true);

  const unread = {
    '/orders': { declared_inputs: { inputs: { quantity: 'int' }, covers: [], reasons: [], standalone: false } },
    '/items': { declared_inputs: { inputs: { id: 'int' }, covers: [], reasons: [], standalone: true } },
    '/plain': {},
    '/bad': null
  };
  finalizeWithoutCode(unread);
  expect(unread['/orders']).toMatchObject({ inputs: { quantity: 'int' }, inputs_complete: false });
  expect(unread['/orders'].inputs_incomplete.map(item => item.code)).toEqual(['not_audited']);
  // Even a list complete on its own isn't complete unaudited: its risks weren't looked for.
  expect(unread['/items']).toMatchObject({ inputs: { id: 'int' }, inputs_complete: false });
  expect(unread['/plain'].inputs).toBeUndefined();
});

test('a framework type holds only for the methods it is declared for', () => {
  const { finalize } = require('../lib/inputSources');
  const framework = { inputs: { ref: 'int' }, covers: [], reasons: [], standalone: false };
  const route = extra => ({
    methods: ['GET', 'POST'], inputs: { ref: 'text' }, inputs_complete: true, declared_inputs: { ...framework }, ...extra
  });
  const routes = {
    // POST's schema types ref; GET's code reads it untyped.
    '/split': route({ declared_methods: { POST: ['ref'] }, _input_methods: { GET: ['ref'], POST: ['ref'] } }),
    // Only POST's code reads it, and POST's schema types it.
    '/same': route({ declared_methods: { POST: ['ref'] }, _input_methods: { POST: ['ref'] } }),
    // No method is known for the framework's names, on a path with two methods.
    '/unknown': route({}),
    // A name the code reads with no method known.
    '/shared': route({ declared_methods: { POST: ['ref'] }, _input_shared: ['ref'] }),
    '/single': { methods: ['POST'], inputs: { ref: 'text' }, inputs_complete: true, declared_inputs: { ...framework } }
  };
  finalize(routes);
  expect(routes['/split'].inputs.ref).toBe('text');
  expect(routes['/same'].inputs.ref).toBe('int');
  expect(routes['/unknown'].inputs.ref).toBe('text');
  expect(routes['/shared'].inputs.ref).toBe('text');
  expect(routes['/single'].inputs.ref).toBe('int');
});

test('a closed nested schema object gives its keys', () => {
  const { finalize } = require('../lib/inputSources');
  const routes = { '/orders': { methods: ['POST'], inputs: { customer: 'text' }, inputs_complete: true, _flat: ['customer'],
    declared_inputs: { inputs: { customer: 'text' }, covers: [], reasons: [], standalone: false, nested: { customer: ['email'] } } } };
  finalize(routes);
  expect(routes['/orders'].inputs_nested).toEqual({ customer: ['email'] });
});

test('OpenAPI imports HEAD and OPTIONS, and respects implicit vs explicit methods', () => {
  const spec = {
    paths: {
      '/auto': {
        get: {
          parameters: [{ name: 'page', in: 'query', schema: { type: 'integer' } }],
          requestBody: { content: { 'application/json': { schema: { type: 'object', additionalProperties: false, properties: { bodyOnly: { type: 'string' } } } } } }
        },
        post: { requestBody: { content: { 'application/json': { schema: { type: 'object', additionalProperties: false, properties: { title: { type: 'string' } } } } } } }
      },
      '/explicit': {
        get: { parameters: [{ name: 'q', in: 'query', schema: { type: 'string' } }] },
        head: { parameters: [{ name: 'probe', in: 'query', schema: { type: 'boolean' } }] },
        options: { parameters: [{ name: 'origin', in: 'query', schema: { type: 'string' } }] }
      },
      '/empty-op': {}
    }
  };
  const parsed = sources.openapiInputs(spec);
  expect(parsed['/explicit'].HEAD).toEqual({ inputs: { probe: 'bool' }, complete: true, reasons: [] });
  expect(parsed['/explicit'].OPTIONS).toEqual({ inputs: { origin: 'text' }, complete: true, reasons: [] });

  const routes = {
    '/auto': { methods: ['GET', 'HEAD', 'OPTIONS', 'POST'], implicit_methods: ['HEAD', 'OPTIONS'], inputs: {}, inputs_complete: false, inputs_incomplete: [{ code: 'fetch_request', detail: 'x' }] },
    '/explicit': { methods: ['GET', 'HEAD', 'OPTIONS'], inputs: {}, inputs_complete: false, inputs_incomplete: [{ code: 'fetch_request', detail: 'x' }] },
    '/missing-explicit': { methods: ['GET', 'HEAD', 'OPTIONS'], implicit_methods: ['HEAD'], inputs: {}, inputs_complete: false, inputs_incomplete: [{ code: 'fetch_request', detail: 'x' }] },
    '/empty-op': { methods: ['GET', 'HEAD', 'OPTIONS'], implicit_methods: ['HEAD', 'OPTIONS'], inputs: {}, inputs_complete: false, inputs_incomplete: [{ code: 'fetch_request', detail: 'x' }] }
  };
  // Reuse /explicit spec entry for /missing-explicit by mapping it in openapi:
  const openapi = { ...parsed, '/missing-explicit': { GET: parsed['/explicit'].GET } };
  sources.finalize(routes, { openapi });

  expect(routes['/auto'].inputs_complete).toBe(true);
  expect(routes['/auto'].inputs).toEqual({ page: 'int', bodyOnly: 'text', title: 'text' });
  expect(routes['/auto'].inputs_by_method).toEqual({
    GET: ['bodyOnly', 'page'],
    HEAD: ['page'],
    OPTIONS: [],
    POST: ['title']
  });

  expect(routes['/explicit'].inputs_complete).toBe(true);
  expect(routes['/explicit'].inputs_by_method).toEqual({
    GET: ['q'],
    HEAD: ['probe'],
    OPTIONS: ['origin']
  });

  expect(routes['/missing-explicit'].inputs_complete).toBe(false);
  expect(routes['/empty-op'].inputs_complete).toBe(false);
});

test('sourcesFromEnvironment resolves relative env overrides against source root and file roots', () => {
  const folder = temp();
  fs.mkdirSync(path.join(folder, '.aiwaf'), { recursive: true });
  fs.writeFileSync(path.join(folder, '.aiwaf', 'custom-inputs.json'), JSON.stringify({ '/a': { inputs: { n: 'int' } } }));
  fs.writeFileSync(path.join(folder, '.aiwaf', 'custom-seen.jsonl'), JSON.stringify({ route: '/a', key: 'n', type: 'int' }));
  fs.writeFileSync(path.join(folder, 'openapi.json'), JSON.stringify(SPEC));
  fs.writeFileSync(path.join(folder, 'app.js'), '');

  const found = sources.sourcesFromEnvironment(path.join(folder, 'app.js'), {
    AIWAF_INPUTS_FILE: path.join('.aiwaf', 'custom-inputs.json'),
    AIWAF_OBSERVED_INPUTS: path.join('.aiwaf', 'custom-seen.jsonl'),
    AIWAF_OPENAPI_SPEC: 'openapi.json'
  });
  expect(Object.keys(found).sort()).toEqual(['declarations', 'observations', 'openapi']);
  expect(found.declarations['/a']).toEqual({ inputs: { n: 'int' }, complete: true });
});

test('explicitly configured policy files fail clearly when missing or malformed while missing defaults are fine', async () => {
  const folder = temp();
  fs.writeFileSync(path.join(folder, 'package.json'), JSON.stringify({ dependencies: { next: '*' } }));
  fs.mkdirSync(path.join(folder, 'app/api/items'), { recursive: true });
  fs.writeFileSync(path.join(folder, 'app/api/items/route.ts'), 'export async function GET(request) { return Response.json({ ok: true }); }\n');
  fs.writeFileSync(path.join(folder, 'bad.json'), '{bad json');
  fs.writeFileSync(path.join(folder, 'bad.jsonl'), 'not json\n');

  const badShapeArray = path.join(folder, 'array.json');
  fs.writeFileSync(badShapeArray, '[]');
  const badShapeRoute = path.join(folder, 'bad-route.json');
  fs.writeFileSync(badShapeRoute, JSON.stringify({ '/api/items': 'invalid' }));
  const badShapeType = path.join(folder, 'bad-type.json');
  fs.writeFileSync(badShapeType, JSON.stringify({ '/api/items': { inputs: { page: 123 } } }));
  const badKeyTypo = path.join(folder, 'typo-inputs.json');
  fs.writeFileSync(badKeyTypo, JSON.stringify({ '/api/items': { complet: false } }));

  const { runInit } = require('../lib/initCommand');
  const output = path.join(folder, 'paths.json');
  const previousManifest = JSON.stringify({ schema_version: '1.0', routes: { '/kept': { methods: ['GET'] } } });

  // Missing optional defaults succeed.
  expect(await runInit(['--source', folder, '--output', output], { out() {}, err() {} })).toBe(0);

  for (const [envVar, value, extraPattern] of [
    ['AIWAF_INPUTS_FILE', path.join(folder, 'missing.json')],
    ['AIWAF_INPUTS_FILE', path.join(folder, 'bad.json')],
    ['AIWAF_INPUTS_FILE', badShapeArray],
    ['AIWAF_INPUTS_FILE', badShapeRoute],
    ['AIWAF_INPUTS_FILE', badShapeType],
    ['AIWAF_INPUTS_FILE', badKeyTypo, /typo-inputs\.json.*\/api\/items.*complet/],
    ['AIWAF_OPENAPI_SPEC', path.join(folder, 'missing-spec.json')],
    ['AIWAF_OPENAPI_SPEC', path.join(folder, 'bad.json')],
    ['AIWAF_OBSERVED_INPUTS', path.join(folder, 'missing.jsonl')],
    ['AIWAF_OBSERVED_INPUTS', path.join(folder, 'bad.jsonl')]
  ]) {
    fs.writeFileSync(output, previousManifest);
    const saved = process.env[envVar];
    process.env[envVar] = value;
    const errors = [];
    try {
      const code = await runInit(['--source', folder, '--output', output], { out() {}, err: msg => errors.push(msg) });
      expect(code).toBe(1);
      expect(errors.join('\n')).toMatch(new RegExp(envVar));
      if (extraPattern) expect(errors.join('\n')).toMatch(extraPattern);
      expect(fs.readFileSync(output, 'utf8')).toBe(previousManifest);
    } finally {
      if (saved === undefined) delete process.env[envVar];
      else process.env[envVar] = saved;
    }
  }

  // Misspelled keys in default .aiwaf/inputs.json also fail fast, while correctly spelled complete: false works.
  fs.mkdirSync(path.join(folder, '.aiwaf'), { recursive: true });
  const defaultInputs = path.join(folder, '.aiwaf', 'inputs.json');
  fs.writeFileSync(defaultInputs, JSON.stringify({ '/api/items': { complet: false } }));
  fs.writeFileSync(output, previousManifest);
  const defaultErrors = [];
  expect(await runInit(['--source', folder, '--output', output], { out() {}, err: msg => defaultErrors.push(msg) })).toBe(1);
  expect(defaultErrors.join('\n')).toMatch(/inputs\.json/);
  expect(defaultErrors.join('\n')).toMatch(/\/api\/items/);
  expect(defaultErrors.join('\n')).toMatch(/complet/);
  expect(fs.readFileSync(output, 'utf8')).toBe(previousManifest);

  fs.writeFileSync(defaultInputs, JSON.stringify({ '/api/items': { inputs: { page: 'int' }, complete: false } }));
  expect(await runInit(['--source', folder, '--output', output], { out() {}, err() {} })).toBe(0);
  const validManifest = JSON.parse(fs.readFileSync(output, 'utf8'));
  expect(validManifest.routes['/api/items'].inputs_complete).toBe(false);
  expect(validManifest.routes['/api/items'].inputs.page).toBe('int');
});

test('OpenAPI open-by-default objects treat omitted and true additionalProperties alike in Express manifest and requests', async () => {
  const request = require('supertest');
  const folder = temp();
  const { runInit } = require('../lib/initCommand');

  const cases = [
    ['omitted', undefined, false, 200],
    ['true', true, false, 200],
    ['false', false, true, 403]
  ];
  for (const [label, extraProp, expectedComplete, expectedStatus] of cases) {
    const caseDir = path.join(folder, label);
    fs.mkdirSync(caseDir, { recursive: true });
    fs.writeFileSync(path.join(caseDir, 'app.js'), [
      `const express = require(${JSON.stringify(require.resolve('express'))});`,
      'const app = express();',
      'app.use(express.json());',
      "app.post('/webhook', (req, res) => res.json({ event: req.body.event }));",
      'module.exports = app;'
    ].join('\n'));
    const schema = { type: 'object', properties: { event: { type: 'string' } } };
    if (extraProp !== undefined) schema.additionalProperties = extraProp;
    const specFile = path.join(caseDir, 'openapi.json');
    fs.writeFileSync(specFile, JSON.stringify({
      openapi: '3.0.3',
      paths: { '/webhook': { post: { requestBody: { content: { 'application/json': { schema } } } } } }
    }));
    const manifestPath = path.join(caseDir, 'paths.json');
    const saved = process.env.AIWAF_OPENAPI_SPEC;
    process.env.AIWAF_OPENAPI_SPEC = specFile;
    try {
      const code = await runInit(['--app', path.join(caseDir, 'app.js'), '--source', caseDir, '--output', manifestPath], { out() {}, err() {} });
      expect(code).toBe(0);
    } finally {
      if (saved === undefined) delete process.env.AIWAF_OPENAPI_SPEC;
      else process.env.AIWAF_OPENAPI_SPEC = saved;
    }
    const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
    expect(manifest.routes['/webhook'].inputs_complete).toBe(expectedComplete);

    const app = express();
    app.set('trust proxy', true);
    app.use(express.json());
    app.use(aiwaf({
      AIWAF_NATIVE_PIPELINE: false,
      AIWAF_PATH_MANIFEST: manifestPath,
      AIWAF_ROUTE_SCHEMA_MODE: 'enforce',
      AIWAF_STRICT_INPUTS: true,
      AIWAF_MIDDLEWARES: ['ip_keyword_block'],
      WINDOW_SEC: 60,
      MAX_REQ: 1000,
      logger: { warn() {}, info() {}, error() {} }
    }));
    app.post('/webhook', (req, res) => res.json({ event: req.body.event, region: req.body.region }));
    const res = await request(app)
      .post('/webhook')
      .set('X-Forwarded-For', `198.51.100.${label.length + 30}`)
      .send({ event: 'invoice.paid', region: 'us-east-1' });
    expect(res.status).toBe(expectedStatus);
  }
  fs.rmSync(folder, { recursive: true, force: true });
});

