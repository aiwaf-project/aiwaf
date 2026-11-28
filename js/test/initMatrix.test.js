// The init matrix (test/fixtures/init/matrix.json): for each framework, init's contract checked
// one aspect at a time, then the app's normal requests sent through AIWAF with the generated
// manifest installed, route schemas enforced and strict inputs on. They have to pass, and requests
// the contract doesn't allow have to be blocked, so the policy is known to be in force.
const { execFileSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const express = require('express');
const request = require('supertest');
const createNative = require('../lib/nativePipeline');

const FIXTURES = path.join(__dirname, 'fixtures', 'init');
const CLI = path.join(__dirname, '..', 'bin', 'aiwaf.js');
const { cases } = JSON.parse(fs.readFileSync(path.join(FIXTURES, 'matrix.json'), 'utf8'));
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-init-matrix-'));
const handles = [];
afterAll(() => {
  for (const handle of handles) handle.close?.();
  fs.rmSync(dir, { recursive: true, force: true });
});

const manifests = {};
function manifest(name) {
  if (manifests[name]) return manifests[name];
  const spec = cases[name];
  const output = path.join(dir, `${name}.json`);
  const cwd = path.join(FIXTURES, spec.cwd || '.');
  execFileSync(process.execPath, [CLI, 'init', ...spec.args, '--output', output], { cwd, encoding: 'utf8', timeout: 60000 });
  manifests[name] = { file: output, routes: JSON.parse(fs.readFileSync(output, 'utf8')).routes };
  return manifests[name];
}

// Each aspect of a route, as the manifest saves it; an aspect the spec leaves out must be absent.
const ASPECTS = {
  methods: route => route.methods,
  complete: route => route.inputs_complete,
  by_method: route => route.inputs_by_method,
  types_by_method: route => route.inputs_types_by_method,
  types_by_location: route => route.inputs_types_by_location,
  nested: route => route.inputs_nested
};
const rows = [];
for (const [name, spec] of Object.entries(cases)) {
  for (const [route, expected] of Object.entries(spec.routes)) {
    for (const aspect of Object.keys(ASPECTS)) rows.push([name, route, aspect, expected[aspect]]);
    if (expected.inputs) rows.push([name, route, 'inputs', expected.inputs]);
  }
}

describe('init contract', () => {
  test.each(rows)('%s %s: %s', (name, route, aspect, expected) => {
    const found = manifest(name).routes[route];
    expect(found).toBeDefined();
    const value = aspect === 'inputs' ? found.inputs : ASPECTS[aspect](found);
    if (expected === undefined && aspect !== 'methods' && aspect !== 'complete') expect(value).toBeUndefined();
    else expect(value).toEqual(expected);
  }, 60000);
});

describe('live enforcement with the generated manifest', () => {
  let client = 0;
  const send = (app, [method, url, body]) => {
    const pending = request(app)[method.toLowerCase()](url).set('X-Forwarded-For', `198.51.100.${(++client % 250) + 1}`);
    return body === undefined ? pending : pending.send(body);
  };
  test.each(Object.keys(cases).flatMap(name => ['regular', 'native'].map(mode => [name, mode])))('%s %s: normal requests pass, others are blocked', async (name, mode) => {
    const middleware = mode === 'regular' ? require('../lib/wafMiddleware')({
      AIWAF_NATIVE_PIPELINE: false, AIWAF_PATH_MANIFEST: manifest(name).file,
      AIWAF_ROUTE_SCHEMA_MODE: 'enforce', AIWAF_STRICT_INPUTS: true,
      AIWAF_MIDDLEWARES: ['ip_keyword_block'], logger: { warn() {}, info() {}, error() {} }
    }) : await createNative({
      dataDir: fs.mkdtempSync(path.join(dir, `${name}-data-`)), manifestPath: manifest(name).file, routeSchemaMode: 'enforce',
      strictInputs: true, profile: { enabled: ['ip_keyword_block'] }, logger: { warn() {} }
    });
    handles.push(middleware);
    const app = express();
    app.set('trust proxy', true);
    app.use(express.json());
    app.use(middleware);
    app.all('*', (_req, res) => res.json({ ok: true }));
    for (const item of cases[name].allowed) expect([...item.slice(0, 2), (await send(app, item)).status]).toEqual([...item.slice(0, 2), 200]);
    for (const item of cases[name].blocked) expect([...item.slice(0, 2), (await send(app, item)).status]).toEqual([...item.slice(0, 2), 403]);
  }, 60000);
});

// Exercise the original framework handlers as well as the shared policy harness above.
// The normal response proves the request reached the application with both values intact.
describe.each(['regular', 'native'])('Fastify generated policy, %s transport', mode => {
  test('declared body and inferred query retain independent types', async () => {
    const fixture = path.join(FIXTURES, 'fastify-declared-bool/app.js');
    jest.resetModules();
    const app = require(fixture);
    const options = mode === 'regular' ? {
      AIWAF_NATIVE_PIPELINE: false, AIWAF_PATH_MANIFEST: manifest('fastify').file,
      AIWAF_ROUTE_SCHEMA_MODE: 'enforce', AIWAF_STRICT_INPUTS: true, AIWAF_MIDDLEWARES: ['ip_keyword_block']
    } : { AIWAF_NATIVE_PIPELINE: {
      dataDir: fs.mkdtempSync(path.join(dir, 'fastify-live-')), manifestPath: manifest('fastify').file,
      routeSchemaMode: 'enforce', strictInputs: true, profile: { enabled: ['ip_keyword_block'] }
    } };
    await app.register(require('../lib/fastifyPlugin'), options);
    try {
      const good = await app.inject({ method: 'POST', url: '/report?limit=15', payload: { limit: 'weekly' } });
      expect(good.statusCode).toBe(200);
      expect(good.json()).toEqual({ rows: 15, period: 'weekly' });
      const bad = await app.inject({ method: 'POST', url: '/report?limit=many', payload: { limit: 'weekly' } });
      expect(bad.statusCode).toBe(403);
    } finally { await app.close(); }
  });
});
