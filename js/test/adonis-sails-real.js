'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { runInit } = require('../lib/initCommand');
const aiwaf = require('../index');

const SILENT_LOGGER = { warn() {}, info() {}, error() {} };
const BASE_HEADERS = {
  'user-agent': 'Mozilla/5.0 Chrome/130.0',
  accept: 'application/json',
  connection: 'close'
};

let ipCounter = 10;
const nextIp = () => `198.51.100.${++ipCounter}`;

function writeFile(target, content) {
  fs.mkdirSync(path.dirname(target), { recursive: true });
  fs.writeFileSync(target, content);
}

function buildAdapterOptions(mode, manifestPath, dataDir) {
  if (mode === 'regular') {
    return {
      AIWAF_NATIVE_PIPELINE: false,
      AIWAF_PATH_MANIFEST: manifestPath,
      AIWAF_ROUTE_SCHEMA_MODE: 'enforce',
      AIWAF_STRICT_INPUTS: true,
      AIWAF_TRUSTED_PROXIES: ['127.0.0.1'],
      AIWAF_MIDDLEWARES: ['ip_keyword_block'],
      WINDOW_SEC: 60,
      MAX_REQ: 1000,
      FLOOD_REQ: 2000,
      logger: SILENT_LOGGER
    };
  }
  return {
    AIWAF_NATIVE_PIPELINE: {
      dataDir,
      manifestPath,
      routeSchemaMode: 'enforce',
      strictInputs: true,
      profile: {
        enabled: ['ip_keyword_block'],
        rate_max: 1000,
        rate_flood: 2000
      },
      logger: SILENT_LOGGER
    }
  };
}

async function sendCaseRequests(port) {
  const send = async (method, reqPath, headers = {}, body) => {
    const res = await fetch(`http://127.0.0.1:${port}${reqPath}`, {
      method,
      headers: { ...BASE_HEADERS, 'x-forwarded-for': nextIp(), ...headers },
      body
    });
    const text = await res.text();
    return { status: res.status, body: text ? JSON.parse(text) : null };
  };

  return {
    repeatedQuery: await send('GET', '/mounted/search?tag=one&tag=two&page=3'),
    jsonForm: await send('POST', '/mounted/json', { 'content-type': 'application/json' }, JSON.stringify({ name: 'alice', count: 2 })),
    urlForm: await send('POST', '/mounted/form', { 'content-type': 'application/x-www-form-urlencoded' }, 'title=hello+world&qty=4&note=a%26b'),
    undeclaredQuery: await send('GET', '/mounted/search?tag=one&page=3&undeclared=nope'),
    undeclaredJson: await send('POST', '/mounted/json', { 'content-type': 'application/json' }, JSON.stringify({ name: 'alice', count: 2, undeclared: true })),
    undeclaredForm: await send('POST', '/mounted/form', { 'content-type': 'application/x-www-form-urlencoded' }, 'title=hello&qty=4&undeclared=1')
  };
}

function assertModeParity(framework, resultsByMode) {
  const { off, regular, wasm } = resultsByMode;
  for (const mode of ['off', 'regular', 'wasm']) {
    const res = resultsByMode[mode];
    assert.equal(res.repeatedQuery.status, 200, `${framework} ${mode} repeatedQuery status`);
    assert.deepEqual(res.repeatedQuery.body, { path: '/mounted/search', tag: ['one', 'two'], page: 3 }, `${framework} ${mode} repeatedQuery payload`);

    assert.equal(res.jsonForm.status, 200, `${framework} ${mode} jsonForm status`);
    assert.deepEqual(res.jsonForm.body, { path: '/mounted/json', body: { name: 'alice', count: 2 }, queryName: null }, `${framework} ${mode} jsonForm payload`);

    assert.equal(res.urlForm.status, 200, `${framework} ${mode} urlForm status`);
    assert.deepEqual(res.urlForm.body, {
      path: '/mounted/form',
      body: { title: 'hello world', qty: '4', note: 'a&b' },
      queryTitle: null,
      queryNote: null
    }, `${framework} ${mode} urlForm payload`);
  }

  for (const key of ['repeatedQuery', 'jsonForm', 'urlForm']) {
    assert.deepEqual(regular[key], off[key], `${framework} regular matches off for ${key}`);
    assert.deepEqual(wasm[key], off[key], `${framework} wasm matches off for ${key}`);
  }

  assert.equal(off.undeclaredQuery.status, 200, `${framework} off allows undeclaredQuery`);
  assert.equal(off.undeclaredJson.status, 200, `${framework} off allows undeclaredJson`);
  assert.equal(off.undeclaredForm.status, 200, `${framework} off allows undeclaredForm`);

  for (const mode of ['regular', 'wasm']) {
    assert.equal(resultsByMode[mode].undeclaredQuery.status, 403, `${framework} ${mode} blocks undeclaredQuery`);
    assert.deepEqual(resultsByMode[mode].undeclaredQuery.body, { error: 'schema_unexpected_input' });
    assert.equal(resultsByMode[mode].undeclaredJson.status, 403, `${framework} ${mode} blocks undeclaredJson`);
    assert.deepEqual(resultsByMode[mode].undeclaredJson.body, { error: 'schema_unexpected_input' });
    assert.equal(resultsByMode[mode].undeclaredForm.status, 403, `${framework} ${mode} blocks undeclaredForm`);
    assert.deepEqual(resultsByMode[mode].undeclaredForm.body, { error: 'schema_unexpected_input' });
  }
}

async function runAdonis(root) {
  const dir = path.join(root, 'adonis');
  writeFile(path.join(dir, 'package.json'), JSON.stringify({
    name: 'adonis-live-verify',
    private: true,
    type: 'module',
    imports: { '#controllers/*': './app/controllers/*.js' }
  }));
  writeFile(path.join(dir, 'app/controllers/items_controller.js'), `export default class ItemsController {
  async search({ request }) {
    const { tag, page } = request.qs();
    return { path: request.url(), tag, page: page === undefined ? null : Number(page) };
  }
  async jsonForm({ request }) {
    const { name, count } = request.body();
    return { path: request.url(), body: { name, count }, queryName: request.qs().name ?? null };
  }
  async urlForm({ request }) {
    const { title, qty, note } = request.body();
    return {
      path: request.url(),
      body: { title, qty, note },
      queryTitle: request.qs().title ?? null,
      queryNote: request.qs().note ?? null
    };
  }
}
`);
  const routesPath = path.join(dir, 'routes.mjs');
  writeFile(routesPath, `import { RouterFactory } from '@adonisjs/http-server/factories';

export function registerRoutes(router) {
  router.group(() => {
    router.get('/search', '#controllers/items_controller.search');
    router.post('/json', '#controllers/items_controller.jsonForm');
    router.post('/form', '#controllers/items_controller.urlForm');
  }).prefix('/mounted');
}

const router = new RouterFactory().create();
registerRoutes(router);
router.commit();
export default router;
`);

  const manifestPath = path.join(dir, '.aiwaf', 'paths.json');
  const code = await runInit(['--app', routesPath, '--source', dir, '--output', manifestPath], { out() {}, err(msg) { throw new Error(msg); } });
  assert.equal(code, 0, 'adonis aiwaf init exited non-zero');
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  assert.equal(manifest.framework, 'adonis');
  assert.ok(manifest.policy_hash, 'adonis policy_hash generated');
  for (const route of ['/mounted/search', '/mounted/json', '/mounted/form']) {
    assert.equal(manifest.routes[route]?.inputs_complete, true, `adonis ${route} should have complete inputs`);
  }

  const [{ AppFactory }, { ServerFactory }, { BodyParserMiddlewareFactory }, { registerRoutes }] = await Promise.all([
    import('@adonisjs/application/factories'),
    import('@adonisjs/http-server/factories'),
    import('@adonisjs/bodyparser/factories'),
    import(pathToFileURL(routesPath).href)
  ]);

  const importer = specifier => import(
    specifier.startsWith('#controllers/')
      ? pathToFileURL(path.join(dir, 'app/controllers', `${specifier.slice('#controllers/'.length)}.js`)).href
      : specifier
  );

  const results = {};
  for (const mode of ['off', 'regular', 'wasm']) {
    const app = new AppFactory().create(pathToFileURL(`${dir}/`), importer);
    await app.init();
    const server = new ServerFactory().merge({ app, config: { trustProxy: () => true } }).create();
    const bp = new BodyParserMiddlewareFactory().create();
    const middlewares = [() => ({ default: class { async handle(ctx, next) { return bp.handle(ctx, next); } } })];
    let wafHandle = null;
    if (mode !== 'off') {
      wafHandle = aiwaf.adonis(buildAdapterOptions(mode, manifestPath, path.join(dir, `data-${mode}`)));
      if (wafHandle.ready) await wafHandle.ready;
      middlewares.push(() => ({ default: class { async handle(ctx, next) { return wafHandle(ctx, next); } } }));
    }
    server.use(middlewares);
    registerRoutes(server.getRouter());
    await server.boot();
    const httpServer = http.createServer(server.handle.bind(server));
    await new Promise(resolve => httpServer.listen(0, '127.0.0.1', resolve));
    try {
      results[mode] = await sendCaseRequests(httpServer.address().port);
    } finally {
      await new Promise(resolve => httpServer.close(resolve));
      if (wafHandle?.ready) (await wafHandle.ready).close();
    }
  }
  assertModeParity('AdonisJS', results);
}

async function runSails(root) {
  const dir = path.join(root, 'sails');
  writeFile(path.join(dir, 'package.json'), JSON.stringify({ name: 'sails-live-verify', private: true }));
  writeFile(path.join(dir, 'api/controllers/ItemsController.js'), `module.exports = {
  search: async function (req, res) {
    return res.json({ path: req.path, tag: req.query.tag, page: parseInt(req.query.page, 10) });
  },
  jsonForm: async function (req, res) {
    return res.json({ path: req.path, body: { name: req.body.name, count: req.body.count }, queryName: req.query.name ?? null });
  },
  urlForm: async function (req, res) {
    return res.json({
      path: req.path,
      body: { title: req.body.title, qty: req.body.qty, note: req.body.note },
      queryTitle: req.query.title ?? null,
      queryNote: req.query.note ?? null
    });
  }
};
`);
  writeFile(path.join(dir, 'config/routes.js'), `module.exports.routes = {
  'GET /mounted/search': 'ItemsController.search',
  'POST /mounted/json': 'ItemsController.jsonForm',
  'POST /mounted/form': 'ItemsController.urlForm'
};
`);
  const sailsAppPath = path.join(dir, 'app.js');
  writeFile(sailsAppPath, `const { Sails } = require('sails');

module.exports = async () => {
  const app = new Sails();
  await new Promise((resolve, reject) => app.lift({
    appPath: __dirname,
    port: 0,
    environment: 'test',
    log: { level: 'silent' },
    hooks: { grunt: false, views: false, orm: false, sockets: false, pubsub: false, i18n: false, session: false, blueprints: false, security: false }
  }, err => (err ? reject(err) : resolve())));
  return app;
};
`);

  const manifestPath = path.join(dir, '.aiwaf', 'paths.json');
  const code = await runInit(['--app', sailsAppPath, '--source', dir, '--output', manifestPath], { out() {}, err(msg) { throw new Error(msg); } });
  assert.equal(code, 0, 'sails aiwaf init exited non-zero');
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  assert.equal(manifest.framework, 'sails');
  assert.ok(manifest.policy_hash, 'sails policy_hash generated');
  for (const route of ['/mounted/search', '/mounted/json', '/mounted/form']) {
    assert.equal(manifest.routes[route]?.inputs_complete, true, `sails ${route} should have complete inputs`);
  }

  const { Sails } = require('sails');
  const results = {};
  for (const mode of ['off', 'regular', 'wasm']) {
    const app = new Sails();
    const httpMiddleware = { order: ['bodyParser', 'router'] };
    let wafHandle = null;
    if (mode !== 'off') {
      wafHandle = aiwaf.sails(buildAdapterOptions(mode, manifestPath, path.join(dir, `data-${mode}`)));
      if (wafHandle.ready) await wafHandle.ready;
      httpMiddleware.order = ['bodyParser', 'aiwaf', 'router'];
      httpMiddleware.aiwaf = wafHandle;
    }
    await new Promise((resolve, reject) => app.lift({
      appPath: dir,
      port: 0,
      environment: 'test',
      log: { level: 'error' },
      hooks: { grunt: false, views: false, orm: false, sockets: false, pubsub: false, i18n: false, session: false, blueprints: false, security: false },
      http: { trustProxy: true, middleware: httpMiddleware }
    }, err => (err ? reject(err) : resolve())));
    try {
      results[mode] = await sendCaseRequests(app.hooks.http.server.address().port);
    } finally {
      await new Promise(resolve => app.lower(resolve));
      if (wafHandle?.ready) (await wafHandle.ready).close();
    }
  }
  assertModeParity('Sails', results);
}

async function main() {
  const root = fs.mkdtempSync(path.join(__dirname, '../.adonis-sails-live-'));
  try {
    await runAdonis(root);
    await runSails(root);
    console.log('PASS: real AdonisJS and Sails apps preserve paths, repeated query order, JSON/form bodies, and enforce generated schemas across off, regular, and WASM modes.');
  } finally {
    try {
      const db = require('../utils/db');
      if (db.available()) await db.destroy();
    } catch (error) {
      if (error?.code !== 'AIWAF_SQLITE_UNAVAILABLE' && error?.code !== 'MODULE_NOT_FOUND') throw error;
    }
    fs.rmSync(root, { recursive: true, force: true });
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
