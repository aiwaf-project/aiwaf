'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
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
      trustedProxies: ['127.0.0.1'],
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
  const postOkStatus = framework === 'NestJS' ? 201 : 200;
  for (const mode of ['off', 'regular', 'wasm']) {
    const res = resultsByMode[mode];
    assert.equal(res.repeatedQuery.status, 200, `${framework} ${mode} repeatedQuery status`);
    assert.deepEqual(res.repeatedQuery.body, { path: '/mounted/search', tag: ['one', 'two'], page: 3 }, `${framework} ${mode} repeatedQuery payload`);

    assert.equal(res.jsonForm.status, postOkStatus, `${framework} ${mode} jsonForm status`);
    assert.deepEqual(res.jsonForm.body, { path: '/mounted/json', body: { name: 'alice', count: 2 }, queryName: null }, `${framework} ${mode} jsonForm payload`);

    assert.equal(res.urlForm.status, postOkStatus, `${framework} ${mode} urlForm status`);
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
  assert.equal(off.undeclaredJson.status, postOkStatus, `${framework} off allows undeclaredJson`);
  assert.equal(off.undeclaredForm.status, postOkStatus, `${framework} off allows undeclaredForm`);

  for (const mode of ['regular', 'wasm']) {
    assert.equal(resultsByMode[mode].undeclaredQuery.status, 403, `${framework} ${mode} blocks undeclaredQuery`);
    assert.equal(resultsByMode[mode].undeclaredQuery.body?.error, 'schema_unexpected_input', `${framework} ${mode} undeclaredQuery body=${JSON.stringify(resultsByMode[mode].undeclaredQuery.body)}`);
    assert.equal(resultsByMode[mode].undeclaredJson.status, 403, `${framework} ${mode} blocks undeclaredJson`);
    assert.equal(resultsByMode[mode].undeclaredJson.body?.error, 'schema_unexpected_input', `${framework} ${mode} undeclaredJson body=${JSON.stringify(resultsByMode[mode].undeclaredJson.body)}`);
    assert.equal(resultsByMode[mode].undeclaredForm.status, 403, `${framework} ${mode} blocks undeclaredForm`);
    assert.equal(resultsByMode[mode].undeclaredForm.body?.error, 'schema_unexpected_input', `${framework} ${mode} undeclaredForm body=${JSON.stringify(resultsByMode[mode].undeclaredForm.body)}`);
  }
}

async function runKoa(root) {
  const dir = path.join(root, 'koa');
  const appPath = path.join(dir, 'app.js');
  writeFile(appPath, `const Koa = require(${JSON.stringify(require.resolve('koa'))});
const bodyParser = require(${JSON.stringify(require.resolve('koa-bodyparser'))});

async function search(ctx) {
  ctx.body = { path: ctx.path, tag: ctx.query.tag, page: parseInt(ctx.query.page, 10) };
}
async function jsonForm(ctx) {
  ctx.body = { path: ctx.path, body: { name: ctx.request.body.name, count: ctx.request.body.count }, queryName: ctx.query.name ?? null };
}
async function urlForm(ctx) {
  ctx.body = {
    path: ctx.path,
    body: { title: ctx.request.body.title, qty: ctx.request.body.qty, note: ctx.request.body.note },
    queryTitle: ctx.query.title ?? null,
    queryNote: ctx.query.note ?? null
  };
}

function createKoaApp(wafMiddleware = null) {
  const app = new Koa({ proxy: true });
  app.use(bodyParser());
  if (wafMiddleware) app.use(wafMiddleware);
  const routes = async (ctx, next) => {
    const layer = routes.router.stack.find(entry => entry.path === ctx.path && entry.methods.includes(ctx.method));
    if (layer) return layer.stack[0](ctx, next);
    return next();
  };
  routes.router = {
    stack: [
      { path: '/mounted/search', methods: ['HEAD', 'GET'], stack: [search] },
      { path: '/mounted/json', methods: ['POST'], stack: [jsonForm] },
      { path: '/mounted/form', methods: ['POST'], stack: [urlForm] }
    ]
  };
  app.use(routes);
  return app;
}

const exported = createKoaApp();
exported.createKoaApp = createKoaApp;
module.exports = exported;
`);

  const manifestPath = path.join(dir, '.aiwaf', 'paths.json');
  const code = await runInit(['--app', appPath, '--source', dir, '--output', manifestPath], { out() {}, err(msg) { throw new Error(msg); } });
  assert.equal(code, 0, 'koa aiwaf init exited non-zero');
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  assert.equal(manifest.framework, 'koa');
  for (const route of ['/mounted/search', '/mounted/json', '/mounted/form']) {
    assert.equal(manifest.routes[route]?.inputs_complete, true, `koa ${route} should have complete inputs`);
  }

  const { createKoaApp } = require(appPath);
  const results = {};
  for (const mode of ['off', 'regular', 'wasm']) {
    let wafMiddleware = null;
    if (mode !== 'off') {
      wafMiddleware = aiwaf.koa(buildAdapterOptions(mode, manifestPath, path.join(dir, `data-${mode}`)));
      if (wafMiddleware.ready) await wafMiddleware.ready;
    }
    const app = createKoaApp(wafMiddleware);
    const server = app.listen(0, '127.0.0.1');
    await new Promise(resolve => server.once('listening', resolve));
    try {
      results[mode] = await sendCaseRequests(server.address().port);
    } finally {
      await new Promise(resolve => server.close(resolve));
      if (wafMiddleware?.ready) (await wafMiddleware.ready).close();
    }
  }
  assertModeParity('Koa', results);
}

async function runHapi(root) {
  const dir = path.join(root, 'hapi');
  const appPath = path.join(dir, 'app.js');
  writeFile(appPath, `const Hapi = require(${JSON.stringify(require.resolve('@hapi/hapi'))});

async function buildHapiServer() {
  const server = Hapi.server({ host: '127.0.0.1', port: 0 });
  await server.register({
    plugin: {
      name: 'mounted-items',
      register: async scoped => {
        scoped.route({
          method: 'GET',
          path: '/search',
          handler: request => ({
            path: request.path,
            tag: request.query.tag,
            page: parseInt(request.query.page, 10)
          })
        });
        scoped.route({
          method: 'POST',
          path: '/json',
          handler: request => ({
            path: request.path,
            body: { name: request.payload.name, count: request.payload.count },
            queryName: request.query.name ?? null
          })
        });
        scoped.route({
          method: 'POST',
          path: '/form',
          handler: request => ({
            path: request.path,
            body: { title: request.payload.title, qty: request.payload.qty, note: request.payload.note },
            queryTitle: request.query.title ?? null,
            queryNote: request.query.note ?? null
          })
        });
      }
    },
    routes: { prefix: '/mounted' }
  });
  return server;
}

module.exports = buildHapiServer;
`);

  const manifestPath = path.join(dir, '.aiwaf', 'paths.json');
  const code = await runInit(['--framework', 'hapi', '--app', appPath, '--source', dir, '--output', manifestPath], { out() {}, err(msg) { throw new Error(msg); } });
  assert.equal(code, 0, 'hapi aiwaf init exited non-zero');
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  assert.equal(manifest.framework, 'hapi');
  for (const route of ['/mounted/search', '/mounted/json', '/mounted/form']) {
    assert.equal(manifest.routes[route]?.inputs_complete, true, `hapi ${route} should have complete inputs`);
  }

  const buildHapiServer = require(appPath);
  const results = {};
  for (const mode of ['off', 'regular', 'wasm']) {
    const server = await buildHapiServer();
    if (mode !== 'off') {
      await server.register({ plugin: aiwaf.hapi, options: buildAdapterOptions(mode, manifestPath, path.join(dir, `data-${mode}`)) });
    }
    await server.start();
    try {
      results[mode] = await sendCaseRequests(server.info.port);
    } finally {
      await server.stop();
    }
  }
  assertModeParity('Hapi', results);
}

async function runNest(root) {
  const dir = path.join(root, 'nest');
  const appPath = path.join(dir, 'app.js');
  writeFile(appPath, `require(${JSON.stringify(require.resolve('reflect-metadata'))});
const { NestFactory } = require(${JSON.stringify(require.resolve('@nestjs/core'))});
const { Controller, Get, Module, Post, Req } = require(${JSON.stringify(require.resolve('@nestjs/common'))});
const aiwaf = require(${JSON.stringify(path.resolve(__dirname, '../index.js'))});

class MountedController {
  search(req) {
    return { path: req.path, tag: req.query.tag, page: parseInt(req.query.page, 10) };
  }
  jsonForm(req) {
    return { path: req.path, body: { name: req.body.name, count: req.body.count }, queryName: req.query.name ?? null };
  }
  urlForm(req) {
    return {
      path: req.path,
      body: { title: req.body.title, qty: req.body.qty, note: req.body.note },
      queryTitle: req.query.title ?? null,
      queryNote: req.query.note ?? null
    };
  }
}
for (const [name, verb, routePath] of [['search', Get('search')], ['jsonForm', Post('json')], ['urlForm', Post('form')]]) {
  verb(MountedController.prototype, name, Object.getOwnPropertyDescriptor(MountedController.prototype, name));
  Req()(MountedController.prototype, name, 0);
}
Controller('mounted')(MountedController);

async function createNestApp(wafOptions = null) {
  const MiddlewareClass = wafOptions ? aiwaf.nest(wafOptions) : null;
  class AppModule {
    configure(consumer) {
      if (MiddlewareClass) consumer.apply(MiddlewareClass).forRoutes(MountedController);
    }
  }
  Module({ controllers: [MountedController] })(AppModule);
  const app = await NestFactory.create(AppModule, { logger: false });
  app.getHttpAdapter().getInstance().set('trust proxy', true);
  await app.init();
  return { app, MiddlewareClass };
}

module.exports = async () => {
  const { app } = await createNestApp(null);
  return app;
};
module.exports.createNestApp = createNestApp;
`);

  const manifestPath = path.join(dir, '.aiwaf', 'paths.json');
  const code = await runInit(['--framework', 'nest', '--app', appPath, '--source', dir, '--output', manifestPath], { out() {}, err(msg) { throw new Error(msg); } });
  assert.equal(code, 0, 'nest aiwaf init exited non-zero');
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  assert.equal(manifest.framework, 'nest');
  for (const route of ['/mounted/search', '/mounted/json', '/mounted/form']) {
    assert.equal(manifest.routes[route]?.inputs_complete, true, `nest ${route} should have complete inputs`);
  }

  const { createNestApp } = require(appPath);
  const results = {};
  for (const mode of ['off', 'regular', 'wasm']) {
    const wafOptions = mode === 'off' ? null : buildAdapterOptions(mode, manifestPath, path.join(dir, `data-${mode}`));
    const { app, MiddlewareClass } = await createNestApp(wafOptions);
    if (MiddlewareClass?.ready) await MiddlewareClass.ready;
    await app.listen(0, '127.0.0.1');
    try {
      results[mode] = await sendCaseRequests(app.getHttpServer().address().port);
    } finally {
      await app.close();
      if (MiddlewareClass?.ready) (await MiddlewareClass.ready).close();
    }
  }
  assertModeParity('NestJS', results);
}

async function main() {
  const root = fs.mkdtempSync(path.join(__dirname, '../.koa-hapi-nest-live-'));
  try {
    await runKoa(root);
    await runHapi(root);
    await runNest(root);
    console.log('PASS: real Koa, Hapi, and Nest apps preserve paths, repeated query order, JSON/form bodies, and enforce generated schemas across off, regular, and WASM modes.');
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
