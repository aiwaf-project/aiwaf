const fs = require('fs');
const os = require('os');
const path = require('path');
const { loadApp, frameworkOf, resolveAppFile, AppLoadError } = require('../lib/appLoader');

const FIXTURES = path.join(__dirname, 'fixtures', 'init');
const fixture = (...parts) => path.join(FIXTURES, ...parts);

afterEach(() => {
  delete global.aiwafFixtureServer;
  delete global.aiwafFixtureListened;
});

describe('frameworkOf', () => {
  test('tells apps apart by their shape', () => {
    const express = require('express');
    expect(frameworkOf(express())).toBe('express');
    expect(frameworkOf(express.Router())).toBeNull();
    expect(frameworkOf({ getHttpAdapter() {} })).toBe('nest');
    expect(frameworkOf({ printRoutes() {}, register() {} })).toBe('fastify');
    expect(frameworkOf({ table() {}, route() {} })).toBe('hapi');
    expect(frameworkOf({ middleware: [], callback() {} })).toBe('koa');
    expect(frameworkOf({})).toBeNull();
    expect(frameworkOf(null)).toBeNull();
    expect(frameworkOf('app')).toBeNull();
  });
});

describe('resolveAppFile', () => {
  test('uses the file given, a folder in it, package.json main, then a usual name', () => {
    expect(resolveAppFile('app.js', fixture('express'))).toBe(fixture('express', 'app.js'));
    expect(resolveAppFile('express', FIXTURES)).toBe(fixture('express', 'app.js'));
    expect(resolveAppFile(null, fixture('main'))).toBe(fixture('main', 'lib', 'start.js'));
    expect(resolveAppFile(null, fixture('fastify'))).toBe(fixture('fastify', 'app.js'));
  });

  test('says so when there is no app file', () => {
    const empty = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-noapp-'));
    try {
      fs.writeFileSync(path.join(empty, 'package.json'), '{"main": "missing.js"}');
      expect(() => resolveAppFile(null, empty)).toThrow(/No app file found.*--app/);
      expect(() => resolveAppFile('nope.js', empty)).toThrow(AppLoadError);
    } finally {
      fs.rmSync(empty, { recursive: true, force: true });
    }
  });
});

describe('loadApp', () => {
  test('loads an exported app without letting it bind a port', async () => {
    const loaded = await loadApp({ app: fixture('express', 'app.js') });
    expect(loaded.framework).toBe('express');
    expect(loaded.file).toBe(fixture('express', 'app.js'));
    expect(global.aiwafFixtureServer.listening).toBe(false);
    expect(global.aiwafFixtureListened).toBeUndefined();
    // listen() works normally again afterwards.
    const net = require('net');
    const server = net.createServer();
    await new Promise(resolve => server.listen(0, resolve));
    expect(server.listening).toBe(true);
    await new Promise(resolve => server.close(resolve));
  });

  test('finds an app that only calls app.listen(), including after a delay', async () => {
    expect((await loadApp({ app: fixture('express', 'noexport.js') })).framework).toBe('express');
    const late = await loadApp({ app: fixture('express', 'late.js'), waitMs: 2000 });
    expect(late.framework).toBe('express');
  });

  test('calls a factory export, and reads a named export', async () => {
    const built = await loadApp({ app: fixture('express', 'factory.js'), exportName: 'createApp' });
    expect(built.framework).toBe('express');
    expect(built.exportName).toBe('createApp');
    const named = await loadApp({ app: fixture('main', 'lib', 'start.js') });
    expect(named.framework).toBe('express');
  });

  // ES modules load through the real CLI in initCommand.test.js: Jest's transform rewrites import().
  test('readies a Fastify app', async () => {
    const fastify = await loadApp({ app: fixture('fastify', 'app.js') });
    expect(fastify.framework).toBe('fastify');
    expect(fastify.app.printRoutes({ commonPrefix: false })).toContain('/account/profile');
    await fastify.app.close();
  });

  test('finds a Fastify, Hapi or Koa app that starts serving without exporting itself', async () => {
    const fastify = await loadApp({ app: fixture('noexport', 'fastify.js') });
    expect(fastify.framework).toBe('fastify');
    expect(fastify.app.printRoutes({ commonPrefix: false })).toContain('/orders');
    expect(fastify.app.server.listening).toBe(false);
    const hapi = await loadApp({ app: fixture('noexport', 'hapi.js') });
    expect(hapi.framework).toBe('hapi');
    expect(hapi.app.table().map(route => route.path).sort()).toEqual(['/items', '/items/{id}']);
    expect(hapi.app.listener.listening).toBe(false);
    const koa = await loadApp({ app: fixture('noexport', 'koa.js') });
    expect(koa.framework).toBe('koa');
    expect(koa.app.middleware[0].router.stack.map(layer => layer.path)).toEqual(['/items/:id', '/items']);
    // http.createServer(app.callback()): the app serving, not the one made after it.
    const callback = await loadApp({ app: fixture('noexport', 'koa-callback.js') });
    expect(callback.app.middleware[0].router.stack[0].path).toBe('/served');
    // An instance made but never started is still the app, once the wait is over.
    const unstarted = await loadApp({ app: fixture('noexport', 'fastify-unstarted.js'), waitMs: 50 });
    expect(unstarted.app.printRoutes({ commonPrefix: false })).toContain('/later');
    await Promise.all([fastify.app.close(), unstarted.app.close()]);
  });

  test('an exported app comes before one only created, and --export doesn\'t fall back', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-created-'));
    try {
      const file = path.join(dir, 'app.js');
      fs.writeFileSync(file, `const Koa = require(${JSON.stringify(require.resolve('koa'))});
const express = require(${JSON.stringify(require.resolve('express'))});
new Koa();
module.exports = { app: express(), notApp: 1 };
`);
      expect((await loadApp({ app: file, waitMs: 0 })).framework).toBe('express');
      await expect(loadApp({ app: file, exportName: 'notApp', waitMs: 0 })).rejects.toThrow(/its export notApp isn't/);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  test('explains what went wrong', async () => {
    await expect(loadApp({ app: fixture('express', 'notapp.js'), waitMs: 0 })).rejects.toThrow(/exports no Express, Fastify, Hapi, Koa, Nest or Sails app, and neither starts nor creates one/);
    await expect(loadApp({ app: fixture('express', 'notapp.js'), exportName: 'app', waitMs: 0 })).rejects.toThrow(/its export app isn't/);
    await expect(loadApp({ app: fixture('express', 'broken.js') })).rejects.toThrow(/Couldn't load .*database unreachable/);
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-ts-'));
    try {
      fs.writeFileSync(path.join(dir, 'app.ts'), 'throw new Error("no TypeScript loader");\n');
      await expect(loadApp({ app: path.join(dir, 'app.ts') })).rejects.toThrow(/no TypeScript loader\. If Node can't run this TypeScript, compile it/);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('captureFastifyRoutes', () => {
  test('wraps the app\'s Fastify so each instance records its routes from the start, and undoes it', () => {
    const { captureFastifyRoutes, ROUTES } = require('../lib/appLoader');
    const resolved = require.resolve('fastify', { paths: [fixture('fastify')] });
    const hooks = [];
    const original = function fakeFastify() { return { addHook: (name, fn) => hooks.push([name, fn]) }; };
    original.extra = 'kept';
    const cache = { [resolved]: { exports: original } };
    const restore = captureFastifyRoutes(fixture('fastify', 'app.js'), cache, () => original);
    const wrapped = cache[resolved].exports;
    expect(wrapped).not.toBe(original);
    expect([wrapped.default, wrapped.fastify, wrapped.extra]).toEqual([wrapped, wrapped, 'kept']);
    const instance = wrapped();
    expect(hooks.map(([name]) => name)).toEqual(['onRoute']);
    // Fastify calls the hook with the route's plugin scope as this; it's recorded as the owner.
    const scope = { name: 'plugin scope' };
    hooks[0][1].call(scope, { url: '/x', method: 'GET' });
    expect(instance[ROUTES]).toMatchObject([{ url: '/x', method: 'GET' }]);
    expect(instance[ROUTES][0][require('../lib/appLoader').OWNER]).toBe(scope);
    // An instance without hooks still loads.
    const bare = function bareFastify() { return {}; };
    captureFastifyRoutes(fixture('fastify', 'app.js'), { [resolved]: { exports: bare } }, () => bare)();
    restore();
    expect(cache[resolved].exports).toBe(original);
  });

  test('leaves things alone when Fastify isn\'t there or isn\'t a factory', () => {
    const { captureFastifyRoutes } = require('../lib/appLoader');
    const outside = path.join(os.tmpdir(), 'no-such-app', 'app.js');
    expect(() => captureFastifyRoutes(outside)()).not.toThrow();
    const resolved = require.resolve('fastify', { paths: [fixture('fastify')] });
    expect(() => captureFastifyRoutes(fixture('fastify', 'app.js'), {}, () => { throw new Error('broken'); })()).not.toThrow();
    const cache = { [resolved]: { exports: {} } };
    captureFastifyRoutes(fixture('fastify', 'app.js'), cache, () => ({}))();
    expect(cache[resolved].exports).toEqual({});
  });
});

describe('captureAppInstances', () => {
  test('records each Hapi server and Koa app made, marks Koa handlers with their app, and undoes it', () => {
    const { captureAppInstances } = require('../lib/appLoader');
    const at = fixture('noexport', 'koa.js');
    const hapiFile = require.resolve('@hapi/hapi', { paths: [fixture('noexport')] });
    const koaFile = require.resolve('koa', { paths: [fixture('noexport')] });
    const server = function server(options) { return { options, table() {}, route() {} }; };
    const hapi = { server, Server: server, version: '21' };
    class Koa {
      constructor() { this.middleware = []; }
      callback() { return () => {}; }
      static get default() { return this; }
    }
    Koa.HttpError = Error;
    const cache = { [hapiFile]: { exports: hapi }, [koaFile]: { exports: Koa } };
    const load = file => cache[file].exports;
    const made = [];
    const restore = captureAppInstances(at, app => made.push(app), cache, load);
    const Hapi = cache[hapiFile].exports;
    const WrappedKoa = cache[koaFile].exports;
    expect(Hapi.server).toBe(Hapi.Server);
    expect(Hapi.version).toBe('21');
    const first = Hapi.server({ port: 1 });
    const second = new Hapi.Server({ port: 2 });
    class MyApp extends WrappedKoa {}
    const app = new WrappedKoa();
    const sub = new MyApp();
    expect([WrappedKoa.default, WrappedKoa.HttpError, app instanceof Koa, sub instanceof MyApp]).toEqual([WrappedKoa, Error, true, true]);
    expect(made).toEqual([first, second, app, sub]);
    expect(app.callback()[Symbol.for('aiwaf.init.koaApp')]).toBe(app);
    restore();
    expect(cache[hapiFile].exports).toBe(hapi);
    expect(cache[koaFile].exports).toBe(Koa);
  });

  test('leaves things alone when neither framework is there', () => {
    const { captureAppInstances } = require('../lib/appLoader');
    expect(() => captureAppInstances(path.join(os.tmpdir(), 'no-such-app', 'app.js'), () => {})()).not.toThrow();
  });
});

test('keepListenStub leaves listen() recording after the app loads', async () => {
  const net = require('net');
  const original = net.Server.prototype.listen;
  const fs = require('fs');
  const os = require('os');
  const path = require('path');
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-late-listen-'));
  const file = path.join(directory, 'app.js');
  fs.writeFileSync(file, `const express = require(${JSON.stringify(require.resolve('express'))}); module.exports = express();`);
  try {
    await loadApp({ app: file, waitMs: 0, keepListenStub: true });
    expect(net.Server.prototype.listen).not.toBe(original);
    const server = require('http').createServer();
    server.listen(0);
    expect(server.listening).toBe(false);
    require('../lib/appLoader').restoreListen();
    expect(net.Server.prototype.listen).toBe(original);
    require('../lib/appLoader').restoreListen();
  } finally {
    net.Server.prototype.listen = original;
    fs.rmSync(directory, { recursive: true, force: true });
  }
});

