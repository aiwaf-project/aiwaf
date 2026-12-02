'use strict';

// Loads a project's app for `aiwaf init`, as Python's init imports module:app, so the manifest
// comes from the routes the app actually registers rather than from a hand-written list.
//
// Loading runs the app's own module code. Servers it starts are stopped from binding a port:
// listen() is recorded instead, which is also how an app that only calls app.listen() without
// exporting anything is found (Fastify, Hapi and Koa ones through the instances their own
// factories made while the app loaded). Its callback still runs, and 'listening' is still
// emitted, with address() giving the port asked for: an app that waits for them (Sails' lift(),
// a factory awaiting app.listen()) gets ready without serving.

const fs = require('fs');
const net = require('net');
const path = require('path');
const { pathToFileURL } = require('url');

const CANDIDATES = [
  'app.js', 'server.js', 'index.js', 'main.js',
  'src/app.js', 'src/server.js', 'src/index.js', 'src/main.js',
  'app.mjs', 'server.mjs', 'index.mjs', 'src/app.mjs', 'src/server.mjs', 'src/index.mjs',
  'app.cjs', 'server.cjs', 'index.cjs',
  'dist/main.js', 'dist/app.js', 'dist/server.js', 'dist/index.js'
];

class AppLoadError extends Error {
  constructor(message) {
    super(message);
    this.name = 'AppLoadError';
  }
}

/** The framework an object is the app of, or null. */
function frameworkOf(value) {
  if (!value || (typeof value !== 'object' && typeof value !== 'function')) return null;
  if (typeof value.getHttpAdapter === 'function') return 'nest';
  if (typeof value === 'function' && typeof value.use === 'function' && typeof value.handle === 'function'
    && typeof value.listen === 'function') return 'express';
  if (typeof value.printRoutes === 'function' && typeof value.register === 'function') return 'fastify';
  if (typeof value.table === 'function' && typeof value.route === 'function') return 'hapi';
  if (Array.isArray(value.middleware) && typeof value.callback === 'function') return 'koa';
  if (isSails(value)) return 'sails';
  // An AdonisJS router, exported from the app: its toJSON() lists the routes.
  if (typeof value.toJSON === 'function' && typeof value.resource === 'function' && typeof value.group === 'function') return 'adonis';
  return null;
}

/** A Sails app instance: lift(), lower() and its config. */
function isSails(value) {
  return Boolean(value && typeof value === 'object' && typeof value.lift === 'function' && typeof value.lower === 'function'
    && value.config && typeof value.config === 'object');
}

/** The app file: the one given, else package.json's main, else a usual name. */
function resolveAppFile(target, cwd) {
  if (target) {
    const file = path.resolve(cwd, target);
    if (!fs.existsSync(file)) throw new AppLoadError(`App file not found: ${target}`);
    if (fs.statSync(file).isDirectory()) return resolveAppFile(null, file);
    return file;
  }
  try {
    const pkg = JSON.parse(fs.readFileSync(path.join(cwd, 'package.json'), 'utf8'));
    if (typeof pkg.main === 'string') {
      const main = path.resolve(cwd, pkg.main);
      for (const file of [main, `${main}.js`, path.join(main, 'index.js')]) {
        if (fs.existsSync(file) && fs.statSync(file).isFile()) return file;
      }
    }
  } catch (_) { /* no package.json, or no main */ }
  for (const name of CANDIDATES) {
    const file = path.join(cwd, name);
    if (fs.existsSync(file)) return file;
  }
  throw new AppLoadError(`No app file found in ${cwd}. Pass it with --app, as in: aiwaf init --app src/app.js`);
}

/** What a module exports that could be the app, the named export first. */
function exportCandidates(namespace, exportName) {
  const root = namespace && namespace.default !== undefined ? namespace.default : namespace;
  const read = (holder, name) => {
    try { return holder && (typeof holder === 'object' || typeof holder === 'function') ? holder[name] : undefined; } catch (_) { return undefined; }
  };
  if (exportName) return [read(namespace, exportName), read(root, exportName)].filter(item => item !== undefined);
  return [root, ...['app', 'server', 'default'].flatMap(name => [read(namespace, name), read(root, name)])]
    .filter(item => item !== undefined);
}

// The app a Koa request handler (app.callback()) serves, so a server started with app.listen()
// or http.createServer(app.callback()) leads back to it.
const SERVES = Symbol.for('aiwaf.init.koaApp');

/**
 * The app a recorded server serves: an Express app (app.listen(), http.createServer(app)), a Koa
 * app's handler, or a Fastify or Hapi instance the app created whose server it is.
 */
function appFromServer(server, created = []) {
  for (const listener of server.listeners('request')) {
    if (frameworkOf(listener)) return listener;
    if (listener && frameworkOf(listener[SERVES])) return listener[SERVES];
  }
  return created.find(app => app.server === server || app.listener === server) || null;
}

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

// Where init's capture of a Fastify instance's routes lives: every route's options, as
// registered, from an onRoute hook added before the app's own code adds any route. The AIWAF
// plugin's hook only sees routes added after it, and Fastify's route table has no schemas.
const ROUTES = Symbol.for('aiwaf.init.fastifyRoutes');
// The Fastify instance (plugin scope) a recorded route was registered in.
const OWNER = Symbol.for('aiwaf.fastify.routeOwner');

/**
 * Wraps the app's own Fastify factory while it loads, so each instance it creates records its
 * routes' options from the start. ES modules importing Fastify get the same wrapped exports, as
 * Node shares a CommonJS package's exports with them. Returns the function that undoes it.
 */
const NOTHING = () => {};

// The app's own copy of a package, loaded, with its require.cache entry; null if it has none.
function loadPackage(file, name, cache, load) {
  try {
    const resolved = require('module').createRequire(file).resolve(name);
    const exports = load(resolved);
    const cached = cache[resolved];
    return cached ? { exports, cached } : null;
  } catch (_) {
    return null;
  }
}

function captureFastifyRoutes(file, cache = require.cache, load = require, onCreate = NOTHING) {
  const found = loadPackage(file, 'fastify', cache, load);
  if (!found || typeof found.exports !== 'function') return NOTHING;
  const { exports: original, cached } = found;
  const wrapped = function aiwafCapturingFastify(...args) {
    const instance = original.apply(this, args);
    onCreate(instance);
    try {
      const routes = [];
      Object.defineProperty(instance, ROUTES, { value: routes, enumerable: false });
      // The instance a hook runs for is the plugin scope the route is registered in: its schemas
      // are the ones the route's $refs name.
      instance.addHook('onRoute', function recordRoute(options) { routes.push({ ...options, [OWNER]: this }); });
    } catch (_) { /* a Fastify without onRoute: the route table is used instead */ }
    return instance;
  };
  Object.assign(wrapped, original);
  wrapped.default = wrapped;
  wrapped.fastify = wrapped;
  cached.exports = wrapped;
  return () => { cached.exports = original; };
}

// Calls onCreate with each instance a constructor or factory makes, called or used with new
// (a subclass's super() included); reading a property that is the original gives the wrapper.
function recordingProxy(original, onCreate) {
  const proxy = new Proxy(original, {
    apply(target, self, args) {
      const instance = Reflect.apply(target, self, args);
      onCreate(instance);
      return instance;
    },
    construct(target, args, newTarget) {
      const instance = Reflect.construct(target, args, newTarget === proxy ? target : newTarget);
      onCreate(instance);
      return instance;
    },
    get(target, key, receiver) {
      const value = Reflect.get(target, key, receiver);
      return value === target ? proxy : value;
    }
  });
  return proxy;
}

/**
 * Wraps the app's own Hapi (Hapi.server, Hapi.Server) and Koa (the Application class) while it
 * loads, calling onCreate with each server or app they make, so an app that starts listening
 * without exporting itself is still found. A Koa app's callback() handler is marked with the
 * app it serves. Returns the function that undoes it.
 */
function captureAppInstances(file, onCreate, cache = require.cache, load = require) {
  const undo = [];
  const hapi = loadPackage(file, '@hapi/hapi', cache, load);
  if (hapi && hapi.exports && typeof hapi.exports === 'object') {
    const original = hapi.exports;
    const wrapped = { ...original };
    for (const name of ['server', 'Server']) {
      if (typeof original[name] === 'function') wrapped[name] = recordingProxy(original[name], onCreate);
    }
    if (original.server === original.Server && wrapped.server) wrapped.Server = wrapped.server;
    hapi.cached.exports = wrapped;
    undo.push(() => { hapi.cached.exports = original; });
  }
  const koa = loadPackage(file, 'koa', cache, load);
  if (koa && typeof koa.exports === 'function') {
    const original = koa.exports;
    koa.cached.exports = recordingProxy(original, app => {
      onCreate(app);
      if (!app || typeof app.callback !== 'function') return;
      const callback = app.callback;
      try {
        Object.defineProperty(app, 'callback', {
          configurable: true,
          writable: true,
          value: function callbackMarkingApp(...args) {
            const handler = callback.apply(this, args);
            try { Object.defineProperty(handler, SERVES, { value: this }); } catch (_) { /* a frozen handler */ }
            return handler;
          }
        });
      } catch (_) { /* a sealed app: it can still be found by being the last one made */ }
    });
    undo.push(() => { koa.cached.exports = original; });
  }
  return () => undo.forEach(restore => restore());
}

/**
 * Loads the app, as {app, framework, file, exportName}.
 *
 * options.app is the file (default: package.json's main or a usual name), options.exportName
 * the export holding the app or a factory returning it, options.waitMs how long to wait for an
 * app that starts asynchronously (default 3000). options.keepListenStub leaves listen() recording
 * after loading, until restoreListen(), so an app that starts listening later (after its startup
 * awaits) doesn't bind a port while init still runs.
 */
// The real listen(), while a load with keepListenStub leaves it recording.
let originalListen = null;

/** Puts back the listen() a load with keepListenStub left recording. */
function restoreListen() {
  if (originalListen) net.Server.prototype.listen = originalListen;
  originalListen = null;
}

async function loadApp(options = {}) {
  const cwd = path.resolve(options.cwd || process.cwd());
  const file = resolveAppFile(options.app, cwd);
  const waitMs = Number.isFinite(options.waitMs) ? options.waitMs : 3000;
  const servers = [];
  // Fastify, Hapi and Koa instances the app makes, in order: an app that listens without
  // exporting itself is the one serving a recorded server, else the last one made.
  const created = [];
  const record = instance => { if (frameworkOf(instance)) created.push(instance); };
  const restoreFastify = captureFastifyRoutes(file, require.cache, require, record);
  const restoreInstances = captureAppInstances(file, record);
  const listen = net.Server.prototype.listen;
  // Records the server instead of binding a port. Its callback, and 'listening', still run (with
  // address() giving the port asked for), so an app waiting on them is ready; errors they throw
  // are the app's, not init's, so they're ignored.
  net.Server.prototype.listen = function recordListen(...args) {
    servers.push(this);
    const callback = typeof args[args.length - 1] === 'function' ? args.pop() : null;
    const first = args[0];
    const port = Number(first && typeof first === 'object' ? first.port : first) || 0;
    this.address = () => ({ address: '127.0.0.1', family: 'IPv4', port });
    if (callback) this.once('listening', callback);
    setImmediate(() => {
      try { this.emit('listening'); } catch (_) { /* the app's own listening handler failed */ }
    });
    return this;
  };
  let namespace;
  try {
    try {
      namespace = await import(pathToFileURL(file).href);
    } catch (error) {
      const shown = path.relative(cwd, file) || file;
      // Node runs TypeScript only from version 22.6 on, and only syntax it can strip.
      const hint = /\.[cm]?tsx?$/.test(file) ? '. If Node can\'t run this TypeScript, compile it and pass the built file, as in: aiwaf init --app dist/main.js' : '';
      throw new AppLoadError(`Couldn't load ${shown}: ${error.message || error}${hint}`);
    }
    const pick = async () => {
      for (const candidate of exportCandidates(namespace, options.exportName)) {
        if (frameworkOf(candidate)) return candidate;
      }
      // A factory, as createApp() or module.exports = async () => app: called once, since running
      // it builds the app. Only one --export names, an anonymous one, or one named like a factory,
      // so an exported main() or migrate() isn't run.
      const factory = exportCandidates(namespace, options.exportName).find(item => typeof item === 'function' && !frameworkOf(item)
        && (options.exportName || /^(?:|default|create\w*|build\w*|make\w*)$/i.test(item.name || '')));
      if (factory) {
        const built = await factory();
        if (frameworkOf(built)) return built;
      }
      return null;
    };
    let app = await pick();
    const deadline = Date.now() + waitMs;
    while (!app) {
      for (const server of servers) {
        app = appFromServer(server, created);
        if (app) break;
      }
      if (app || Date.now() >= deadline) break;
      await sleep(25);
    }
    // One the app made but hasn't started serving yet (or serves another way): the last one.
    if (!app && !options.exportName && created.length) app = created[created.length - 1];
    if (!app) {
      const hint = options.exportName
        ? `its export ${options.exportName} isn't an Express, Fastify, Hapi, Koa, Nest or Sails app, or a function returning one`
        : 'it exports no Express, Fastify, Hapi, Koa, Nest or Sails app, and neither starts nor creates one';
      throw new AppLoadError(`No app found in ${path.relative(cwd, file) || file}: ${hint}. `
        + 'Export the app (module.exports = app) or name it with --export.');
    }
    // Sails serves through Express; its routes and actions are on the Sails app, global by default.
    if (frameworkOf(app) === 'express' && isSails(globalThis.sails)) app = globalThis.sails;
    const framework = frameworkOf(app);
    if (framework === 'fastify' && typeof app.ready === 'function') await app.ready();
    // A Sails app that isn't loaded yet: load it (hooks, config, routes) without lifting it.
    if (framework === 'sails' && !(app.config && app.config.routes) && typeof app.load === 'function') {
      await new Promise(resolve => {
        const timer = setTimeout(resolve, waitMs);
        try {
          app.load({ hooks: { grunt: false }, log: { level: 'warn' } }, () => { clearTimeout(timer); resolve(); });
        } catch (_) {
          clearTimeout(timer);
          resolve();
        }
      });
    }
    return { app, framework, file, exportName: options.exportName || null };
  } finally {
    restoreFastify();
    restoreInstances();
    if (options.keepListenStub) originalListen = originalListen || listen;
    else net.Server.prototype.listen = listen;
  }
}

module.exports = { loadApp, restoreListen, frameworkOf, isSails, resolveAppFile, AppLoadError, ROUTES, OWNER, captureFastifyRoutes, captureAppInstances };
