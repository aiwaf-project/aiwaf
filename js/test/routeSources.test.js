// Route sources read in-process: method branches, AdonisJS route lists, Sails apps and the app
// loader's listen() and load() handling.
const path = require('path');
const parser = require('@babel/parser');
const express = require('express');
const { fileInputs } = require('../lib/inputSchema');
const { adonisRouteList, extractSailsRoutes } = require('../lib/pathManifest');
const { loadApp, frameworkOf } = require('../lib/appLoader');

const FIXTURES = path.join(__dirname, 'fixtures', 'init');
const branches = source => Object.fromEntries(fileInputs(parser.parse(source, { sourceType: 'module' }), 'a.js', source,
  node => node.id && node.id.name).map(entry => [entry.function, entry.method_reads || null]));
const methods = reads => Object.fromEntries((reads || []).map(read => [read.name, read.only ? { only: read.only } : read.except ? { except: read.except } : {}]));

describe('method branches', () => {
  test('if, else, switch, includes, ||, && and ! on req.method', () => {
    const found = branches([
      "function a(req) { if (req.method === 'GET') return req.query.q; else return req.body.b; }",
      "function b(req) { if (['PUT', 'PATCH'].includes(req.method)) req.body.p; if ('DELETE' == req.method) req.query.d; }",
      "function c(req) { if (req.method === 'GET' || req.method === 'HEAD') req.query.g; if (req.method !== 'GET' && req.method !== 'HEAD') req.body.w; }",
      "function d(req) { if (!(req.method === 'POST')) return; req.body.only; }",
      "function e(req) { switch (req.method) { case 'GET': case 'HEAD': req.query.s; break; case 'POST': { req.body.t; break; } default: req.query.z; } }",
      // Tests init doesn't understand, and a switch whose case falls through into code.
      "function f(req) { if (req.method === METHOD || req.method === 'GET') req.query.x; if (['A', other].includes(req.method)) req.query.y; }",
      "function g(req) { switch (req.method) { case 'GET': req.query.fall; case 'POST': req.body.into; break; } }",
      "function h(req) { switch (req.method) { case kind: req.query.k; break; } if (req.method === 'GET' || req.method !== 'POST') req.query.mixed; }",
      "function i(req) { if (req.method === 'GET') { if (ok) return 1; else return 2; } req.body.after; }",
      "function j(req) { if (req.method === 'GET') return 1; else if (req.method === 'PUT') { log(); } req.body.rest; }"
    ].join('\n'));
    expect(methods(found.a)).toEqual({ q: { only: ['GET'] }, b: { except: ['GET'] } });
    expect(methods(found.b)).toEqual({ p: { only: ['PATCH', 'PUT'] }, d: { only: ['DELETE'] } });
    expect(methods(found.c)).toEqual({ g: { only: ['GET', 'HEAD'] }, w: { except: ['GET', 'HEAD'] } });
    expect(methods(found.d)).toEqual({ only: { only: ['POST'] } });
    expect(methods(found.e)).toEqual({ s: { only: ['GET', 'HEAD'] }, t: { only: ['POST'] }, z: { except: ['GET', 'HEAD', 'POST'] } });
    for (const name of ['f', 'g', 'h']) expect([name, found[name]]).toEqual([name, null]);
    expect(methods(found.i)).toEqual({ after: { except: ['GET'] } });
    expect(methods(found.j)).toEqual({ rest: { except: ['GET'] } });
  });
});

describe('AdonisJS route lists', () => {
  test('every handler shape gives its controller view', () => {
    class OrdersController {}
    const routes = adonisRouteList([
      { domain: 'root', routes: [
        { pattern: '/a', methods: ['GET', 'HEAD'], handler: '#controllers/users_controller.index' },
        { pattern: '/b', method: 'post', handler: { method: 'store', reference: '#controllers/users_controller.store', importExpression: '#controllers/users_controller' } },
        { pattern: '/c', methods: ['PUT'], handler: { moduleNameOrPath: '#controllers/admin/posts-controller', method: 'update' } },
        { path: '/d', methods: ['GET'], handler: [OrdersController, 'show'] },
        { route: '/e', methods: ['GET'], handler: ['#controllers/plain'] },
        { pattern: '/f', methods: ['GET'], handler: '#controllers/single_action_controller.js' },
        { pattern: '/g', methods: ['GET'], handler: { type: 'closure', name: 'closure' } },
        { pattern: '/h', methods: ['GET'], handler: 'ReportsController' },
        { pattern: '/i', methods: ['GET'], handler: { reference: 'StatsController.daily' } },
        { pattern: '/j', methods: ['GET'], handler: { method: 'search', reference: [null, 'search'], importExpression: '() => import("./items_controller.js")', name: 'ItemsController' } },
        { pattern: '/k', methods: ['POST'], handler: { method: 'submit', reference: [null, 'submit'], importExpression: null, name: 'DirectController.submit' } }
      ] },
      null,
      'not a route'
    ]);
    expect(routes.map(route => [route.path, route.methods, route.view])).toEqual([
      ['/a', ['GET'], 'UsersController.index'], ['/b', ['POST'], 'UsersController.store'],
      ['/c', ['PUT'], 'PostsController.update'], ['/d', ['GET'], 'OrdersController.show'],
      ['/e', ['GET'], 'Plain.handle'], ['/f', ['GET'], 'SingleActionController.handle'], ['/g', ['GET'], ''],
      ['/h', ['GET'], 'ReportsController.handle'], ['/i', ['GET'], 'StatsController.daily'],
      ['/j', ['GET'], 'ItemsController.search'], ['/k', ['POST'], 'DirectController.submit']
    ]);
    expect(routes[0].handlerMethods).toEqual([['index', ['GET']]]);
    expect(routes[6].handlerMethods).toBeUndefined();
    // { root: [...] }, as router.toJSON() gives, and anything else.
    expect(adonisRouteList({ root: [{ pattern: '/x', methods: ['GET'], handler: 'A.b' }] }).map(route => route.view)).toEqual(['A.b']);
    expect(adonisRouteList('nothing')).toEqual([]);
  });

  test('an exported router is an AdonisJS app', () => {
    expect(frameworkOf({ toJSON() { return {}; }, resource() {}, group() {} })).toBe('adonis');
  });
});

describe('Sails', () => {
  const sails = routes => ({
    config: { appPath: path.join(FIXTURES, 'sails-lift'), routes }, lift() {}, lower() {}, hooks: {}
  });

  test("config.routes' targets: controller actions, identities, actions2 files, and the rest", () => {
    const routes = extractSailsRoutes(sails({
      'GET /a': 'UserController.find',
      'post /b': { controller: 'UserController' },
      'PUT /c': { action: 'entrance/signup' },
      'GET /d': 'user/search',
      'ALL /e': { target: 'missing/thing' },
      '/f': { view: 'home' },
      'GET /g': () => null,
      'not a route': 'UserController.find'
    }));
    expect(Object.keys(routes).sort()).toEqual(['/a', '/b', '/c', '/d', '/e', '/f', '/g']);
    expect(routes['/a'].view).toBe('UserController.find');
    expect(routes['/b']).toMatchObject({ view: 'UserController.index', methods: ['POST'] });
    expect(routes['/c'].declared_inputs.inputs).toEqual({ email: 'text', age: 'int', newsletter: 'bool' });
    expect(routes['/d'].view).toBe('UserController.search');
    expect(routes['/e'].methods).toEqual(['DELETE', 'GET', 'PATCH', 'POST', 'PUT']);
    expect(routes['/f'].view).toBe('');
    // A Sails app without config.routes, and an app that isn't Sails.
    expect(extractSailsRoutes({ config: {}, lift() {}, lower() {} })).toEqual({});
    const app = express();
    app.get('/plain', (req, res) => res.end());
    expect(Object.keys(extractSailsRoutes(app))).toEqual(['/plain']);
  });

  test('actions that fail to load, or aren\'t actions2 definitions, declare nothing', () => {
    const routes = extractSailsRoutes({
      config: { appPath: path.join(FIXTURES, 'sails-unloaded'), routes: { 'GET /x': 'broken', 'GET /y': 'plain' } }, lift() {}, lower() {}
    });
    expect(routes['/x'].declared_inputs).toBeUndefined();
    expect(routes['/y'].declared_inputs).toBeUndefined();
  });

  test('an unloaded Sails app is loaded, and listen() callbacks run with the address asked for', async () => {
    const loaded = await loadApp({ app: path.join(FIXTURES, 'sails-unloaded', 'app.js'), waitMs: 1000 });
    expect(loaded.framework).toBe('sails');
    expect(loaded.app.config.routes).toEqual({ 'GET /ready': 'UserController.ready' });
    await new Promise(resolve => setImmediate(resolve));
    expect(loaded.app.port).toBe(4321);
  });
});
