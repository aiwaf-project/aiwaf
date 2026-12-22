const fs = require('fs');
const os = require('os');
const path = require('path');
const express = require('express');
const request = require('supertest');
const aiwaf = require('../index');
const {
  buildManifest,
  buildRouteEntry,
  compileManifestToPathRules,
  extractExpressRoutes,
  generateExpressManifest
} = require('../lib/pathManifest');

describe('path manifest', () => {
  it('classifies API routes and compiles protections to path rules', () => {
    const [routePath, entry] = buildRouteEntry({
      routePath: '/api/users/',
      methods: ['GET', 'POST'],
      view: 'users',
      metadata: { response_type: 'json', payload_type: 'json', request_body: true }
    });
    const manifest = buildManifest({ framework: 'test', routes: { [routePath]: entry } });

    expect(entry.category).toBe('api');
    expect(entry.protections.rate_limit.requests).toBe(120);
    expect(compileManifestToPathRules(manifest)).toEqual([
      {
        PREFIX: '/api/users/',
        DISABLE: ['honeypot'],
        RATE_LIMIT: { WINDOW: 60, MAX: 120 }
      }
    ]);
  });

  it('extracts Express routes with source-based API and form signals', () => {
    const app = express();
    app.get('/api/users', (_req, res) => res.json([]));
    app.post('/contact', express.urlencoded({ extended: false }), (req, res) => {
      const name = req.body?.name;
      return res.render('contact', { name });
    });
    app.post('/unparsed', (req, res) => res.render('contact', { name: req.body?.name }));

    const routes = extractExpressRoutes(app);

    expect(routes['/api/users'].category).toBe('api');
    expect(routes['/api/users'].response_type).toBe('json');
    expect(routes['/contact'].category).toBe('form');
    expect(routes['/contact'].payload_type).toBe('form');
    // No body parser runs for the route, so Express never fills req.body: no payload type.
    expect(routes['/unparsed'].category).toBe('form');
    expect(routes['/unparsed'].payload_type).toBeUndefined();
  });

  it('reports the payload type the mounted body parsers accept', () => {
    // multer's middleware, by the name multer gives it (multer isn't a dependency here).
    const upload = function multerMiddleware(_req, _res, next) { next(); };
    const app = express();
    app.post('/login', express.urlencoded({ extended: false }), (req, res) => res.json({ user: req.body.username }));
    app.post('/upload', upload, (req, res) => res.json({ title: req.body.title }));
    const api = express.Router();
    api.use(express.json());
    api.put('/items/:id', (req, res) => res.json({ name: req.body.name }));
    api.post('/either', express.urlencoded({ extended: false }), (req, res) => res.json(req.body));
    api.get('/status', (_req, res) => res.json({}));
    app.use('/api', api);
    app.post('/text', express.text(), (req, res) => res.json({ got: req.body }));
    app.post('/thing', express.json(), (req, res) => res.json(req.body));
    app.put('/thing', express.urlencoded({ extended: false }), (req, res) => res.json(req.body));
    app.get('/item', (_req, res) => res.json({}));
    app.put('/item', express.json(), (req, res) => res.json(req.body));

    const routes = extractExpressRoutes(app);

    // A form login is form, even though the handler reads req.body and answers JSON.
    expect(routes['/login'].payload_type).toBe('form');
    expect(routes['/upload'].payload_type).toBe('form');
    expect(routes['/api/items/:id'].payload_type).toBe('json');  // The router's own parser.
    expect(routes['/api/either'].payload_type).toBeUndefined();  // JSON and form both parse.
    expect(routes['/api/status'].payload_type).toBeUndefined();  // GET: no body.
    expect(routes['/text'].payload_type).toBeUndefined();
    expect(routes['/thing'].payload_type).toBeUndefined();  // POST JSON, PUT form.
    expect(routes['/item'].payload_type).toBe('json');  // The GET takes no body.
  });

  it('uses manifest-compiled rules in middleware', async () => {
    const app = express();
    const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-manifest-'));
    const manifestPath = path.join(tempDir, 'paths.json');
    generateExpressManifest(app, manifestPath);
    fs.writeFileSync(manifestPath, JSON.stringify(buildManifest({
      framework: 'express',
      routes: {
        '/manifest-allowed.php': {
          methods: ['GET'],
          view: 'manifest',
          protections: {
            ip_keyword_block: { enabled: false },
            rate_limit: { requests: 10, window_seconds: 60 }
          }
        }
      }
    }), null, 2));

    app.use(aiwaf({
      staticKeywords: ['.php'],
      AIWAF_WASM_VALIDATION: false,
      AIWAF_PATH_MANIFEST: manifestPath
    }));
    app.get('/manifest-allowed.php', (_req, res) => res.send('ok'));

    await request(app)
      .get('/manifest-allowed.php')
      .set('X-Forwarded-For', '203.0.113.44')
      .expect(200, 'ok');
  });

  it('keeps a guessed-methods mark when another entry for the path declares its methods', () => {
    const { buildFrameworkManifest } = require('../lib/pathManifest');
    const manifest = buildFrameworkManifest('express', null, { routes: [
      { path: '/guess', method: 'POST', methodsInferred: true },
      { path: '/guess', method: 'GET' },
      { path: '/declared', method: 'GET' }
    ] });
    expect(manifest.routes['/guess'].methods).toEqual(['GET', 'POST']);
    expect(manifest.routes['/guess'].methods_inferred).toBe(true);
    expect(manifest.routes['/declared'].methods_inferred).toBeUndefined();
  });
});

describe('static routes in manifests', () => {
  it('marks a route static only when its handler serves files', () => {
    const { classifyRoute } = require('../lib/pathManifest');
    for (const route of ['/media/export', '/api/export/report.js', '/static/app.css']) {
      expect(classifyRoute(route).category).not.toBe('static');
      expect(classifyRoute(route).protections.header_validation).toEqual({ enabled: true });
    }
    expect(classifyRoute('/static/*', { metadata: { static_handler: true } }).category).toBe('static');
  });
});
