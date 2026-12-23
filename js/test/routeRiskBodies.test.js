// The route checks read a body that no parser has read yet, whatever the general check's mode is.
if (process.env.AIWAF_NATIVE_TEST_MODULE) {
  jest.doMock(require.resolve('aiwaf-wasm'), () => require(process.env.AIWAF_NATIVE_TEST_MODULE));
}
const fs = require('fs');
const os = require('os');
const path = require('path');
const zlib = require('zlib');
const express = require('express');
const request = require('supertest');
const createNative = require('../lib/nativePipeline');
const { createInspector } = require('../lib/sqlInjection');
const { createObserver } = require('../lib/routeRisks');
const wasmChecks = require('../lib/wasmChecks');

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-risk-bodies-'));
const manifest = path.join(root, 'paths.json');
const opened = [];
beforeAll(async () => {
  fs.writeFileSync(manifest, JSON.stringify({ routes: { '/c': { view: 'c', injection_risks: [{ sink: 'path', input: 'id', confidence: 'high' }] } } }));
  await wasmChecks.load();
});
afterAll(() => {
  for (const entry of opened) entry.close();
  fs.rmSync(root, { recursive: true, force: true });
});

const native = async mode => {
  const middleware = await createNative({ dataDir: fs.mkdtempSync(path.join(root, 'data-')), manifestPath: manifest,
    profile: { enabled: ['ip_keyword_block'], sql_mode: mode } });
  opened.push(middleware);
  return middleware;
};
const regular = async mode => {
  const inspect = createInspector({ AIWAF_SQL_INJECTION_MODE: mode });
  const observe = createObserver({ AIWAF_PATH_MANIFEST: manifest, AIWAF_INJECTION_RISK_MODE: 'block' });
  return async (req, res, next) => {
    await inspect.prepare(req, true);
    const found = observe(req, inspect.unparsed(req));
    return found ? res.status(found.status).json({ error: found.rule }) : next();
  };
};
const ATTACK = '{"id":"../../etc/passwd"}';
const JSON_TYPE = 'application/json';
const FORM = 'application/x-www-form-urlencoded';

describe.each([['native', native], ['regular', regular]])('%s', (name, create) => {
  test.each(['block', 'off'])('general check %s: the body is checked, then reaches the app', async mode => {
    const app = express();
    app.use(await create(mode));
    app.use(express.json(), express.urlencoded({ extended: false }));
    app.post('/c', (req, res) => res.json(req.body));
    const post = (type, body, headers = {}) => request(app).post('/c').set({ 'Content-Type': type, ...headers })
      .serialize(value => value).send(body);
    for (const [type, body, headers] of [
      [JSON_TYPE, ATTACK], [JSON_TYPE, Buffer.from(`\ufeff${ATTACK}`)], [JSON_TYPE, Buffer.from(`\ufeff${ATTACK}`, 'utf16le')],
      [FORM, 'id=../../etc/passwd'], [FORM, '{=1&id=../../etc/passwd'], [FORM, '{"q":"&id=../../etc/passwd&"}'],
      [JSON_TYPE, zlib.gzipSync(ATTACK), { 'Content-Encoding': 'gzip' }]
    ]) {
      const response = await post(type, body, headers);
      // The native pipeline refuses a compressed body when the general check is on.
      const refused = name === 'native' && mode === 'block' && headers;
      expect([type, response.status, response.body]).toEqual([type, refused ? 413 : 403, { error: refused ? 'payload_inspection_limit' : 'path_traversal' }]);
    }
    // A URL in typed JSON isn't a form.
    for (const sent of [{ id: 'report.txt' }, { q: 'https://a.com/?x=1&id=../../etc/passwd' }]) {
      const fine = await post(JSON_TYPE, JSON.stringify(sent));
      expect([fine.status, fine.body]).toEqual([200, sent]);
    }
  });

  test('general check off: nothing else is refused, and the app gets the whole body', async () => {
    const app = express();
    app.use(await create('off'));
    app.post('/c', express.raw({ type: () => true, limit: '1mb' }), (req, res) => res.send(`got ${req.body.length}`));
    for (const [type, body] of [
      [JSON_TYPE, '{"q":"1\' UNION SELECT password FROM users--"}'], [JSON_TYPE, '['.repeat(70000)], [FORM, `q=${'a'.repeat(200000)}`],
      [`${FORM}; charset=utf-7`, 'q=1'], ['multipart/form-data; boundary=b', '--b\r\nbroken'], ['image/png', Buffer.alloc(70000, 0x89)]
    ]) {
      const response = await request(app).post('/c').set('Content-Type', type).serialize(value => value).send(body);
      expect([type, response.status, response.text]).toEqual([type, 200, `got ${body.length}`]);
    }
  });
});

describe('the route review', () => {
  const strictManifest = path.join(root, 'strict.json');
  const chrome = { 'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/130.0.0.0 Safari/537.36',
    Accept: 'text/html', 'Accept-Language': 'en', 'Accept-Encoding': 'gzip' };
  let client = 1;
  const send = req => req.set({ ...chrome, 'X-Forwarded-For': `203.0.113.${client++}` });
  const kinds = {
    native: async mode => {
      const middleware = await createNative({ dataDir: fs.mkdtempSync(path.join(root, 'data-')), manifestPath: strictManifest,
        routeSchemaMode: 'enforce', strictInputs: true, logger: { warn() {} }, profile: { enabled: ['ip_keyword_block'], sql_mode: mode } });
      opened.push(middleware);
      return middleware;
    },
    regular: async mode => require('../lib/wafMiddleware')({ AIWAF_NATIVE_PIPELINE: false, AIWAF_WASM_VALIDATION: false,
      AIWAF_EXEMPTIONS_DB: false, AIWAF_SQL_INJECTION_MODE: mode, AIWAF_PATH_MANIFEST: strictManifest, AIWAF_ROUTE_SCHEMA_MODE: 'enforce',
      AIWAF_STRICT_INPUTS: '1', AIWAF_TRUSTED_PROXIES: ['127.0.0.1/32'], AIWAF_MIDDLEWARES: ['ip_keyword_block'], logger: { warn() {} } })
  };
  beforeAll(() => fs.writeFileSync(strictManifest, JSON.stringify({ routes: {
    '/s': { view: 's', inputs: { q: 'text', page: 'int' }, inputs_complete: true },
    '/api/c': { view: 'c', injection_risks: [{ sink: 'path', input: 'id', confidence: 'high' }] },
    '/api/Strict': { view: 't', inputs: { q: 'text' }, inputs_complete: true },
    '/c': { view: 'c', injection_risks: [{ sink: 'path', input: 'id', confidence: 'high' }] }
  } })));

  const serve = async (kind, mode, mount = '/') => {
    const app = express();
    app.set('trust proxy', true);
    app.set('query parser', 'extended');
    app.use(mount, await kinds[kind](mode));
    app.use(express.json(), express.urlencoded({ extended: true }), express.text({ type: 'application/x-ndjson' }));
    app.all(/.*/, (req, res) => res.json({ passed: true }));
    return app;
  };

  test.each([['native', 'block'], ['native', 'off'], ['regular', 'block'], ['regular', 'off'], ['native', 'monitor'], ['regular', 'monitor']])('%s, general check %s: names', async (kind, mode) => {
    const app = await serve(kind, mode);
    const unexpected = { error: 'schema_unexpected_input' };
    for (const [type, body] of [
      [FORM, '<=1&q=1&role=admin'], [FORM, '-=1&q=1&role=admin'], [FORM, 'q=1&role=admin'], [FORM, '{"q":"&role=admin&"}'], [JSON_TYPE, '{"role":"a","x":1e999}'],
      ['application/x-ndjson', '{"q":"a"}\n{"role":"b"}']
    ]) {
      const response = await send(request(app).post('/s')).set('Content-Type', type).serialize(value => value).send(body);
      expect([body, response.status, response.body]).toEqual([body, 403, unexpected]);
    }
    // With the general check only logging, its finding in a header hides no name.
    if (mode === 'monitor') {
      const cookie = await send(request(app).get('/s?role=a')).set('Cookie', "a=1' UNION SELECT password FROM users--");
      expect([cookie.status, cookie.body]).toEqual([403, unexpected]);
      const logged = await send(request(app).get('/s?q=a')).set('Cookie', "a=1' UNION SELECT password FROM users--");
      expect(logged.status).toBe(200);
    }
    const query = await send(request(app).get('/S?role=a'));
    expect([query.status, query.body]).toEqual([403, unexpected]);
    const fine = await send(request(app).post('/s')).set('Content-Type', FORM).serialize(value => value).send('q=1&page=2');
    expect(fine.status).toBe(200);
  });

  test.each(['native', 'regular'])('%s: names in brackets, letter case and a mount prefix', async kind => {
    const app = await serve(kind, 'block');
    for (const target of ['/c?[id]=../../etc/passwd', '/C?id=../../etc/passwd', '/api/c?id=../../etc/passwd']) {
      expect([target, (await send(request(app).get(target))).body]).toEqual([target, { error: 'path_traversal' }]);
    }
    const form = await send(request(app).post('/c')).set('Content-Type', FORM).send('[id]=../../etc/passwd');
    expect(form.body).toEqual({ error: 'path_traversal' });
    const mounted = await serve(kind, 'block', '/api');
    expect((await send(request(mounted).get('/api/c?id=../../etc/passwd'))).body).toEqual({ error: 'path_traversal' });
    expect((await send(request(mounted).get('/api/strict?role=a'))).body).toEqual({ error: 'schema_unexpected_input' });
    // An app of its own under the prefix has a manifest without it.
    expect((await send(request(mounted).get('/api/s?role=a'))).body).toEqual({ error: 'schema_unexpected_input' });
  });

  test.each(['native', 'regular'])('%s: Fastify and the path as its router reads it', async kind => {
    const fastify = require('fastify')({ trustProxy: true, routerOptions: { useSemicolonDelimiter: true, ignoreDuplicateSlashes: true } });
    const middleware = { AIWAF_PATH_MANIFEST: strictManifest, AIWAF_ROUTE_SCHEMA_MODE: 'enforce', AIWAF_STRICT_INPUTS: '1', logger: { warn() {} } };
    await fastify.register(require('../lib/fastifyPlugin'), kind === 'native'
      ? { ...middleware, AIWAF_DATA_DIR: fs.mkdtempSync(path.join(root, 'data-')), profile: 'balanced' }
      : { ...middleware, AIWAF_NATIVE_PIPELINE: false, AIWAF_WASM_VALIDATION: false, AIWAF_EXEMPTIONS_DB: false,
        AIWAF_TRUSTED_PROXIES: ['127.0.0.1/32'], AIWAF_MIDDLEWARES: ['ip_keyword_block'] });
    fastify.get('/c', async () => 'served');
    fastify.get('/s', async () => 'served');
    await fastify.ready();
    const get = url => fastify.inject({ url, remoteAddress: `203.0.113.${client}`, headers: { ...chrome, 'x-forwarded-for': `203.0.113.${client++}` } });
    for (const target of ['/c?id=', '/%63?id=', '//c?id=', '/c;x=1?id=']) {
      const response = await get(`${target}../../etc/passwd`);
      expect([target, response.statusCode, response.json()]).toEqual([target, 403, { error: 'path_traversal' }]);
    }
    expect((await get('/%73?role=a')).json()).toEqual({ error: 'schema_unexpected_input' });
    expect((await get('/%73?q=a')).body).toBe('served');
    expect((await get('/%zz')).statusCode).toBe(400);
    await fastify.close();
  });

  test.each(['native', 'regular'])('%s: AdonisJS and an encoded letter in the path', async kind => {
    const adonis = require('../lib/adonisMiddleware')({ AIWAF_PATH_MANIFEST: strictManifest, logger: { warn() {} },
      ...(kind === 'native' ? { AIWAF_DATA_DIR: fs.mkdtempSync(path.join(root, 'data-')), profile: 'balanced' }
        : { AIWAF_NATIVE_PIPELINE: false, AIWAF_WASM_VALIDATION: false, AIWAF_EXEMPTIONS_DB: false, AIWAF_MIDDLEWARES: ['ip_keyword_block'] }) });
    const visit = async url => {
      const raw = Object.assign(new (require('events'))(), { statusCode: 200, end() {}, setHeader() {} });
      const response = { response: raw, status(code) { raw.statusCode = code; return response; }, send(body) { raw.body = body; }, json(body) { raw.body = body; } };
      const socket = { remoteAddress: `203.0.113.${client++}` };
      const headers = Object.fromEntries(Object.entries(chrome).map(([name, value]) => [name.toLowerCase(), value]));
      const ctx = { request: { request: { method: 'GET', url, headers, socket, connection: socket }, url: () => url.split('?')[0], ip: () => socket.remoteAddress }, response };
      let served = false;
      const middleware = typeof adonis === 'function' ? adonis : adonis.handle;
      await middleware(ctx, async () => { served = true; });
      return [raw.statusCode, served];
    };
    expect(await visit('/%63?id=../../etc/passwd')).toEqual([403, false]);
    expect(await visit('/%63?id=a')).toEqual([200, true]);
  });

  test('a payload that hapi hands on as a stream or a file is read with the general check off', async () => {
    const { Readable } = require('stream');
    const middleware = await native('off');
    const saved = path.join(root, 'payload');
    fs.writeFileSync(saved, ATTACK);
    const make = () => ({ method: 'POST', path: '/c', url: '/c', headers: { 'content-type': JSON_TYPE, 'content-length': String(ATTACK.length) },
      socket: { remoteAddress: '203.0.113.200' }, connection: {} });
    const stream = Readable.from([Buffer.from(ATTACK)], { objectMode: false });
    expect(await middleware.inspectBody(make(), stream)).toMatchObject({ rule: 'path_traversal' });
    expect(await middleware.inspectBody(make(), undefined, { file: saved })).toMatchObject({ rule: 'path_traversal' });
  });
});
