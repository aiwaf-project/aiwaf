const express = require('express');
const multer = require('multer');
const request = require('supertest');
const aiwaf = require('../index');

function appFor(options = {}) {
  const app = express();
  app.use(express.json());
  app.use(aiwaf({ AIWAF_MIDDLEWARES: ['ip_keyword_block'], AIWAF_WASM_VALIDATION: false,
    AIWAF_EXEMPTIONS_DB: false, ...options }));
  app.post('/login', (req, res) => res.status(401).json({ error: 'invalid credentials' }));
  return app;
}

test.each(["admin@juice-sh.op' OR 1=1--", "admin@juice-sh.op'--"])
('SQL login bypass is denied before the handler: %s', async email => {
  const result = await request(appFor()).post('/login').set('X-Forwarded-For', '93.184.217.20').send({ email, password: 'x' });
  expect(result.status).toBe(403);
  expect(result.body.error).toMatch(/^sql_/);
});

test('ordinary credentials reach the handler', async () => {
  await request(appFor()).post('/login').send({ email: "o'reilly@example.com", password: 'ordinary#123' }).expect(401);
});

test('monitor logs only rule metadata and forwards the request', async () => {
  const warn = jest.fn();
  await request(appFor({ AIWAF_SQL_INJECTION_MODE: 'monitor', logger: { warn } }))
    .post('/login').send({ email: "admin'--", password: 'private-secret' }).expect(401);
  expect(warn).toHaveBeenCalledWith({ event: 'aiwaf.payload', rule: 'sql_breakout_single_quote', mode: 'monitor' });
  expect(JSON.stringify(warn.mock.calls)).not.toContain('private-secret');
});

test('respects explicit path exemptions', async () => {
  await request(appFor({ AIWAF_EXEMPT_PATHS: ['/login'] })).post('/login').send({ email: "admin'--" }).expect(401);
});

test('respects off mode and per-route middleware selection', async () => {
  await request(appFor({ AIWAF_SQL_INJECTION_MODE: 'off' })).post('/login').send({ email: "admin'--" }).expect(401);
  await request(appFor({ AIWAF_PATH_RULES: [{ PREFIX: '/login', DISABLE: ['ip_keyword_block'] }] }))
    .post('/login').send({ email: "admin'--" }).expect(401);
});

test('rejects over-budget payloads', async () => {
  await request(appFor({ AIWAF_PAYLOAD_MAX_BYTES: 32 })).post('/login').send({ email: 'a'.repeat(64) }).expect(413);
});

// AIWAF before the upload parser, as when it's mounted first: it reads the start of a multipart
// body and puts it back, so the parser still gets all of it.
function uploadApp(options = {}) {
  const app = express();
  app.use(aiwaf({ AIWAF_MIDDLEWARES: ['ip_keyword_block'], AIWAF_WASM_VALIDATION: false,
    AIWAF_EXEMPTIONS_DB: false, ...options }));
  app.use(express.raw({ type: 'multipart/form-data', limit: '10mb' }));
  app.post('/upload', (req, res) => res.json({ bytes: req.body.length }));
  return app;
}

test('multipart forms are checked part by part before the upload parser', async () => {
  const send = (app, build) => build(request(app).post('/upload').set('X-Forwarded-For', '93.184.217.21'));
  expect((await send(uploadApp(), r => r.field('email', "admin'--"))).status).toBe(403);
  const shell = await send(uploadApp(), r => r.attach('file', Buffer.from('GIF89a'), 'shell.php'));
  expect([shell.status, shell.body.error]).toEqual([403, 'rce_script_upload']);
  const polyglot = await send(uploadApp(), r => r.attach('file', Buffer.from('\xff\xd8<?php system($_GET["c"]); ?>'), 'a.jpg'));
  expect(polyglot.body.error).toBe('rce_php');
  // A large ordinary upload is checked by its start and reaches the parser whole.
  const file = Buffer.alloc(2 * 1024 * 1024, 7);
  const big = await send(uploadApp({ AIWAF_PAYLOAD_MAX_BYTES: 4096 }), r => r.field('title', 'ok').attach('file', file, 'data.bin'));
  expect(big.status).toBe(200);
  expect(big.body.bytes).toBeGreaterThan(file.length);
  // Off mode doesn't read the body at all.
  expect((await send(uploadApp({ AIWAF_SQL_INJECTION_MODE: 'off' }), r => r.field('email', "admin'--"))).status).toBe(200);
});

test('the route schema saved by init lets prose through in enforce mode, and monitor only logs', async () => {
  const fs = require('fs');
  const os = require('os');
  const path = require('path');
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-schema-mw-'));
  try {
    const manifest = path.join(directory, 'paths.json');
    fs.writeFileSync(manifest, JSON.stringify({ routes: { '/comments': {
      view: 'comments', inputs: { body: 'text', post_id: 'int' }, inputs_complete: true } } }));
    const app = options => {
      const server = express();
      server.use(express.json());
      server.use(aiwaf({ AIWAF_MIDDLEWARES: ['ip_keyword_block'], AIWAF_WASM_VALIDATION: false, AIWAF_EXEMPTIONS_DB: false,
        AIWAF_PATH_MANIFEST: manifest, logger: { warn() {} }, ...options }));
      server.post('/comments', (req, res) => res.status(201).json(req.body));
      return server;
    };
    const post = (server, body) => request(server).post('/comments').set('X-Forwarded-For', '93.184.217.30').send(body);
    const prose = { body: 'use sleep(5) in the query', post_id: 7 };
    const enforced = app({ AIWAF_ROUTE_SCHEMA_MODE: 'enforce' });
    expect((await post(enforced, prose)).body).toEqual(prose);
    expect((await post(enforced, { post_id: '7 OR 1=1' })).body).toEqual({ error: 'schema_type_mismatch' });
    expect((await post(enforced, { body: "x' OR '1'='1" })).status).toBe(403);
    expect((await post(app({}), prose)).status).toBe(403);
    // A path's finding is reviewed by the route's parameters.
    fs.writeFileSync(manifest, JSON.stringify({ routes: { '/posts/:slug': { view: 'post', inputs: {}, inputs_complete: true } } }));
    const pathApp = express();
    pathApp.use(aiwaf({ AIWAF_MIDDLEWARES: ['ip_keyword_block'], AIWAF_WASM_VALIDATION: false, AIWAF_EXEMPTIONS_DB: false,
      AIWAF_PATH_MANIFEST: manifest, AIWAF_ROUTE_SCHEMA_MODE: 'enforce', logger: { warn() {} } }));
    pathApp.get('/posts/:slug', (req, res) => res.json({ slug: req.params.slug }));
    expect((await request(pathApp).get('/posts/use-sleep(5)-in-queries').set('X-Forwarded-For', '93.184.217.31')).status).toBe(200);
    expect((await request(pathApp).get("/posts/x'%20OR%20'1'='1").set('X-Forwarded-For', '93.184.217.32')).status).toBe(403);
  } finally {
    fs.rmSync(directory, { recursive: true, force: true });
  }
});

// AIWAF mounted before the app's body parsers, or with parsers on the route.
function earlyApp(options = {}) {
  const app = express();
  app.use(aiwaf({ AIWAF_MIDDLEWARES: ['ip_keyword_block'], AIWAF_WASM_VALIDATION: false,
    AIWAF_EXEMPTIONS_DB: false, ...options }));
  const seen = [];
  app.post('/f', express.json({ limit: '1mb' }), express.urlencoded({ extended: false, limit: '1mb' }),
    (req, res) => { seen.push(req.body.q); res.json({ q: req.body.q }); });
  app.post('/upload', require('multer')().any(), (req, res) => { seen.push(req.body.q); res.json({ q: req.body.q }); });
  return { app, seen };
}

let early = 0;
const earlyPost = (app, url) => request(app).post(url).set('X-Forwarded-For', `203.0.113.${++early % 250}`);
const attack = "1' UNION SELECT password FROM users--";
// The Jest setup turns native mode off, so a test asks for it, with its own block list.
const nativeMode = () => ({ fromSettings: true, dataDir: require('fs').mkdtempSync(require('path').join(require('os').tmpdir(), 'aiwaf-sql-')) });
const multipartBody = (value, pad) => Buffer.concat([
  Buffer.from('--b0\r\nContent-Disposition: form-data; name="f"; filename="a.bin"\r\nContent-Type: application/octet-stream\r\n\r\n'),
  Buffer.alloc(pad, 'A'), Buffer.from(`\r\n--b0\r\nContent-Disposition: form-data; name="q"\r\n\r\n${value}\r\n--b0--\r\n`)]);

test('a compressed body of another type is checked when it holds JSON', async () => {
  const zlib = require('zlib');
  const app = express();
  app.use(aiwaf({ AIWAF_MIDDLEWARES: ['ip_keyword_block'], AIWAF_WASM_VALIDATION: false, AIWAF_EXEMPTIONS_DB: false }));
  app.post('/f', express.json({ type: '*/*', limit: '1mb' }), (req, res) => res.json({ q: req.body.q }));
  const words = 'the quick brown fox '.repeat(20);
  const bad = Buffer.from(` \n${JSON.stringify({ a: words, q: "1' UNION SELECT password FROM users--" })}`);
  const good = Buffer.from(JSON.stringify({ a: words, q: 'hello' }));
  const large = Buffer.from(JSON.stringify({ a: require('crypto').randomBytes(150000).toString('hex'), q: 1 }));
  const encoders = [['gzip', zlib.gzipSync], ['br', zlib.brotliCompressSync], ['deflate', zlib.deflateSync], ['deflate', zlib.deflateRawSync]];
  const send = (encoding, body, type = 'text/plain') => earlyPost(app, '/f').set('Content-Type', type).set('Content-Encoding', encoding).serialize(value => value).send(body);
  for (const [encoding, encode] of encoders) {
    expect([encoding, (await send(encoding, encode(bad))).status]).toEqual([encoding, 403]);
    expect([encoding, (await send(encoding, encode(large))).status]).toEqual([encoding, 413]);
  }
  for (const [encoding, encode] of [encoders[0], encoders[2]]) expect((await send(encoding, encode(good))).body).toEqual({ q: 'hello' });
  // Express 4's parser doesn't read br: the 415 is its own.
  expect((await send('br', zlib.brotliCompressSync(good))).status).toBe(415);
  expect((await send('gzip', zlib.gzipSync(good), 'text/plain; charset=utf-8')).body).toEqual({ q: 'hello' });
  const empty = zlib.gzipSync('');
  const hidden = Buffer.concat([...Array(Math.ceil(300000 / empty.length)).fill(empty), zlib.gzipSync(bad)]);
  expect((await send('gzip', hidden)).status).toBe(413);
  // Not JSON: AIWAF passes it, and the app's parser refuses it.
  expect((await send('gzip', zlib.gzipSync('plain words'))).status).toBe(400);
});

test('a compressed body with bytes after its end, or without its header, is not let through', async () => {
  const zlib = require('zlib');
  const make = parser => {
    const app = express();
    if (parser) app.use(parser);
    app.use(aiwaf({ AIWAF_MIDDLEWARES: ['ip_keyword_block'], AIWAF_WASM_VALIDATION: false, AIWAF_EXEMPTIONS_DB: false }));
    app.post('/f', express.json({ limit: '1mb' }), (req, res) => res.json({ ok: true }));
    return app;
  };
  const send = async (app, encoding, body) => (await earlyPost(app, '/f').set('Content-Type', 'application/json')
    .set('Content-Encoding', encoding).serialize(value => value).send(body)).status;
  const app = make();
  const bad = Buffer.from(JSON.stringify({ q: attack }));
  const good = Buffer.from('{"q":"hello"}');
  const zeros = Buffer.alloc(8);
  for (const [name, encoding, body, status] of [
    ['gzip', 'gzip', zlib.gzipSync(bad), 403],
    ['zeros after', 'gzip', Buffer.concat([zlib.gzipSync(bad), zeros]), 403],
    ['other bytes after', 'gzip', Buffer.concat([zlib.gzipSync(bad), Buffer.from('junk')]), 413],
    ['cut short', 'x-gzip', zlib.gzipSync(bad).subarray(0, -4), 413],
    ['deflate', 'deflate', Buffer.concat([zlib.deflateSync(bad), zeros]), 403],
    ['no header', 'deflate', zlib.deflateRawSync(bad), 413],
    ['no header, too large', 'deflate', zlib.deflateRawSync(Buffer.alloc(200000, ' ')), 413],
    ['ordinary', 'gzip', zlib.gzipSync(good), 200],
    ['ordinary, zeros after', 'gzip', Buffer.concat([zlib.gzipSync(good), zeros]), 200],
    ['ordinary deflate', 'deflate', zlib.deflateSync(good), 200]
  ]) expect([name, await send(app, encoding, body)]).toEqual([name, status]);
  // A parser may also hand it over still compressed.
  const asSent = make((req, _res, next) => {
    const chunks = [];
    req.on('data', chunk => chunks.push(chunk)).on('end', () => { req.body = Buffer.concat(chunks); req._body = true; next(); });
  });
  for (const [encoding, body, status] of [['gzip', zlib.gzipSync(bad), 403], ['gzip', zlib.gzipSync(bad).subarray(0, -4), 413],
    ['deflate', zlib.deflateRawSync(bad), 413], ['gzip', zlib.gzipSync(good), 200],
    ['deflate', zlib.deflateRawSync(bad, { finishFlush: zlib.constants.Z_SYNC_FLUSH }), 413],
    ['deflate', zlib.deflateSync(bad).subarray(0, -4), 413]]) {
    expect([encoding, await send(asSent, encoding, body)]).toEqual([encoding, status]);
  }
  // Text and files that only look compressed, once a parser has decompressed them, pass.
  for (const text of ['x^2 + y^2 = z^2', Buffer.from([0x78, 1, 2, 3, 4, 5, 6]), Buffer.from([0x1f, 0x8b, 8, 0, 1])]) {
    const reader = express();
    reader.use(typeof text === 'string' ? express.text({ type: '*/*' }) : express.raw({ type: '*/*' }));
    reader.use(aiwaf({ AIWAF_MIDDLEWARES: ['ip_keyword_block'], AIWAF_WASM_VALIDATION: false, AIWAF_EXEMPTIONS_DB: false }));
    reader.post('/f', (req, res) => res.json({ length: req.body.length }));
    const answer = await earlyPost(reader, '/f').set('Content-Type', 'text/plain').set('Content-Encoding', 'gzip')
      .serialize(value => value).send(zlib.gzipSync(text));
    expect([answer.status, answer.body.length]).toEqual([200, text.length]);
  }
  // Forms whose first name looks like a zlib header.
  const reader = express();
  reader.use(express.text({ type: '*/*' }));
  reader.use(aiwaf({ AIWAF_MIDDLEWARES: ['ip_keyword_block'], AIWAF_WASM_VALIDATION: false, AIWAF_EXEMPTIONS_DB: false }));
  reader.post('/f', (req, res) => res.json({ body: req.body }));
  for (const [form, status] of [['hb=1&a=2', 200], ['Xf=1', 200], ['80=1', 200], ['hb', 200], [`hb=${encodeURIComponent(attack)}`, 403]]) {
    const answer = await earlyPost(reader, '/f').set('Content-Type', 'application/x-www-form-urlencoded').set('Content-Encoding', 'gzip')
      .serialize(value => value).send(zlib.gzipSync(form));
    expect([form, answer.status]).toEqual([form, status]);
  }
  // Latin-1 forms, which can pass for the start of deflate data without its header.
  const bytes = express();
  bytes.use(express.raw({ type: '*/*' }));
  bytes.use(aiwaf({ AIWAF_MIDDLEWARES: ['ip_keyword_block'], AIWAF_WASM_VALIDATION: false, AIWAF_EXEMPTIONS_DB: false }));
  bytes.post('/f', (req, res) => res.json({ length: req.body.length }));
  for (const form of ['rj=caf\xe9 gf1bf3a', 'ckz=caf\xe9 ede 0032gg0', 'zkoe=caf\xe9 3bc10ff3']) {
    const answer = await earlyPost(bytes, '/f').set('Content-Type', 'application/x-www-form-urlencoded').set('Content-Encoding', 'deflate')
      .serialize(value => value).send(zlib.deflateSync(Buffer.from(form, 'latin1')));
    expect([form, answer.status]).toEqual([form, 200]);
  }
  for (const text of ['q=1', '"text"', '"t\x7f"', '{"a":"\xe9"}', '<a>\xe9</a>']) {
    const body = zlib.deflateRawSync(Buffer.from(text, 'latin1'), { finishFlush: zlib.constants.Z_SYNC_FLUSH });
    expect([text, await send(asSent, 'deflate', body)]).toEqual([text, 413]);
  }
  // A parser that ran first has decompressed the body, and the header still names the encoding.
  for (const parser of [express.raw({ type: '*/*' }), express.text({ type: '*/*' })]) {
    for (const [encoding, encode] of [['gzip', zlib.gzipSync], ['deflate', zlib.deflateSync]]) {
      expect(await send(make(parser), encoding, encode(good))).toBe(200);
      expect(await send(make(parser), encoding, encode(bad))).toBe(403);
    }
  }
});

test('bodies the app has not parsed yet are read and checked', async () => {
  const { app, seen } = earlyApp();
  expect((await earlyPost(app, '/f').send({ q: attack })).status).toBe(403);
  expect((await earlyPost(app, '/f').type('form').send({ q: attack })).status).toBe(403);
  expect((await earlyPost(app, '/f').type('text/plain').send(JSON.stringify({ q: attack }))).status).toBe(403);
  const marked = Buffer.concat([Buffer.from([0xef, 0xbb, 0xbf]), Buffer.from(JSON.stringify({ q: attack }))]);
  expect((await earlyPost(app, '/f').set('Content-Type', 'text/plain').send(marked)).status).toBe(403);
  const options = request(app).options('/f').set('X-Forwarded-For', '203.0.113.240').set('Content-Type', 'text/plain');
  expect((await options.send(JSON.stringify({ q: attack }))).status).toBe(403);
  const padded = await earlyPost(app, '/f').send({ pad: 'a'.repeat(70000), q: attack });
  expect([padded.status, padded.body]).toEqual([413, { error: 'payload_inspection_limit' }]);
  expect((await earlyPost(app, '/f').send({ q: 'hello' })).body).toEqual({ q: 'hello' });
  expect((await earlyPost(app, '/f').type('form').send({ q: 'hello' })).body).toEqual({ q: 'hello' });
  expect(seen).toEqual(['hello', 'hello']);
});

test('a multipart text field after a large file is checked as the app reads it', async () => {
  const { app, seen } = earlyApp();
  const send = (value, pad) => earlyPost(app, '/upload').set('Content-Type', 'multipart/form-data; boundary=b0').send(multipartBody(value, pad));
  for (const pad of [65400, 70000, 3000000]) {
    const result = await send(attack, pad);
    expect([result.status, result.body]).toEqual([403, { error: 'sql_breakout_single_quote' }]);
  }
  expect((await send('hello', 70000)).body).toEqual({ q: 'hello' });
  expect(seen).toEqual(['hello']);
});

test('monitor mode reports a late multipart field and lets it through', async () => {
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  const { app } = earlyApp({ AIWAF_SQL_INJECTION_MODE: 'monitor' });
  const result = await earlyPost(app, '/upload').set('Content-Type', 'multipart/form-data; boundary="b0"').send(multipartBody(attack, 70000));
  expect(result.body).toEqual({ q: attack });
  expect(warn).toHaveBeenCalledWith({ event: 'aiwaf.payload', rule: 'sql_breakout_single_quote', mode: 'monitor' });
  warn.mockRestore();
});

const shapes = require('../../tests/fixtures/multipart_shape_cases.json');
const shaped = (body, pad) => Buffer.from(body.replace('{pad}', 'A'.repeat(pad)));

test('forms that parsers read differently are refused', async () => {
  const { app } = earlyApp();
  app.post('/raw', require('express').raw({ type: () => true, limit: '1mb' }), (req, res) => res.json({}));
  for (const pad of [10, 100000]) {
    for (const [name, type, body] of shapes.refused) {
      expect([name, [403, 413].includes((await earlyPost(app, '/upload').set('Content-Type', type).send(shaped(body, pad))).status)]).toEqual([name, true]);
    }
    for (const [name, type, body] of shapes.passed) {
      expect([name, (await earlyPost(app, '/upload').set('Content-Type', type).send(shaped(body, pad))).body]).toEqual([name, { q: 'hello' }]);
    }
  }
  const many = '--b0\r\nContent-Disposition: form-data; name=a\r\n\r\n\r\n'.repeat(1030) + '--b0--\r\n';
  expect((await earlyPost(app, '/upload').set('Content-Type', 'multipart/form-data; boundary=b0').send(Buffer.from(many))).status).toBe(413);
  const padded = JSON.stringify({ q: attack }) + ' '.repeat(70000);
  expect((await earlyPost(app, '/f').set('Content-Type', 'text/plain').send(padded)).status).toBe(413);
  expect((await earlyPost(app, '/f').set('Content-Type', 'text/plain').send('x'.repeat(70000))).status).toBe(200);
});

test('a raw multipart body read before AIWAF is checked by its own boundary', async () => {
  const app = express();
  app.use(express.raw({ type: () => true, limit: '1mb' }));
  app.use(aiwaf({ AIWAF_MIDDLEWARES: ['ip_keyword_block'], AIWAF_WASM_VALIDATION: false, AIWAF_EXEMPTIONS_DB: false }));
  app.post('/f', (req, res) => res.json({}));
  for (const [name, type, body] of shapes.refused) {
    expect([name, (await earlyPost(app, '/f').set('Content-Type', type).send(shaped(body, 10))).status >= 403]).toEqual([name, true]);
  }
  for (const [name, type, body] of shapes.passed) {
    expect([name, (await earlyPost(app, '/f').set('Content-Type', type).send(shaped(body, 10))).status]).toEqual([name, 200]);
  }
});

// formidable gives the app a part with a filename but no type as a text field.
const untypedForm = (value, headers = '', pad = 0) => Buffer.concat([
  Buffer.from('--b0\r\nContent-Disposition: form-data; name="f"; filename="a.bin"\r\nContent-Type: image/png\r\n\r\n'), Buffer.alloc(pad, 'A'),
  Buffer.from(`\r\n--b0\r\nContent-Disposition: form-data; name="q"; filename="x"\r\n${headers}\r\n`), Buffer.from(value), Buffer.from('\r\n--b0--\r\n')]);

test.each([true, false])('a file without a type is checked as the text field formidable reads (native %s)', async native => {
  const app = express();
  app.set('trust proxy', true);
  const { formidable } = require('formidable');
  app.use(aiwaf({ AIWAF_MIDDLEWARES: ['ip_keyword_block'], AIWAF_WASM_VALIDATION: false, AIWAF_EXEMPTIONS_DB: false,
    AIWAF_NATIVE_PIPELINE: native ? nativeMode() : false }));
  app.post('/f', (req, res) => formidable({}).parse(req, (error, fields) => { if (!res.headersSent) res.json({ q: fields?.q?.[0] }); }));
  const send = body => earlyPost(app, '/f').set('Content-Type', 'multipart/form-data; boundary=b0').send(body);
  for (const pad of [10, 100000]) {
    expect((await send(untypedForm(attack, '', pad))).status).toBe(403);
    expect((await send(untypedForm(attack, 'Content-Type: \r\n', pad))).status).toBe(403);
    expect((await send(untypedForm(attack, 'Content-Type: text/plain\r\nContent-Type: \r\n', pad))).status).toBe(403);
    expect((await send(untypedForm('x'.repeat(90000) + attack + ' '.repeat(50000), '', pad))).status).toBe(403);
    expect((await send(untypedForm('hello', '', pad))).body).toEqual({ q: 'hello' });
    // A large file of any type, and a file with a type whatever its content, still pass.
    expect((await send(untypedForm('ordinary words '.repeat(20000), '', pad))).status).toBe(200);
    expect((await send(untypedForm(attack, 'Content-Type: text/plain\r\n', pad))).status).toBe(200);
  }
});

// Zero bytes are ordinary in a file; the check refuses them anywhere else.
test.each([true, false])('binary files upload, and only their form can hold one (native %s)', async native => {
  const png = Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0x0d]), Buffer.alloc(40000, 0xff), Buffer.alloc(200, 0)]);
  const make = (...before) => {
    const app = express();
    app.set('trust proxy', true);
    app.use(...before, aiwaf({ AIWAF_MIDDLEWARES: ['ip_keyword_block'], AIWAF_WASM_VALIDATION: false, AIWAF_EXEMPTIONS_DB: false,
      AIWAF_NATIVE_PIPELINE: native ? nativeMode() : false }));
    app.post('/f', multer().any(), (req, res) => res.json({ size: req.files?.[0]?.size, q: req.body?.q }));
    return app;
  };
  const app = make();
  for (const file of [png, Buffer.concat([png, png, png])]) {
    expect((await earlyPost(app, '/f').field('q', 'caf\u00e9').attach('f', file, 'a.png')).body).toEqual({ size: file.length, q: 'caf\u00e9' });
    expect((await earlyPost(app, '/f').attach('f', file, 'a.png').field('q', attack)).status).toBe(403);
    expect((await earlyPost(app, '/f').attach('f', file, 'a.jsp')).status).toBe(403);
  }
  // A serialized Java object is still found in a file's bytes.
  if (native) expect((await earlyPost(app, '/f').attach('f', Buffer.from([0xac, 0xed, 0, 5, 0x73, 0x72, 0]), 'a.bin')).body).toEqual({ error: 'rce_serialized_object' });
  // A form left raw by an earlier parser.
  const raw = make(express.raw({ type: 'multipart/form-data' }));
  expect((await earlyPost(raw, '/f').attach('f', png, 'a.png')).status).not.toBe(403);
  // A value or body that only looks like a form is text to the application.
  const lookalike = '--b\r\nContent-Disposition: form-data; name="z"; filename="z"\r\n\r\n';
  expect((await earlyPost(app, '/f').send({ q: lookalike + attack })).status).toBe(403);
  expect((await earlyPost(app, '/f').set('Content-Type', 'application/json').send(JSON.stringify(lookalike + attack))).status).toBe(403);
  expect((await earlyPost(app, '/f').type('form').send(`${lookalike}&q=${encodeURIComponent(attack)}`)).status).toBe(403);
  expect((await earlyPost(make(express.text({ type: '*/*' })), '/f').type('text/plain').send(lookalike + attack)).status).toBe(403);
  expect((await earlyPost(app, '/f').field('q', lookalike + attack)).status).toBe(403);
  expect((await earlyPost(app, '/f').type('form').send('--note=hello&q=ordinary words')).status).toBe(200);
  const { inspectMessage } = require('../lib/webSocketGuard');
  expect(inspectMessage(lookalike + attack)).toMatchObject({ status: 403 });
  expect(inspectMessage('-- ordinary words')).toBeNull();
  // Compressed bodies.
  const zlib = require('zlib');
  const form = Buffer.from(`${lookalike}&q=${encodeURIComponent(attack)}`);
  for (const [encoding, body] of [['gzip', zlib.gzipSync(form)], ['br', zlib.brotliCompressSync(form)]]) {
    expect((await earlyPost(app, '/f').type('form').set('Content-Encoding', encoding).serialize(data => data).send(body)).status).toBeGreaterThanOrEqual(403);
  }
});

const markup = require('../../tests/fixtures/markup_cases.json');

test.each([true, false])('markup and character sets that hide an attack are caught (native %s)', async native => {
  const app = express();
  app.set('trust proxy', true);
  app.use(aiwaf({ AIWAF_MIDDLEWARES: ['ip_keyword_block'], AIWAF_WASM_VALIDATION: false, AIWAF_EXEMPTIONS_DB: false, MAX_REQ: 100000, FLOOD_REQ: 100000,
    AIWAF_NATIVE_PIPELINE: native ? nativeMode() : false }));
  app.post('/j', express.json(), (req, res) => res.json({ q: req.body.q }));
  app.post('/raw', express.raw({ type: '*/*' }), (req, res) => res.json({ ok: 1 }));
  let ip = 0;
  const send = (path, type, body) => request(app).post(path).set('X-Forwarded-For', `10.${native ? 1 : 2}.${process.pid % 250}.${++ip}`)
    .set('Content-Type', type).serialize(data => data).send(body);
  for (const [name, value] of Object.entries(markup.attacks)) {
    expect([name, (await send('/j', 'application/json', JSON.stringify({ q: value }))).status]).toEqual([name, 403]);
    expect([name, (await send('/raw', 'application/xml', value)).status]).toEqual([name, 403]);
  }
  for (const [name, value] of Object.entries(markup.refused)) {
    expect([name, (await send('/raw', 'application/xml', value)).status >= 403]).toEqual([name, true]);
  }
  if (!native) for (const [name, value] of Object.entries(markup.ordinary)) {
    expect([name, (await send('/j', 'application/json', JSON.stringify({ q: value }))).body.q]).toEqual([name, value]);
  }
  for (const [type, refused] of markup.charsets) {
    const status = (await send('/raw', type, type.includes('xml') ? '<a>x</a>' : '{"q":"x"}')).status;
    expect([type, status]).toEqual([type, refused ? 413 : 200]);
  }
  // body-parser decodes both of these, and the second starts with an encoded brace.
  const utf7 = attack.replace("'", '+ACc-').replace('--', '+AC0ALQ-');
  expect((await send('/j', 'application/json; charset=utf-7', `{"q":"${utf7}"}`)).status).toBe(413);
  const wide = Buffer.from(JSON.stringify({ q: attack }), 'utf16le').swap16();
  expect((await send('/raw', 'text/plain; charset=utf-16be', wide)).status).toBe(403);
});

test.each([true, false])('bodies in East Asian character sets are checked as they are decoded (native %s)', async native => {
  const app = express();
  app.set('trust proxy', true);
  if (native === false) app.use('/parsed', express.raw({ type: '*/*' }));
  app.use(aiwaf({ AIWAF_MIDDLEWARES: ['ip_keyword_block'], AIWAF_WASM_VALIDATION: false, AIWAF_EXEMPTIONS_DB: false, MAX_REQ: 100000, FLOOD_REQ: 100000,
    AIWAF_NATIVE_PIPELINE: native ? nativeMode() : false }));
  app.post(['/raw', '/parsed'], express.raw({ type: '*/*' }), (req, res) => res.json({ body: req.body.toString('base64') }));
  let ip = 0;
  const send = (path, type, body, headers = {}) => request(app).post(path).set('X-Forwarded-For', `10.${native ? 3 : 4}.${process.pid % 250}.${++ip}`)
    .set('Content-Type', type).set(headers).serialize(data => data).send(body);
  for (const [name, type, body, outcome] of [...markup.encoded, ...markup.split]) {
    for (const path of ['/raw', '/parsed']) {
      const response = await send(path, type, Buffer.from(body, 'base64'));
      expect([name, path, response.status]).toEqual([name, path, { attack: 403, refused: 413, ordinary: 200 }[outcome]]);
      if (outcome === 'ordinary') expect(response.body.body).toBe(body);
    }
  }
  // The decoded text takes more bytes than the body.
  const large = Buffer.concat([Buffer.from('{"q":"'), Buffer.alloc(native ? 40000 : 60000, Buffer.from([0xba, 0xba])), Buffer.from('"}')]);
  expect((await send('/raw', 'application/json; charset=gbk', large)).status).toBe(200);
  expect((await send('/raw', 'application/json; charset=gbk', Buffer.concat([large, large]))).status).toBe(413);
  // Compressed, or in a multipart form, it can't be read.
  const zipped = require('zlib').gzipSync(Buffer.from('{"q":"x"}'));
  expect((await send('/raw', 'application/json; charset=gbk', zipped, { 'Content-Encoding': 'gzip' })).status).toBe(413);
  expect((await send('/raw', 'multipart/form-data; boundary=b; charset=gbk',
    Buffer.from('--b\r\nContent-Disposition: form-data; name="q"\r\n\r\nx\r\n--b--\r\n'))).status).toBe(413);
});

test('an engine without the character set check refuses the unusual ones', () => {
  const { unreadableCharset, readBody } = require('../lib/bodyPeek');
  const wasmChecks = require('../lib/wasmChecks');
  const engine = jest.spyOn(wasmChecks, 'loadedModule').mockReturnValue(null);
  try {
    const refused = type => unreadableCharset({ headers: { 'content-type': type } });
    for (const type of ['application/json', 'application/json; charset=UTF-8', 'text/xml;charset="utf-8"; x=1']) expect([type, refused(type)]).toEqual([type, false]);
    for (const type of ['application/json; charset=gbk', 'application/json; charset=utf-8; charset=utf-7', "text/xml; charset*=utf-8''utf-7"]) {
      expect([type, refused(type)]).toEqual([type, true]);
    }
    const body = Buffer.from('{}');
    expect(readBody({ headers: {} }, body)).toEqual([body]);
  } finally { engine.mockRestore(); }
});

test.each([true, false])('whitespace before a JSON body of another type does not hide it (native %s)', async native => {
  const app = express();
  app.set('trust proxy', true);
  app.use(aiwaf({ AIWAF_MIDDLEWARES: ['ip_keyword_block'], AIWAF_WASM_VALIDATION: false, AIWAF_EXEMPTIONS_DB: false, MAX_REQ: 100000, FLOOD_REQ: 100000,
    AIWAF_NATIVE_PIPELINE: native ? nativeMode() : false }));
  app.post('/raw', express.raw({ type: '*/*', limit: '1mb' }), (req, res) => res.json({ ok: 1 }));
  const json = JSON.stringify({ q: attack });
  const cases = [[' '.repeat(70) + json, 403], ['\r\n\t '.repeat(500) + json, 403], [' '.repeat(70000) + json, 413],
    [`${' '.repeat(70)}{"q":"hello"}`, 200], [`${' '.repeat(70)}plain words`, 200], ['\0'.repeat(70000), 200]];
  for (const [n, [body, status]] of cases.entries()) {
    const response = await request(app).post('/raw').set('X-Forwarded-For', `10.${native ? 3 : 4}.${process.pid % 250}.${n + 1}`)
      .set('Content-Type', 'text/plain').send(body);
    expect([n, response.status]).toEqual([n, status]);
  }
});
