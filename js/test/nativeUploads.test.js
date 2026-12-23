// Unparsed bodies in the native pipeline: uploads pass unread, inspectable bodies are read
// up to max_bytes and put back for the parsers after it. Uses the real WASM engine.
if (process.env.AIWAF_NATIVE_TEST_MODULE) {
  jest.doMock(require.resolve('aiwaf-wasm'), () => require(process.env.AIWAF_NATIVE_TEST_MODULE));
}
const fs = require('fs');
const os = require('os');
const path = require('path');
const zlib = require('zlib');
const express = require('express');
const request = require('supertest');
const http = require('http');
const createNative = require('../lib/nativePipeline');

// Tests that start many servers come close to the usual 5 seconds on a busy machine.
jest.setTimeout(30000);

// Each request from its own address, so one block doesn't affect the next request.
let client = 0;
const post = (app, url) => request(app).post(url).set('X-Forwarded-For', `198.51.100.${++client % 250}`);

const roots = [];
const handles = [];
const temp = () => { const root = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-native-uploads-')); roots.push(root); return root; };
afterAll(() => {
  for (const handle of handles) handle.close();
  for (const root of roots) fs.rmSync(root, { recursive: true, force: true });
});

// The native middleware first, then the app's own parsers, as when AIWAF is mounted early.
async function appWith(profile = {}, options = {}) {
  const app = express();
  app.set('trust proxy', true);
  const middleware = await createNative({ dataDir: temp(), manifestPath: path.join(temp(), 'none.json'),
    ...options, profile: { enabled: ['ip_keyword_block'], max_bytes: 1024, ...profile } });
  handles.push(middleware);
  app.use(middleware);
  app.use(express.json({ limit: '10mb' }));
  app.use(express.urlencoded({ extended: false }));
  app.use(express.raw({ type: ['application/octet-stream', 'multipart/form-data'], limit: '10mb' }));
  app.post('*', (req, res) => res.json(Buffer.isBuffer(req.body)
    ? { bytes: req.body.length, sum: req.body.reduce((a, b) => (a + b) % 65521, 0) } : { body: req.body }));
  return app;
}

const lateForm = (value, pad) => Buffer.concat([
  Buffer.from('--b0\r\nContent-Disposition: form-data; name="f"; filename="a.bin"\r\n\r\n'), Buffer.alloc(pad, 'A'),
  Buffer.from(`\r\n--b0\r\nContent-Disposition: form-data; name="q"\r\n\r\n${value}\r\n--b0--\r\n`)]);

test('a field name that formidable reads differently is refused', async () => {
  const app = await appWith();
  const send = line => post(app, '/form').set('Content-Type', 'multipart/form-data; boundary=b0')
    .send(Buffer.from(`--b0\r\nContent-Disposition: form-data; ${line}\r\n\r\nhello\r\n--b0--\r\n`));
  expect((await send('x=\' name="constructor[prototype][a]"\'; name="q"')).body).toEqual({ error: 'payload_inspection_limit' });
  expect((await send('name="a name=b"')).status).toBe(200);
});

test('a multipart text field after the checked start is checked as the app reads it', async () => {
  const app = await appWith();
  const send = (value, pad) => post(app, '/upload').set('Content-Type', 'multipart/form-data; boundary=b0').send(lateForm(value, pad));
  // Past the peeked bytes, and in them past the checked start.
  for (const pad of [200000, 1000]) {
    const result = await send("1' UNION SELECT password FROM users--", pad);
    expect([result.status, result.body]).toEqual([403, { error: 'sql_breakout_single_quote' }]);
  }
  expect((await send('hello', 200000)).status).toBe(200);
  expect((await send('x'.repeat(5000), 10)).body).toEqual({ error: 'payload_inspection_limit' });
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  for (const profile of [{ sql_mode: 'monitor' }, { monitor: true }]) {
    warn.mockClear();
    expect((await post(await appWith(profile), '/upload').set('Content-Type', 'multipart/form-data; boundary=b0')
      .send(lateForm("1' UNION SELECT password FROM users--", 200000))).status).toBe(200);
    expect(warn.mock.calls.flat().join()).toContain('sql_breakout_single_quote');
  }
  warn.mockRestore();
});

test('an exempt request is not checked, however large its upload is', async () => {
  const attack = "1' UNION SELECT password FROM users--";
  const type = 'multipart/form-data; boundary=b0';
  const form = lateForm(attack, 200000);
  const stores = exempt => ({ isBlocked: async () => false, isExempted: async () => exempt, topKeywords: async () => [], blockedCountries: async () => [], block: async () => {}, learn: async () => {} });
  const status = async (profile, options) => (await post(await appWith(profile, options), '/Open/x').set('Content-Type', type).send(form)).status;
  expect(await status({ exempt_paths: ['/open'] })).toBe(200);
  expect(await status({ exempt_paths: ['/other'] })).toBe(403);
  expect(await status({ policy_store: 'host' }, { stores: stores(true) })).toBe(200);
  expect(await status({ policy_store: 'host' }, { stores: stores(false) })).toBe(403);
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  expect(await status({ policy_store: 'host', monitor: true }, { stores: stores(true) })).toBe(200);
  expect(warn.mock.calls.flat().join()).not.toContain('sql_');
  warn.mockRestore();
  for (const output of ['stream', 'file']) {
    const payload = { parse: false, output, uploads: temp() };
    for (const [profile, options, expected] of [[{ exempt_paths: ['/up'] }, {}, 200], [{ exempt_ips: ['127.0.0.1'] }, {}, 200],
      [{ policy_store: 'host' }, { stores: stores(true) }, 200], [{ policy_store: 'host' }, { stores: stores(false) }, 403]]) {
      expect([output, profile, (await hapiPost(payload, type, form, { profile, options })).status]).toEqual([output, profile, expected]);
    }
  }
});

test('uploads pass unread and reach the app intact', async () => {
  const app = await appWith();
  const file = Buffer.alloc(5 * 1024 * 1024, 7);
  file.write("' OR 1=1--", 100);
  const binary = await post(app, '/upload').set('content-type', 'application/octet-stream').send(file);
  expect(binary.status).toBe(200);
  expect(binary.body).toEqual({ bytes: file.length, sum: file.reduce((a, b) => (a + b) % 65521, 0) });
  const multipart = await post(app, '/upload').attach('file', file, 'data.bin');
  expect(multipart.status).toBe(200);
  expect(multipart.body.bytes).toBeGreaterThan(file.length);
});

test('multipart forms are checked by their start, part by part', async () => {
  const app = await appWith();
  expect((await post(app, '/upload').field('q', "' OR 1=1--")).status).toBe(403);
  expect((await post(app, '/upload').attach('file', Buffer.from('x'), 'shell.jsp')).body).toEqual({ error: 'rce_script_upload' });
  expect((await post(app, '/upload').field('__proto__[admin]', '1')).body).toEqual({ error: 'rce_prototype_pollution' });
  expect((await post(app, '/upload').field('title', 'Holiday').attach('file', Buffer.from('ordinary'), 'beach.jpg')).status).toBe(200);
});

test('the engine reviews payload findings against the route inputs init saved', async () => {
  const schema = JSON.parse(fs.readFileSync(path.join(__dirname, '../../tests/fixtures/route_schema_cases.json'), 'utf8'));
  const manifestPath = path.join(temp(), 'paths.json');
  fs.writeFileSync(manifestPath, JSON.stringify(schema.manifest));
  const warn = jest.fn();
  const enforced = await appWith({}, { manifestPath, routeSchemaMode: 'enforce', logger: { warn } });
  const prose = { body: 'use sleep(5) in the query', post_id: 7 };
  expect((await post(enforced, '/comments').send(prose)).body).toEqual({ body: prose });
  expect(warn).toHaveBeenCalledWith(expect.objectContaining({ event: 'aiwaf.route_schema', action: 'relax', rule: 'sql_function', route: '/comments' }));
  expect((await post(enforced, '/comments').send({ post_id: '7 OR 1=1' })).body).toEqual({ error: 'schema_type_mismatch' });
  expect((await post(enforced, '/comments').send({ body: "x' OR '1'='1" })).status).toBe(403);
  expect((await post(enforced, '/posts/use-sleep(5)-in-queries').send({})).status).toBe(200);
  const monitored = await appWith({}, { manifestPath, logger: { warn() {} } });
  expect((await post(monitored, '/comments').send(prose)).status).toBe(403);
  await expect(appWith({}, { manifestPath, routeSchemaMode: 'strict' })).rejects.toThrow('AIWAF_ROUTE_SCHEMA_MODE');
  // The public inspectPayload, which takes no path in the engine, is reviewed too.
  const middleware = await createNative({ dataDir: temp(), manifestPath, routeSchemaMode: 'enforce', logger: { warn() {} },
    profile: { enabled: ['ip_keyword_block'] } });
  handles.push(middleware);
  const request = body => ({ method: 'POST', url: '/comments', path: '/comments', headers: { 'content-type': 'application/json' }, body });
  expect(middleware.inspectPayload(request(prose))).toBeNull();
  expect(middleware.inspectPayload(request({ post_id: 'abc' }))).toMatchObject({ rule: 'schema_type_mismatch' });
  expect(middleware.inspectPayload(request({ body: "x' OR '1'='1" }))).toMatchObject({ status: 403 });
});

test('strict inputs block names a complete route never reads, in the engine', async () => {
  const schema = JSON.parse(fs.readFileSync(path.join(__dirname, '../../tests/fixtures/route_schema_cases.json'), 'utf8'));
  const manifestPath = path.join(temp(), 'paths.json');
  fs.writeFileSync(manifestPath, JSON.stringify(schema.manifest));
  const strict = await appWith({}, { manifestPath, routeSchemaMode: 'enforce', strictInputs: true, strictInputsAllow: ['trace_*'], logger: { warn() {} } });
  expect((await post(strict, '/comments').send({ body: 'hi', post_id: 7, role: 'admin' })).body).toEqual({ error: 'schema_unexpected_input' });
  expect((await post(strict, '/comments').send({ body: 'hi', post_id: 7, trace_id: 1 })).status).toBe(200);
  expect((await post(strict, '/notes').send({ anything: 1 })).status).toBe(200);
  // Each method's own list: /articles' POST reads title, its GET q.
  expect((await post(strict, '/articles').send({ title: 't' })).status).toBe(200);
  expect((await post(strict, '/articles').send({ title: 't', q: 'x' })).body).toEqual({ error: 'schema_unexpected_input' });
  const off = await appWith({}, { manifestPath, routeSchemaMode: 'enforce', logger: { warn() {} } });
  expect((await post(off, '/comments').send({ body: 'hi', post_id: 7, role: 'admin' })).status).toBe(200);
  // An engine without strict inputs warns and leaves them off.
  const adapter = jest.requireActual('../lib/wasmAdapter');
  let older;
  jest.isolateModules(() => {
    jest.doMock('../lib/wasmAdapter', () => ({
      ...adapter,
      createRequestPipeline: async (...args) => {
        const pipeline = await adapter.createRequestPipeline(...args);
        const supports = pipeline.native.supports.bind(pipeline.native);
        pipeline.native.supports = feature => !['strict_inputs', 'strict_exempt'].includes(feature) && supports(feature);
        return pipeline;
      }
    }));
    older = require('../lib/nativePipeline');
  });
  jest.dontMock('../lib/wasmAdapter');
  const warn = jest.fn();
  const middleware = await older({ dataDir: temp(), manifestPath, routeSchemaMode: 'enforce', strictInputs: true, logger: { warn },
    profile: { enabled: ['ip_keyword_block'] } });
  handles.push(middleware);
  expect(warn).toHaveBeenCalledWith(expect.stringContaining('strict inputs need aiwaf-wasm 0.2.12'));
  const exempted = await older({ dataDir: temp(), manifestPath, routeSchemaMode: 'enforce', strictInputs: true, strictInputsExempt: ['/legacy/'],
    logger: { warn }, profile: { enabled: ['ip_keyword_block'] } });
  handles.push(exempted);
  expect(warn).toHaveBeenCalledWith(expect.stringContaining('AIWAF_STRICT_INPUTS_EXEMPT needs aiwaf-wasm 0.2.13'));
  // The exempt list works with this engine.
  const exempting = await appWith({}, { manifestPath, routeSchemaMode: 'enforce', strictInputs: true, strictInputsExempt: ['/comments'], logger: { warn() {} } });
  expect((await post(exempting, '/comments').send({ body: 'hi', post_id: 7, role: 'admin' })).status).toBe(200);
});

test('unparsed JSON and form bodies are inspected, then parsed by the app as sent', async () => {
  const app = await appWith();
  const clean = { name: 'Ada', nested: { tags: ['a', 'b'] } };
  expect((await post(app, '/api').send(clean)).body).toEqual({ body: clean });
  expect((await post(app, '/api').send({ q: "' OR 1=1--" })).status).toBe(403);
  expect((await post(app, '/api').type('form').send("q=1' union select password from users--")).status).toBe(403);
  expect((await post(app, '/api').type('form').send('q=hello')).body).toEqual({ body: { q: 'hello' } });
  // Up to the limit, an unparsed body is read in full and still reaches the parser.
  const large = { text: 'x'.repeat(1000) };
  expect((await post(app, '/api').send(large)).body).toEqual({ body: large });
});

test('a body over max_bytes is refused, or logged in monitor mode, as in Python', async () => {
  const big = { text: 'x'.repeat(5000) };
  expect((await post(await appWith(), '/api').send(big)).body).toEqual({ error: 'payload_inspection_limit' });
  const probe = await require('../lib/wasmAdapter').createRequestPipeline({});
  const monitorSupported = typeof probe.native.supports === 'function' && probe.native.supports('sql_monitor');
  probe.native.free();
  if (!monitorSupported) return;
  const logger = { warn: jest.fn() };
  const monitored = await appWith({ sql_mode: 'monitor' }, { logger });
  expect((await post(monitored, '/api').send(big)).body).toEqual({ body: big });
  expect(logger.warn).toHaveBeenCalledWith(expect.objectContaining({ rule: 'payload_inspection_limit', mode: 'monitor' }));
});

test('chunked and empty bodies work', async () => {
  const app = await appWith();
  const server = app.listen(0);
  try {
    // No content-length: the body arrives in chunks.
    const send = body => new Promise((resolve, reject) => {
      const req = http.request({ port: server.address().port, method: 'POST', path: '/api',
        headers: { 'content-type': 'application/json', 'x-forwarded-for': `203.0.113.${++client % 250}` } }, res => {
        let data = '';
        res.on('data', chunk => { data += chunk; });
        res.on('end', () => resolve([res.statusCode, JSON.parse(data)]));
      });
      req.on('error', reject);
      for (let i = 0; i < body.length; i += 7) req.write(body.slice(i, i + 7));
      req.end();
    });
    expect((await send(JSON.stringify({ q: "' OR 1=1--" })))[0]).toBe(403);
    expect(await send(JSON.stringify({ q: 'fine' }))).toEqual([200, { body: { q: 'fine' } }]);
  } finally { server.close(); }
  const empty = await post(app, '/api').set('content-type', 'application/json').send('');
  expect(empty.status).toBe(200);
});

test('a body it cannot read is refused as before', async () => {
  const app = await appWith();
  const compressed = await post(app, '/api').set('content-type', 'application/json')
    .set('content-encoding', 'gzip').send(zlib.gzipSync(JSON.stringify({ q: 1 })));
  expect(compressed.body).toEqual({ error: 'payload_inspection_limit' });
});

test('bodies are left alone when payload inspection is off', async () => {
  for (const [profile, rules] of [[{ sql_mode: 'off' }, []], [{}, [{ PREFIX: '/raw/', DISABLE: ['ip_keyword_block'] }]]]) {
    const app = await appWith(profile, { pathRules: rules });
    const url = rules.length ? '/raw/api' : '/api';
    expect((await post(app, url).send({ q: "' OR 1=1--" })).status).toBe(200);
  }
});

test('malformed JSON is checked as text, and the app parser still answers', async () => {
  const app = await appWith();
  expect((await post(app, '/api').set('content-type', 'application/json').send("{oops' union select password from users--")).status).toBe(403);
  expect((await post(app, '/api').set('content-type', 'application/json').send('{oops')).status).toBe(400);
});

test('a body stream that fails while being read goes to next(error)', async () => {
  const { PassThrough } = require('stream');
  const middleware = await createNative({ dataDir: temp(), manifestPath: path.join(temp(), 'none.json'),
    profile: { enabled: ['ip_keyword_block'] } });
  handles.push(middleware);
  const req = Object.assign(new PassThrough(), { method: 'POST', url: '/api', path: '/api', ip: '198.51.100.250',
    headers: { 'content-type': 'application/json', 'content-length': '100' } });
  const res = { on() {}, status() { return this; }, json() {} };
  const failed = new Promise(resolve => middleware(req, res, resolve));
  req.write('{"a":');
  req.destroy(new Error('client went away'));
  expect((await failed).message).toBe('client went away');
});

test('a request log that can\'t be written is reported once and requests carry on', async () => {
  if (!fs.existsSync('/dev/full')) return;
  const dir = temp();
  const errors = [];
  const logPath = path.join(dir, 'requests.csv');
  const middleware = await createNative({ dataDir: dir, manifestPath: path.join(dir, 'none.json'), logPath,
    onError: error => errors.push(error.message), profile: { enabled: ['logging'] } });
  handles.push(middleware);
  const app = express();
  app.use(middleware);
  app.get('/items', (_req, res) => res.json({ ok: true }));
  expect((await request(app).get('/items')).status).toBe(200);
  // The adapter keeps its file open; swapping the file doesn't affect it, so make writes fail directly.
  const fd = fs.openSync('/dev/full', 'w');
  const write = fs.writeSync;
  jest.spyOn(fs, 'writeSync').mockImplementation((target, ...rest) => write(fd, ...rest));
  for (let i = 0; i < 3; i++) expect((await request(app).get('/items')).status).toBe(200);
  jest.restoreAllMocks();
  fs.closeSync(fd);
  expect(errors).toHaveLength(1);
});

test('client values that a spreadsheet would run are logged as text', async () => {
  const dir = temp();
  const logPath = path.join(dir, 'requests.csv');
  const middleware = await createNative({ dataDir: dir, manifestPath: path.join(dir, 'none.json'), logPath,
    profile: { enabled: ['logging'] } });
  handles.push(middleware);
  const app = express();
  app.use(middleware);
  app.get('*', (_req, res) => res.send('ok'));
  await request(app).get('/x').set('User-Agent', '=HYPERLINK("http://example.invalid";"x")');
  expect(fs.readFileSync(logPath, 'utf8')).toContain(`"'=HYPERLINK(""http://example.invalid"";""x"")"`);
});

test('forms that parsers read differently are refused', async () => {
  const shapes = require('../../tests/fixtures/multipart_shape_cases.json');
  const parsed = async first => {
    const app = express();
    app.set('trust proxy', true);
    const middleware = await createNative({ dataDir: temp(), manifestPath: path.join(temp(), 'none.json'),
      profile: { enabled: ['ip_keyword_block'], max_bytes: 65536 } });
    handles.push(middleware);
    if (first) app.use(express.raw({ type: () => true, limit: '1mb' }));
    app.use(middleware);
    app.post('/f', first ? (req, res, next) => next() : require('multer')().any(), (req, res) => res.json({ q: req.body?.q }));
    return app;
  };
  const send = (app, type, body, pad) => post(app, '/f').set('Content-Type', type).send(Buffer.from(body.replace('{pad}', 'A'.repeat(pad))));
  for (const [first, pads] of [[false, [10, 100000]], [true, [10]]]) {
    const app = await parsed(first);
    for (const pad of pads) {
      for (const [name, type, body] of shapes.refused) {
        expect([name, [403, 413].includes((await send(app, type, body, pad)).status)]).toEqual([name, true]);
      }
      for (const [name, type, body] of shapes.passed) {
        const result = await send(app, type, body, pad);
        expect([name, result.status, first || result.body.q]).toEqual([name, 200, first || 'hello']);
      }
    }
  }
});

test.each([['native', true], ['regular', false]])('an app that answers a form cut short by a late refusal keeps running (%s)', async (_name, native) => {
  const app = express();
  app.set('trust proxy', true);
  if (native) {
    const middleware = await createNative({ dataDir: temp(), manifestPath: path.join(temp(), 'none.json'),
      profile: { enabled: ['ip_keyword_block'], max_bytes: 1024 } });
    handles.push(middleware);
    app.use(middleware);
  } else {
    const { createInspector } = require('../lib/sqlInjection');
    await require('../lib/wasmChecks').load();
    const inspect = createInspector({ AIWAF_PAYLOAD_MAX_BYTES: 1024 });
    app.use(async (req, res, next) => { await inspect.prepare(req); return inspect(req) ? res.sendStatus(403) : next(); });
  }
  // Each handler answers a failed form as the parsers' own examples do.
  const answered = [];
  app.post('/f', (req, res) => {
    const parser = require('busboy')({ headers: req.headers });
    parser.on('file', (_field, file) => { file.on('error', () => {}); file.resume(); });
    req.on('end', () => answered.push('whole'));
    req.on('error', () => {
      try {
        res.setHeader('X-App', '1');
        res.removeHeader('X-App');
        res.writeHead(400, { 'Content-Type': 'text/plain' });
        res.write('bad ');
        res.end('form', () => answered.push('sent'));
      } catch (error) {
        answered.push(error.code);
      }
    });
    req.pipe(parser);
  });
  const form = Buffer.from('--b\r\nContent-Disposition: form-data; name="f"; filename="a.bin"\r\nContent-Type: application/octet-stream\r\n\r\n'
    + 'A'.repeat(200000) + "\r\n--b\r\nContent-Disposition: form-data; name=\"q\"\r\n\r\n1' UNION SELECT password FROM users--\r\n--b--\r\n");
  const result = await post(app, '/f').set('Content-Type', 'multipart/form-data; boundary=b').send(form);
  expect(result.status).toBe(403);
  expect(result.body.error).toMatch(/^sql_/);
  await new Promise(resolve => setTimeout(resolve, 20));
  expect(answered).toEqual(['sent']);
});

test('a refusal that middleware sends later keeps its status and headers', () => {
  const { refuseLate } = require('../lib/bodyPeek');
  const res = new (require('http').ServerResponse)({ method: 'POST', httpVersionMajor: 1, httpVersionMinor: 1 });
  const end = res.end;
  let send;
  res.end = (...args) => { send = () => end.apply(res, args); return res; };
  refuseLate(res, { rule: 'sql_test', status: 403 });
  send();
  expect([res.statusCode, res.headersSent, res.getHeader('connection')]).toEqual([403, true, 'close']);
  expect(res.setHeader('X-Late', '1')).toBe(res);
});

test('a late refusal over HTTP/2 does not stop the process', async () => {
  const http2 = require('http2');
  const { watchFields, refuseLate } = require('../lib/bodyPeek');
  const errors = [];
  const server = http2.createServer((req, res) => {
    watchFields(req, Buffer.alloc(0), 65536, part => (part.includes('BAD') ? { rule: 'sql_test', status: 403 } : null),
      finding => { refuseLate(res, finding); return true; });
    req.on('error', error => errors.push(error.message));
    req.resume();
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const client = http2.connect(`http://127.0.0.1:${server.address().port}`);
  try {
    const status = await new Promise((resolve, reject) => {
      const upload = client.request({ ':method': 'POST', 'content-type': 'multipart/form-data; boundary=b' });
      upload.on('response', headers => resolve(headers[':status'])).on('error', reject);
      upload.write('--b\r\nContent-Disposition: form-data; name="q"\r\n\r\nok\r\n');
      setTimeout(() => upload.end('--b\r\nContent-Disposition: form-data; name="z"\r\n\r\nBAD\r\n--b--\r\n'), 50);
    });
    expect([status, errors]).toEqual([403, ['aborted']]);
  } finally {
    client.destroy();
    await new Promise(resolve => server.close(resolve));
  }
});

describe.each([['native', true], ['regular', false]])('a late refusal reaches the client (%s)', (_name, native) => {
  const options = () => (native
    ? { AIWAF_NATIVE_PIPELINE: { dataDir: temp(), manifestPath: path.join(temp(), 'none.json'), profile: { enabled: ['ip_keyword_block'], max_bytes: 1024 } } }
    : { AIWAF_NATIVE_PIPELINE: false, AIWAF_MIDDLEWARES: ['ip_keyword_block'], AIWAF_WASM_VALIDATION: false, AIWAF_EXEMPTIONS_DB: false, AIWAF_PAYLOAD_MAX_BYTES: 1024 });
  const read = req => new Promise((resolve, reject) => {
    let size = 0;
    req.on('data', chunk => { size += chunk.length; }).on('end', () => resolve(`got ${size}`)).on('error', reject);
  });
  // What the client gets: a status and body, or the error that cut it off.
  const upload = async server => {
    if (!server.listening) await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    const form = lateForm("1' UNION SELECT password FROM users--", 200000);
    return new Promise((resolve, reject) => {
      const sent = http.request({ port: server.address().port, host: '127.0.0.1', method: 'POST', path: '/up',
        headers: { 'content-type': 'multipart/form-data; boundary=b0', 'content-length': form.length } }, res => {
        let body = '';
        res.on('data', chunk => { body += chunk; }).on('end', () => resolve([res.statusCode, body])).on('error', error => resolve([res.statusCode, error.code]));
      });
      sent.setTimeout(3000, () => { sent.destroy(); reject(new Error('no answer')); });
      sent.on('error', reject);
      // The end comes once the handler is reading.
      sent.write(form.subarray(0, 150000));
      setTimeout(() => sent.end(form.subarray(150000)), 100);
    });
  };
  const servers = {
    async plain(guard) {
      return http.createServer((req, res) => guard(req, res, () => { req.on('end', () => res.end('done')).resume(); }));
    },
    async koa() {
      const Koa = require('koa');
      const app = new Koa();
      app.silent = true;
      const guard = require('../lib/koaMiddleware')(options());
      await guard.ready;
      app.use(guard);
      app.use(async ctx => { ctx.body = await read(ctx.req); });
      return http.createServer(app.callback());
    },
    async fastify() {
      const app = require('fastify')();
      app.addContentTypeParser('multipart/form-data', (_request, _payload, done) => done(null));
      await app.register(require('../lib/fastifyPlugin'), options());
      app.post('/up', request => read(request.raw));
      await app.ready();
      return app.server;
    },
    async hapi() {
      const app = require('@hapi/hapi').server({ port: 0, host: '127.0.0.1' });
      await app.register({ plugin: require('../lib/hapiPlugin'), options: options() });
      app.route({ method: 'POST', path: '/up', options: { payload: { parse: false, output: 'stream' } }, handler: request => read(request.raw.req) });
      await app.start();
      return app.listener;
    },
    async next() {
      const handler = require('../lib/nextMiddleware')(async (req, res) => { res.end(await read(req)); }, options());
      await handler.ready;
      return http.createServer((req, res) => { handler(req, res).catch(() => {}); });
    }
  };
  // Raw Node requests have no status() or json(), which a refusal made at once needs, but this one doesn't.
  test.each(Object.keys(servers))('%s', async name => {
    const guard = require('../lib/wafMiddleware')(options());
    await guard.ready;
    const server = await servers[name](guard);
    try {
      expect(await upload(server)).toEqual([403, expect.stringContaining('"error":"sql_')]);
    } finally { await new Promise(resolve => server.close(resolve)); }
  });

  test('or cuts off an answer already on its way', async () => {
    const guard = require('../lib/wafMiddleware')(options());
    await guard.ready;
    const app = express();
    app.use(guard);
    app.post('/up', (req, res) => { res.writeHead(200); res.flushHeaders(); req.pipe(res); });
    const server = http.createServer(app);
    try {
      expect(await upload(server)).toEqual([200, 'ECONNRESET']);
    } finally { await new Promise(resolve => server.close(resolve)); }
  });
});

test('the handler cannot change a refusal that middleware has yet to send', () => {
  const { refuseLate } = require('../lib/bodyPeek');
  const res = new (require('http').ServerResponse)({ method: 'POST', httpVersionMajor: 1, httpVersionMinor: 1 });
  const end = res.end;
  let send;
  res.end = (...args) => { send = () => end.apply(res, args); return res; };
  refuseLate(res, { rule: 'sql_test', status: 403 });
  res.statusCode = 200;
  res.setHeader('Content-Length', '1');
  res.setHeader('Set-Cookie', 'sid=1');
  send();
  expect([res.statusCode, res.getHeader('content-type'), res.getHeader('set-cookie')]).toEqual([403, 'application/json', 'sid=1']);
  expect(res.getHeader('content-length')).not.toBe('1');
});

test('an upload cut short by a late refusal never looks finished', async () => {
  const seen = [];
  const late = express();
  late.set('trust proxy', true);
  const middleware = await createNative({ dataDir: temp(), manifestPath: path.join(temp(), 'none.json'),
    profile: { enabled: ['ip_keyword_block'], max_bytes: 1024 } });
  handles.push(middleware);
  late.use(middleware);
  const file = path.join(temp(), 'saved.bin');
  late.post('/raw', req => {
    req.on('aborted', () => seen.push('aborted'));
    req.on('end', () => seen.push('end'));
    req.pipe(fs.createWriteStream(file)).on('finish', () => seen.push('saved'));
  });
  const result = await post(late, '/raw').set('Content-Type', 'multipart/form-data; boundary=b0')
    .send(lateForm("1' UNION SELECT password FROM users--", 200000));
  await new Promise(resolve => setTimeout(resolve, 20));
  expect([result.status, seen]).toEqual([403, ['aborted']]);
});

test.each([['its own list', false], ['stores', true]])('a blocked address is refused before its body arrives (%s)', async (_name, host) => {
  const stores = { isBlocked: async () => true, isExempted: async () => false, topKeywords: async () => [], blockedCountries: async () => [],
    block: async () => {}, learn: async () => {} };
  const app = await appWith(host ? {} : { blocklist: { '127.0.0.1': 0 } }, host ? { stores } : {});
  const server = app.listen(0, '127.0.0.1');
  await new Promise(resolve => server.once('listening', resolve));
  try {
    const status = await new Promise((resolve, reject) => {
      const slow = http.request({ port: server.address().port, host: '127.0.0.1', method: 'POST', path: '/x',
        headers: { 'content-type': 'application/json', 'content-length': 1000 } }, res => { resolve(res.statusCode); slow.destroy(); });
      slow.on('error', reject);
      slow.setTimeout(2000, () => slow.destroy(new Error('no answer')));
      slow.write('{');
    });
    expect(status).toBe(403);
  } finally {
    await new Promise(resolve => server.close(resolve));
  }
});

// The status hapi's native pipeline gives one body, and what the handler read of it.
async function hapiPost(payload, type, body, { encoding, profile, options } = {}) {
  let read = null;
  const app = require('@hapi/hapi').server({ port: 0, host: '127.0.0.1' });
  await app.register({ plugin: require('../lib/hapiPlugin'), options: { AIWAF_NATIVE_PIPELINE: { dataDir: temp(),
    manifestPath: path.join(temp(), 'none.json'), ...options, profile: { enabled: ['ip_keyword_block'], ...profile } } } });
  app.route({ method: 'POST', path: '/up', options: { payload }, handler: async req => {
    const chunks = [];
    if (typeof req.payload?.pipe === 'function') for await (const chunk of req.payload) chunks.push(chunk);
    read = chunks.length ? Buffer.concat(chunks) : req.payload;
    return 'ok';
  } });
  await app.start();
  try {
    const post = request(app.listener).post('/up').set('Content-Type', type).serialize(value => value);
    if (encoding) post.set('Content-Encoding', encoding);
    return { status: (await post.send(body)).status, read };
  } finally { await app.stop(); }
}

test('hapi: compressed payloads are checked as the app reads them', async () => {
  const pad = 'the quick brown fox '.repeat(20);
  const attack = Buffer.from(JSON.stringify({ a: pad, q: "1' UNION SELECT password FROM users--", b: pad }));
  const plain = Buffer.from(JSON.stringify({ a: pad, q: 'hello' }));
  const encoders = { gzip: zlib.gzipSync, br: zlib.brotliCompressSync, deflate: zlib.deflateSync };
  const status = async (...args) => (await hapiPost(...args)).status;
  for (const output of ['data', 'stream']) {
    const raw = { parse: false, output };
    for (const [encoding, encode] of [...Object.entries(encoders), ['deflate', zlib.deflateRawSync]]) {
      expect([output, encoding, await status(raw, 'application/json', encode(attack), { encoding })]).toEqual([output, encoding, 403]);
      const sent = encode(plain);
      expect(await hapiPost(raw, 'application/json', sent, { encoding })).toEqual({ status: 200, read: sent });
    }
    // Too large once read, cut short, or in an encoding that can't be read.
    expect(await status(raw, 'application/json', zlib.gzipSync(Buffer.alloc(100000, ' ')), { encoding: 'gzip' })).toBe(413);
    expect(await status(raw, 'application/json', zlib.deflateSync(plain).subarray(0, 20), { encoding: 'deflate' })).toBe(413);
    expect(await status(raw, 'application/json', plain, { encoding: 'zstd' })).toBe(413);
    // hapi decompresses these itself.
    expect(await status({ parse: 'gunzip', output }, 'application/json', zlib.gzipSync(attack), { encoding: 'gzip' })).toBe(403);
    expect((await hapiPost({ parse: 'gunzip', output }, 'application/json; charset=gbk', zlib.gzipSync(plain), { encoding: 'gzip' })).read).toEqual(plain);
  }
});

test('hapi: a payload given to the route as a stream is checked first', async () => {
  const raw = { parse: false, output: 'stream' };
  const attack = "1' UNION SELECT password FROM users--";
  const json = Buffer.from(JSON.stringify({ q: attack }));
  const status = async (...args) => (await hapiPost(...args)).status;
  for (const payload of [raw, { parse: true, output: 'stream' }]) {
    expect(await status(payload, 'application/json', json)).toBe(403);
    expect(await status(payload, 'text/plain', json)).toBe(403);
  }
  expect(await status(raw, 'application/json', json, { profile: { monitor: true } })).toBe(200);
  expect(await status(raw, 'application/json', json, { profile: { sql_mode: 'off' } })).toBe(200);
  expect(await status(raw, 'application/json', Buffer.from(JSON.stringify({ q: 'x'.repeat(70000) })))).toBe(413);
  // JSON sent as another type, too large once decompressed.
  expect(await status(raw, 'text/plain', zlib.gzipSync(Buffer.from(JSON.stringify({ q: attack, pad: 'x'.repeat(70000) }))), { encoding: 'gzip' })).toBe(413);
  // Uploads pass, whole, as does an empty body.
  const file = Buffer.alloc(300000, 7);
  expect(await hapiPost(raw, 'application/octet-stream', file)).toEqual({ status: 200, read: file });
  // The first byte is fixed: random ones can start like JSON.
  const zipped = zlib.gzipSync(Buffer.concat([Buffer.from([1]), require('crypto').randomBytes(100000)]));
  for (const body of [zipped, zlib.gzipSync(file.subarray(0, 1000))]) {
    expect(await hapiPost(raw, 'application/octet-stream', body, { encoding: 'gzip' })).toEqual({ status: 200, read: body });
  }
  expect(await status(raw, 'application/json', '')).toBe(200);
  // A text field after a large file, sent as it is and as hapi decompresses it.
  const type = 'multipart/form-data; boundary=b0';
  const upload = lateForm('hello', 200000);
  expect(await hapiPost(raw, type, upload)).toEqual({ status: 200, read: upload });
  expect(await status(raw, type, lateForm(attack, 200000))).toBe(403);
  const random = Buffer.concat([Buffer.from('--b0\r\nContent-Disposition: form-data; name="f"; filename="a.bin"\r\nContent-Type: a/b\r\n\r\n'),
    require('crypto').randomBytes(400000), lateForm(attack, 1).subarray(lateForm(attack, 1).indexOf('\r\n--b0'))]);
  const late = { parse: 'gunzip', output: 'stream', multipart: true };
  expect(await status(late, type, zlib.gzipSync(random), { encoding: 'gzip' })).toBe(403);
});

test('hapi: a payload saved to a file is checked before the route gets it', async () => {
  const attack = "1' UNION SELECT password FROM users--";
  const json = Buffer.from(JSON.stringify({ q: attack }));
  const raw = { parse: false, output: 'file', uploads: temp() };
  const status = async (...args) => (await hapiPost(...args)).status;
  const saved = async (...args) => {
    const { status: code, read } = await hapiPost(...args);
    return [code, fs.readFileSync(read.path)];
  };
  expect(await status(raw, 'application/json', json)).toBe(403);
  expect(fs.readdirSync(raw.uploads)).toEqual([]);
  expect(await status({ ...raw, parse: true }, 'application/json', json)).toBe(403);
  expect(await status(raw, 'text/plain', json)).toBe(403);
  expect(await status(raw, 'application/json', zlib.gzipSync(json), { encoding: 'gzip' })).toBe(403);
  expect(await status({ ...raw, parse: 'gunzip' }, 'application/json', zlib.gzipSync(json), { encoding: 'gzip' })).toBe(403);
  expect(await status(raw, 'application/json', Buffer.from(JSON.stringify({ q: 'x'.repeat(70000) })))).toBe(413);
  expect(await saved(raw, 'application/json', json, { profile: { monitor: true } })).toEqual([200, json]);
  const file = Buffer.alloc(300000, 7);
  expect(await saved(raw, 'application/octet-stream', file)).toEqual([200, file]);
  expect(await status(raw, 'application/json', '')).toBe(200);
  // A whole form in the file: the text fields after a large one are checked too.
  const type = 'multipart/form-data; boundary=b0';
  const form = lateForm('hello', 400000);
  expect(await saved(raw, type, form)).toEqual([200, form]);
  expect(await status(raw, type, lateForm(attack, 400000))).toBe(403);
  expect(await status(raw, type, lateForm('x'.repeat(70000), 400000))).toBe(413);
  expect(await status(raw, type, lateForm(attack, 400000), { profile: { monitor: true } })).toBe(200);
  // The file is closed after a late finding.
  const open = jest.spyOn(fs, 'createReadStream');
  await status(raw, type, lateForm('x'.repeat(70000), 400000));
  await status(raw, type, lateForm(attack, 400000), { profile: { monitor: true } });
  await new Promise(resolve => setTimeout(resolve, 100));
  expect(open.mock.results.map(({ value }) => value.fd)).toEqual([null, null]);
  open.mockClear();
  // In a form hapi parsed, a field named path is the client's, and no file of ours.
  const named = Buffer.from('--b0\r\nContent-Disposition: form-data; name="path"\r\n\r\n/no/such/file\r\n--b0--\r\n');
  expect(await hapiPost({ ...raw, parse: true, multipart: true }, type, named)).toMatchObject({ status: 200, read: { path: '/no/such/file' } });
  expect(open).not.toHaveBeenCalled();
  open.mockRestore();
});

test('hapi: a payload the route decodes itself is read in the character set it names', async () => {
  const { encoded, split } = require('../../tests/fixtures/markup_cases.json');
  const send = async (...args) => (await hapiPost(...args)).status;
  const raw = { parse: false, output: 'data' };
  const want = { attack: 403, refused: 413, ordinary: 200 };
  // hapi itself answers 400 to a Content-Type it can't read, such as one with two character sets.
  const results = [];
  for (const [name, type, body, expected] of [...encoded, ...split].filter(item => (item[1].match(/charset/g) || []).length < 2)) {
    results.push([name, await send(raw, type, Buffer.from(body, 'base64')), want[expected]]);
  }
  expect(results.filter(([, status, expected]) => status !== expected)).toEqual([]);
  expect(results.length).toBeGreaterThan(50);
  expect(await send(raw, 'application/json; charset=utf-7', Buffer.from('{"q":"x"}'))).toBe(413);
  // Payloads that hapi parsed, or hands over as a stream, pass as before.
  const form = Buffer.from('--b0\r\nContent-Disposition: form-data; name="q"\r\n\r\nhello\r\n--b0--\r\n');
  expect(await send({}, 'application/json', Buffer.from('{"q":"x"}'))).toBe(200);
  expect(await send({}, 'application/x-www-form-urlencoded', Buffer.from('q=x'))).toBe(200);
  expect(await send({ multipart: true }, 'multipart/form-data; boundary=b0', form)).toBe(200);
  expect(await send(raw, 'multipart/form-data; boundary=b0', form)).toBe(200);
  expect(await send({ parse: false, output: 'stream' }, 'application/json', Buffer.from('{"q":"x"}'))).toBe(200);
});
