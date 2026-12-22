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
  const monitor = await appWith({ sql_mode: 'monitor' });
  expect((await post(monitor, '/upload').set('Content-Type', 'multipart/form-data; boundary=b0')
    .send(lateForm("1' UNION SELECT password FROM users--", 200000))).status).toBe(200);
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
    parser.on('error', () => {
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
  refuseLate({ res }, { rule: 'sql_test', status: 403 });
  send();
  expect([res.statusCode, res.headersSent, res.getHeader('connection')]).toEqual([403, true, 'close']);
  expect(res.setHeader('X-Late', '1')).toBe(res);
});
