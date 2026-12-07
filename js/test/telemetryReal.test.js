// `aiwaf init` with the real aiwaf-telemetry package, sending to a local endpoint.
//
// Each run is a separate `node bin/aiwaf.js` process, as it is for users, so the package reads its
// settings from the environment the way it does in the field. Nothing leaves the machine: the
// endpoint is a server on 127.0.0.1 that records what it receives.

const { execFile } = require('child_process');
const fs = require('fs');
const http = require('http');
const os = require('os');
const path = require('path');

const telemetry = require('aiwaf-telemetry'); // a dev dependency: these tests are about the real package

const BIN = path.join(__dirname, '..', 'bin', 'aiwaf.js');
const FIXTURES = path.join(__dirname, 'fixtures', 'init', 'express');
const PRIVATE = ['/orders', '/contact', '/api/items', 'account', 'sku', 'email', 'fixtures', 'app.js'];

let dir;
let server;
let bodies;
let endpoint;

beforeEach(async () => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-telemetry-real-'));
  bodies = [];
  server = http.createServer((req, res) => {
    let body = '';
    req.on('data', chunk => { body += chunk; });
    req.on('end', () => { bodies.push(body); res.writeHead(202).end(); });
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  endpoint = `http://127.0.0.1:${server.address().port}/api/telemetry/v1/events`;
});

afterEach(async () => {
  server.closeAllConnections();
  await new Promise(resolve => server.close(resolve));
  fs.rmSync(dir, { recursive: true, force: true });
});

function runInit(args, env = {}) {
  const clean = Object.fromEntries(Object.entries(process.env).filter(([key]) =>
    !key.startsWith('AIWAF_TELEMETRY') && !['DO_NOT_TRACK', 'CI', 'GITHUB_ACTIONS', 'JEST_WORKER_ID'].includes(key)));
  Object.assign(clean, {
    AIWAF_TELEMETRY_CONFIG: path.join(dir, 'telemetry.json'),
    AIWAF_TELEMETRY_ENDPOINT: endpoint,
    NODE_OPTIONS: ''
  }, env);
  return new Promise(resolve => {
    const child = execFile(process.execPath, [BIN, 'init', ...args, '--no-audit', '--output', path.join(dir, 'paths.json')],
      { cwd: dir, env: clean, timeout: 120000 }, (error, stdout, stderr) =>
        resolve({ code: error ? error.code : 0, stdout, stderr }));
    child.stdin.end();
  });
}

const events = () => bodies.flatMap(body => JSON.parse(body).events);

function expectNothingPrivate() {
  const sent = bodies.join('');
  for (const value of [...PRIVATE, dir]) expect(sent).not.toContain(value);
}

test('the installed package is the published client', () => {
  expect(telemetry.version).toMatch(/^\d+\.\d+\.\d+/);
  expect(typeof telemetry.reportInit).toBe('function');
});

test('a successful init sends one init event', async () => {
  const result = await runInit(['--app', path.join(FIXTURES, 'app.js')], { AIWAF_TELEMETRY: 'on' });
  expect(result.code).toBe(0);
  expect(fs.existsSync(path.join(dir, 'paths.json'))).toBe(true);
  expect(bodies).toHaveLength(1);
  const [event] = events();
  expect(event).toMatchObject({ type: 'init', command: 'init', outcome: 'ok' });
  expect(event.failure ?? null).toBeNull();
  expect(event.route_count).toBeGreaterThanOrEqual(7);
  expect(event.runtime).toMatchObject({ language: 'node', framework: 'express', aiwaf_version: require('../package.json').version });
  expectNothingPrivate();
}, 150000);

test.each([['notapp.js', 'no_app'], ['empty.js', 'empty_manifest']])('%s is reported as %s, without a crash event', async (file, failure) => {
  const result = await runInit(['--app', path.join(FIXTURES, file)], { AIWAF_TELEMETRY: 'on' });
  expect(result.code).not.toBe(0);
  expect(events()).toEqual([expect.objectContaining({ type: 'init', outcome: 'failed', failure })]);
  expectNothingPrivate();
}, 150000);

test('without consent nothing is sent and nothing is saved', async () => {
  // No AIWAF_TELEMETRY, no saved answer, and no terminal to ask in.
  const result = await runInit(['--app', path.join(FIXTURES, 'app.js')]);
  expect(result.code).toBe(0);
  expect(bodies).toEqual([]);
  expect(fs.existsSync(path.join(dir, 'telemetry.json'))).toBe(false);
}, 150000);

test.each([[{ AIWAF_TELEMETRY: 'off' }], [{ AIWAF_TELEMETRY: 'on', DO_NOT_TRACK: '1' }]])('an explicit no sends nothing (%o)', async env => {
  const result = await runInit(['--app', path.join(FIXTURES, 'app.js')], env);
  expect(result.code).toBe(0);
  expect(bodies).toEqual([]);
}, 150000);

test('a saved yes sends with the saved install ID', async () => {
  const installId = '6f1c2a3e-4b5d-4c6e-8f70-123456789abc';
  fs.writeFileSync(path.join(dir, 'telemetry.json'), JSON.stringify({ enabled: true, install_id: installId }));
  const result = await runInit(['--app', path.join(FIXTURES, 'app.js')]);
  expect(result.code).toBe(0);
  expect(events()).toEqual([expect.objectContaining({ type: 'init', install_id: installId })]);
}, 150000);
