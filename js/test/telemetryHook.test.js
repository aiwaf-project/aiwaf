const fs = require('fs');
const os = require('os');
const path = require('path');
const { runInit, runManifest } = require('../lib/initCommand');
const { loadClient, manifestCounts, finishInit } = require('../lib/telemetryHook');

const FIXTURES = path.join(__dirname, 'fixtures', 'init');
const quiet = { out() {}, err() {} };

function fakeTelemetry(consent = true) {
  const calls = [];
  return {
    calls,
    named: name => calls.filter(call => call[0] === name),
    askConsent: async () => { calls.push(['askConsent']); return consent; },
    configure: options => calls.push(['configure', options]),
    reportException: error => calls.push(['reportException', error.name]),
    reportInit: details => calls.push(['reportInit', details]),
    flush: async () => calls.push(['flush'])
  };
}

let dir;
beforeEach(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-telemetry-hook-')); });
afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));

const MANIFEST = { routes: {
  '/a': { inputs_complete: true },
  '/b': { inputs_complete: false, inputs_incomplete: [{ code: 'unread_view', detail: 'src/app.js' }, { code: 'unread_view' }, { code: 'helper_not_followed' }] },
  '/c': { inputs_complete: false, inputs_incomplete: [{ code: 'unread_view' }, 'x', { detail: 'no code' }] },
  '/d': 'not a route'
} };

test('manifestCounts counts routes and each reason code once per route', () => {
  expect(manifestCounts(MANIFEST)).toEqual([4, 2, { unread_view: 2, helper_not_followed: 1 }]);
  expect(manifestCounts(null)).toEqual([0, 0, {}]);
  expect(manifestCounts({ routes: [] })).toEqual([0, 0, {}]);
});

test('loadClient is null without the package', () => {
  expect(loadClient(() => { throw new Error('Cannot find module'); })).toBeNull();
  const module = {};
  expect(loadClient(() => module)).toBe(module);
});

test('a successful run sends one report', async () => {
  const fake = fakeTelemetry();
  await finishInit('init', { framework: 'koa', manifest: MANIFEST, stage: 'error' }, 0, fake);
  expect(fake.named('configure')[0][1]).toMatchObject({ aiwafVersion: require('../package.json').version, framework: 'koa' });
  expect(fake.named('reportInit')).toEqual([['reportInit', { command: 'init', outcome: 'ok', failure: null, routeCount: 4, incompleteRoutes: 2, incompleteReasons: { unread_view: 2, helper_not_followed: 1 } }]]);
  expect(fake.calls[fake.calls.length - 1]).toEqual(['flush']);
});

test('a failed run reports its step, and only unexpected errors as crashes', async () => {
  const fake = fakeTelemetry();
  const loadError = Object.assign(new Error('No app found'), { name: 'AppLoadError' });
  await finishInit('manifest', { stage: 'no_app', error: loadError }, 1, fake);
  await finishInit('init', { stage: 'app_load_failed', error: new SyntaxError('in the app') }, 1, fake);
  await finishInit('init', { stage: 'build_failed', error: new TypeError('x') }, 1, fake);
  expect(fake.named('reportException')).toEqual([['reportException', 'TypeError']]);
  expect(fake.named('reportInit').map(call => [call[1].command, call[1].failure])).toEqual([['manifest', 'no_app'], ['init', 'app_load_failed'], ['init', 'build_failed']]);
});

test('nothing is sent without consent or without the package', async () => {
  const fake = fakeTelemetry(false);
  await finishInit('init', {}, 0, fake);
  expect(fake.calls).toEqual([['askConsent']]);
  await expect(finishInit('init', {}, 0, null)).resolves.toBeUndefined();
});

test('a broken client never breaks init', async () => {
  const fake = fakeTelemetry();
  fake.reportInit = () => { throw new Error('boom'); };
  await expect(finishInit('init', {}, 0, fake)).resolves.toBeUndefined();
});

test('runInit records the framework, manifest and step for a successful run', async () => {
  const run = {};
  const code = await runInit(['--app', path.join(FIXTURES, 'express', 'app.js'), '--no-audit', '--output', path.join(dir, 'paths.json')], quiet, run);
  expect(code).toBe(0);
  expect(run.framework).toBe('express');
  expect(Object.keys(run.manifest.routes).length).toBeGreaterThan(0);
  expect(run.stage).toBe('error');
});

test('runInit records a missing app as no_app', async () => {
  const empty = path.join(dir, 'empty.js');
  fs.writeFileSync(empty, 'module.exports = 1;\n');
  const run = {};
  expect(await runInit(['--app', empty, '--no-audit', '--output', path.join(dir, 'paths.json')], quiet, run)).toBe(1);
  expect(run.stage).toBe('no_app');
});

test('runInit records a usage error and a failed audit', async () => {
  const usage = {};
  expect(await runInit(['--bogus'], quiet, usage)).toBe(2);
  expect(usage.stage).toBe('usage');
  const audit = {};
  expect(await runInit(['--app', path.join(FIXTURES, 'express', 'app.js'), '--source', path.join(dir, 'missing'), '--output', path.join(dir, 'p.json')], quiet, audit)).toBe(1);
  expect(audit.stage).toBe('audit_failed');
});

test('runManifest records its run too', async () => {
  const run = {};
  expect(await runManifest(['--app', path.join(FIXTURES, 'express', 'app.js'), '--no-audit', '--output', path.join(dir, 'paths.json')], quiet, run)).toBe(0);
  expect(run.framework).toBe('express');
  expect(run.manifest).toBeTruthy();
});
