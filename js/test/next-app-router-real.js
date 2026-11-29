'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawn } = require('node:child_process');
const { runInit } = require('../lib/initCommand');

async function main() {
  const root = fs.mkdtempSync(path.join(__dirname, '../.next-live-'));
  let child, logs = '';
  const save = (file, text) => { const target = path.join(root, file); fs.mkdirSync(path.dirname(target), { recursive: true }); fs.writeFileSync(target, text); };
  const aiwafIndex = path.resolve(__dirname, '../index.js');
  const output = path.join(root, 'policy.json');
  const specPath = path.join(root, 'openapi.json');
  const nativeDataRegular = path.join(root, 'native-data');
  try {
    save('package.json', JSON.stringify({ private: true, dependencies: { next: require('next/package.json').version, react: require('react/package.json').version, 'react-dom': require('react-dom/package.json').version } }));
    save('next.config.mjs', 'export default { serverExternalPackages: ["aiwaf-wasm", "express", "sqlite3", "knex", "redis", "node-cache"] };\n');
    save('openapi.json', JSON.stringify({
      openapi: '3.0.3',
      paths: {
        '/auto': {
          get: { parameters: [{ name: 'page', in: 'query', schema: { type: 'integer' } }] },
          post: { requestBody: { content: { 'application/json': { schema: {
            type: 'object', additionalProperties: false, properties: { title: { type: 'string' } }
          } } } } }
        },
        '/api/enforced': {
          get: { parameters: [
            { name: 'q', in: 'query', schema: { type: 'string' } },
            { name: 'page', in: 'query', schema: { type: 'integer' } }
          ] },
          post: { requestBody: { content: { 'application/json': { schema: {
            type: 'object', additionalProperties: false, properties: { title: { type: 'string' } }
          } } } } }
        }
      }
    }));
    save('lib/enforce.js', `
const { EventEmitter } = require('node:events');
const nodeRequire = process.getBuiltinModule('module').createRequire(${JSON.stringify(aiwafIndex)});
const aiwaf = nodeRequire(${JSON.stringify(aiwafIndex)});
const manifests = new Map();
function middlewareFor(mode) {
  if (!manifests.has(mode)) {
    const opts = mode === 'native'
      ? { AIWAF_NATIVE_PIPELINE: { dataDir: ${JSON.stringify(nativeDataRegular)}, manifestPath: ${JSON.stringify(output)}, routeSchemaMode: 'enforce', strictInputs: true, profile: { enabled: ['ip_keyword_block'] }, logger: { warn() {} } } }
      : { AIWAF_NATIVE_PIPELINE: false, AIWAF_PATH_MANIFEST: ${JSON.stringify(output)}, AIWAF_ROUTE_SCHEMA_MODE: 'enforce', AIWAF_STRICT_INPUTS: true, AIWAF_MIDDLEWARES: ['ip_keyword_block'], logger: { warn() {}, info() {}, error() {} } };
    manifests.set(mode, aiwaf.next((_req, _res) => {}, opts));
  }
  return manifests.get(mode);
}
async function runAppGuard(request, bodyText) {
  const mode = request.headers.get('x-aiwaf-mode') === 'native' ? 'native' : 'regular';
  const guard = middlewareFor(mode);
  if (guard.ready) await guard.ready;
  const parsedUrl = new URL(request.url);
  let body;
  if (bodyText) {
    try { body = JSON.parse(bodyText); } catch (_) { body = bodyText; }
  }
  const req = {
    method: request.method,
    url: parsedUrl.pathname + parsedUrl.search,
    originalUrl: parsedUrl.pathname + parsedUrl.search,
    path: parsedUrl.pathname,
    headers: Object.fromEntries(request.headers.entries()),
    query: Object.fromEntries(parsedUrl.searchParams.entries()),
    body,
    ip: request.headers.get('x-forwarded-for') || '198.51.100.42'
  };
  const res = new EventEmitter();
  res.statusCode = 200;
  res.headersSent = false;
  res.writableEnded = false;
  res.finished = false;
  res.headers = {};
  res.setHeader = (k, v) => { res.headers[k.toLowerCase()] = v; };
  res.end = payload => {
    res.body = payload;
    res.headersSent = true;
    res.writableEnded = true;
    res.finished = true;
    res.emit('finish');
  };
  await guard(req, res);
  if (res.headersSent || res.statusCode >= 400) {
    return new Response(res.body || JSON.stringify({ error: 'blocked' }), {
      status: res.statusCode || 403,
      headers: { 'content-type': res.headers['content-type'] || 'application/json' }
    });
  }
  return null;
}
module.exports = { middlewareFor, runAppGuard };
`);
    save('app/auto/route.js', `
const { runAppGuard } = require('../../lib/enforce');
export async function GET(request) {
  const blocked = await runAppGuard(request);
  if (blocked) return blocked;
  return new Response('get', { headers: { 'x-handler': 'get' } });
}
export async function POST(request) {
  const text = await request.text();
  const blocked = await runAppGuard(request, text);
  if (blocked) return blocked;
  return new Response(text);
}
`);
    save('app/explicit/route.js', `export function GET() { return new Response('get'); }\nexport function HEAD() { return new Response(null,{status:202,headers:{'x-handler':'explicit-head'}}); }\nexport function OPTIONS() { return new Response(null,{status:200,headers:{Allow:'GET, HEAD, OPTIONS','x-handler':'explicit-options'}}); }`);
    save('app/post/route.js', `export async function POST(request) { return new Response(await request.text()); }`);
    save('pages/api/enforced.js', `
const { middlewareFor } = require('../../lib/enforce');
export default async function enforced(req, res) {
  req.ip = req.headers['x-forwarded-for'] || req.ip;
  const mode = req.headers['x-aiwaf-mode'] === 'native' ? 'native' : 'regular';
  const guard = middlewareFor(mode);
  if (guard.ready) await guard.ready;
  await guard(req, res);
  if (res.writableEnded || res.headersSent) return;
  if (req.method === 'GET') return res.json({ q: req.query.q, page: parseInt(req.query.page || '1', 10) });
  if (req.method === 'POST') return res.json({ title: req.body.title });
}
`);
    const prevSpec = process.env.AIWAF_OPENAPI_SPEC;
    process.env.AIWAF_OPENAPI_SPEC = specPath;
    try {
      assert.equal(await runInit(['--framework', 'next', '--source', root, '--output', output]), 0);
    } finally {
      if (prevSpec === undefined) delete process.env.AIWAF_OPENAPI_SPEC;
      else process.env.AIWAF_OPENAPI_SPEC = prevSpec;
    }
    const routes = JSON.parse(fs.readFileSync(output)).routes;
    assert.equal(routes['/auto'].inputs_complete, true);
    assert.deepEqual(routes['/auto'].inputs_by_method, { GET: ['page'], HEAD: ['page'], OPTIONS: [], POST: ['title'] });
    assert.equal(routes['/api/enforced'].inputs_complete, true);

    child = spawn(process.execPath, [require.resolve('next/dist/bin/next'), 'dev', root, '--webpack', '--port', '0', '--hostname', '127.0.0.1'], { env: {...process.env, NEXT_TELEMETRY_DISABLED:'1', CI:'1'}, stdio:['ignore','pipe','pipe'] });
    child.stdout.on('data', data => { logs += data; }); child.stderr.on('data', data => { logs += data; });
    const deadline = Date.now() + 90000;
    let base;
    while (Date.now() < deadline) {
      const match = logs.match(/http:\/\/127\.0\.0\.1:(\d+)/);
      if (match) { base = match[0]; try { if ((await fetch(base + '/auto')).ok) break; } catch (_) {} }
      if (child.exitCode !== null) throw new Error(logs);
      await new Promise(resolve => setTimeout(resolve, 200));
    }
    assert.ok(base && Date.now() < deadline, logs);
    for (const route of ['/auto','/explicit','/post']) {
      if (route !== '/auto') assert.notEqual(routes[route].inputs_complete, true);
      const options = await fetch(base + route, {method:'OPTIONS'});
      assert.deepEqual(options.headers.get('allow').split(',').map(x=>x.trim()).sort(), routes[route].methods, route);
      for (const method of ['GET','HEAD','POST','PUT','PATCH','DELETE','OPTIONS']) {
        const isAutoPost = route === '/auto' && method === 'POST';
        const response = await fetch(base + route, {
          method,
          ...(method === 'POST' ? {
            headers: isAutoPost ? { 'content-type': 'application/json' } : {},
            body: isAutoPost ? JSON.stringify({ title: 'unchanged' }) : 'unchanged'
          } : {})
        });
        assert.equal(response.status !== 405, routes[route].methods.includes(method), `${route} ${method}`);
        if (method === 'HEAD' && route === '/auto') { assert.equal(response.status,200); assert.equal(response.headers.get('x-handler'),'get'); assert.equal(await response.text(),''); }
        if (method === 'HEAD' && route === '/explicit') { assert.equal(response.status,202); assert.equal(response.headers.get('x-handler'),'explicit-head'); }
        if (method === 'OPTIONS' && route === '/explicit') assert.equal(response.headers.get('x-handler'),'explicit-options');
        if (method === 'POST' && routes[route].methods.includes(method)) {
          assert.equal(await response.text(), isAutoPost ? JSON.stringify({ title: 'unchanged' }) : 'unchanged');
        }
      }
    }

    let client = 0;
    for (const mode of ['regular', 'native']) {
      const send = async (routePath, method, body) => {
        client += 1;
        return fetch(base + routePath, {
          method,
          headers: {
            'x-aiwaf-mode': mode,
            'x-forwarded-for': `198.51.100.${client}`,
            ...(body !== undefined ? { 'content-type': 'application/json' } : {})
          },
          ...(body !== undefined ? { body: JSON.stringify(body) } : {})
        });
      };

      assert.equal((await send('/auto?page=2', 'GET')).status, 200, `${mode} /auto GET valid`);
      assert.equal((await send('/auto?page=2', 'HEAD')).status, 200, `${mode} /auto HEAD valid`);
      assert.equal((await send('/auto?page=abc', 'GET')).status, 403, `${mode} /auto GET mismatch`);
      assert.equal((await send('/auto?page=abc', 'HEAD')).status, 403, `${mode} /auto HEAD mismatch`);
      assert.equal((await send('/auto?title=unexpected', 'GET')).status, 403, `${mode} /auto GET unexpected`);
      assert.equal((await send('/auto', 'POST', { title: 'ok' })).status, 200, `${mode} /auto POST valid`);
      assert.equal((await send('/auto', 'POST', { page: '1' })).status, 403, `${mode} /auto POST unexpected`);

      assert.equal((await send('/api/enforced?q=a&page=2', 'GET')).status, 200, `${mode} /api/enforced GET valid`);
      assert.equal((await send('/api/enforced?page=abc', 'GET')).status, 403, `${mode} /api/enforced GET mismatch`);
      assert.equal((await send('/api/enforced?title=x', 'GET')).status, 403, `${mode} /api/enforced GET unexpected`);
      assert.equal((await send('/api/enforced', 'POST', { title: 'ok' })).status, 200, `${mode} /api/enforced POST valid`);
      assert.equal((await send('/api/enforced', 'POST', { q: 'x' })).status, 403, `${mode} /api/enforced POST unexpected`);
    }

    console.log('PASS: real Next App Router and Pages API routes match policy and enforce generated schemas in regular and native modes.');
    await verifyBasePath();
  } finally {
    if (child && child.exitCode === null) { child.kill('SIGTERM'); await new Promise(resolve => child.once('exit', resolve)); }
    fs.rmSync(root, {recursive:true,force:true});
  }
}

async function verifyBasePath() {
  const root = fs.mkdtempSync(path.join(__dirname, '../.next-basepath-'));
  let child, logs = '';
  const save = (file, text) => { const target = path.join(root, file); fs.mkdirSync(path.dirname(target), { recursive: true }); fs.writeFileSync(target, text); };
  const aiwafIndex = path.resolve(__dirname, '../index.js');
  const output = path.join(root, 'policy.json');
  const nativeData = path.join(root, 'native-data');
  const nextBin = require.resolve('next/dist/bin/next');
  try {
    save('package.json', JSON.stringify({
      private: true,
      dependencies: {
        next: require('next/package.json').version,
        react: require('react/package.json').version,
        'react-dom': require('react-dom/package.json').version
      }
    }));
    save('next.config.mjs', 'export default { basePath: "/portal", serverExternalPackages: ["aiwaf-wasm", "express", "sqlite3", "knex", "redis", "node-cache"] };\n');
    save('lib/enforce.js', `
const { EventEmitter } = require('node:events');
const nodeRequire = process.getBuiltinModule('module').createRequire(${JSON.stringify(aiwafIndex)});
const aiwaf = nodeRequire(${JSON.stringify(aiwafIndex)});
const manifests = new Map();
function middlewareFor(mode) {
  if (!manifests.has(mode)) {
    const opts = mode === 'native'
      ? { AIWAF_NATIVE_PIPELINE: { dataDir: ${JSON.stringify(nativeData)}, manifestPath: ${JSON.stringify(output)}, routeSchemaMode: 'enforce', strictInputs: true, profile: { enabled: ['ip_keyword_block'] }, logger: { warn() {} } } }
      : { AIWAF_NATIVE_PIPELINE: false, AIWAF_PATH_MANIFEST: ${JSON.stringify(output)}, AIWAF_ROUTE_SCHEMA_MODE: 'enforce', AIWAF_STRICT_INPUTS: true, AIWAF_MIDDLEWARES: ['ip_keyword_block'], logger: { warn() {}, info() {}, error() {} } };
    manifests.set(mode, aiwaf.next((_req, _res) => {}, opts));
  }
  return manifests.get(mode);
}
async function runAppGuard(request, bodyText) {
  const mode = request.headers.get('x-aiwaf-mode') === 'native' ? 'native' : 'regular';
  const guard = middlewareFor(mode);
  if (guard.ready) await guard.ready;
  const parsedUrl = new URL(request.url);
  // Next strips basePath from request.url before entering App Router handlers; pass the deployed path to the WAF.
  const fullPath = parsedUrl.pathname.startsWith('/portal') ? parsedUrl.pathname : ('/portal' + parsedUrl.pathname);
  let body;
  if (bodyText) {
    try { body = JSON.parse(bodyText); } catch (_) { body = bodyText; }
  }
  const req = {
    method: request.method,
    url: fullPath + parsedUrl.search,
    originalUrl: fullPath + parsedUrl.search,
    path: fullPath,
    headers: Object.fromEntries(request.headers.entries()),
    query: Object.fromEntries(parsedUrl.searchParams.entries()),
    body,
    ip: request.headers.get('x-forwarded-for') || '198.51.100.42'
  };
  const res = new EventEmitter();
  res.statusCode = 200;
  res.headersSent = false;
  res.writableEnded = false;
  res.finished = false;
  res.headers = {};
  res.setHeader = (k, v) => { res.headers[k.toLowerCase()] = v; };
  res.end = payload => {
    res.body = payload;
    res.headersSent = true;
    res.writableEnded = true;
    res.finished = true;
    res.emit('finish');
  };
  await guard(req, res);
  if (res.headersSent || res.statusCode >= 400) {
    return new Response(res.body || JSON.stringify({ error: 'blocked' }), {
      status: res.statusCode || 403,
      headers: { 'content-type': res.headers['content-type'] || 'application/json' }
    });
  }
  return null;
}
module.exports = { runAppGuard };
`);
    save('openapi.json', JSON.stringify({
      openapi: '3.0.3',
      paths: {
        '/portal/api/reports': {
          post: {
            requestBody: {
              content: {
                'application/json': {
                  schema: {
                    type: 'object',
                    additionalProperties: false,
                    properties: { kind: { type: 'string' } }
                  }
                }
              }
            }
          }
        }
      }
    }));
    save('app/api/reports/route.js', `
const { runAppGuard } = require('../../../lib/enforce');
export async function POST(request) {
  const text = await request.text();
  const blocked = await runAppGuard(request, text);
  if (blocked) return blocked;
  const payload = JSON.parse(text);
  return Response.json({ kind: payload.kind });
}
`);
    // Before build metadata exists, configuring basePath must fail clearly instead of emitting unprefixed paths.
    const errs = [];
    const origError = console.error;
    console.error = (...args) => errs.push(args.map(String).join(' '));
    try {
      const code = await runInit(['--framework', 'next', '--source', root, '--output', output]);
      assert.notEqual(code, 0);
    } finally {
      console.error = origError;
    }
    assert.match(errs.join('\n'), /basePath.*build metadata/i);
    assert.equal(fs.existsSync(output), false);

    await new Promise((resolve, reject) => {
      const build = spawn(process.execPath, [nextBin, 'build', root], {
        env: { ...process.env, NEXT_TELEMETRY_DISABLED: '1', CI: '1' },
        stdio: ['ignore', 'pipe', 'pipe']
      });
      let buildLogs = '';
      build.stdout.on('data', data => { buildLogs += data; });
      build.stderr.on('data', data => { buildLogs += data; });
      build.once('exit', code => code === 0 ? resolve() : reject(new Error(buildLogs)));
    });

    const prevSpec = process.env.AIWAF_OPENAPI_SPEC;
    process.env.AIWAF_OPENAPI_SPEC = path.join(root, 'openapi.json');
    try {
      assert.equal(await runInit(['--framework', 'next', '--source', root, '--output', output]), 0);
    } finally {
      if (prevSpec === undefined) delete process.env.AIWAF_OPENAPI_SPEC;
      else process.env.AIWAF_OPENAPI_SPEC = prevSpec;
    }
    const routes = JSON.parse(fs.readFileSync(output, 'utf8')).routes;
    assert.ok(routes['/portal/api/reports'], JSON.stringify(Object.keys(routes)));
    assert.equal(routes['/api/reports'], undefined);
    assert.equal(routes['/portal/api/reports'].inputs_complete, true);
    assert.deepEqual(routes['/portal/api/reports'].inputs_by_method, { OPTIONS: [], POST: ['kind'] });

    child = spawn(process.execPath, [nextBin, 'start', root, '--port', '0', '--hostname', '127.0.0.1'], {
      env: { ...process.env, NEXT_TELEMETRY_DISABLED: '1', CI: '1' },
      stdio: ['ignore', 'pipe', 'pipe']
    });
    child.stdout.on('data', data => { logs += data; });
    child.stderr.on('data', data => { logs += data; });
    const deadline = Date.now() + 90000;
    let base;
    while (Date.now() < deadline) {
      const match = logs.match(/http:\/\/127\.0\.0\.1:(\d+)/);
      if (match) {
        base = match[0];
        try {
          const probe = await fetch(base + '/portal/api/reports', {
            method: 'POST',
            headers: { 'content-type': 'application/json', 'x-forwarded-for': '198.51.100.1' },
            body: JSON.stringify({ kind: 'probe' })
          });
          if (probe.ok) break;
        } catch (_) {}
      }
      if (child.exitCode !== null) throw new Error(logs);
      await new Promise(resolve => setTimeout(resolve, 200));
    }
    assert.ok(base && Date.now() < deadline, logs);

    assert.equal((await fetch(base + '/api/reports', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ kind: 'daily' })
    })).status, 404);

    let client = 10;
    for (const mode of ['regular', 'native']) {
      const send = async body => {
        client += 1;
        return fetch(base + '/portal/api/reports', {
          method: 'POST',
          headers: {
            'x-aiwaf-mode': mode,
            'x-forwarded-for': `198.51.100.${client}`,
            'content-type': 'application/json'
          },
          body: JSON.stringify(body)
        });
      };
      assert.equal((await send({ kind: 'daily' })).status, 200);
      assert.equal((await send({ kind: 'daily', unexpected: '1' })).status, 403);
    }
    console.log('PASS: live Next basePath build emits deployed /portal routes and enforces generated policy in regular and native modes.');
  } finally {
    if (child && child.exitCode === null) { child.kill('SIGTERM'); await new Promise(resolve => child.once('exit', resolve)); }
    fs.rmSync(root, { recursive: true, force: true });
  }
}
main().catch(error => { console.error(error); process.exitCode=1; });
