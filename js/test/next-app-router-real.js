'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { spawn } = require('node:child_process');
const { runInit } = require('../lib/initCommand');

async function main() {
  const root = fs.mkdtempSync(path.join(__dirname, '../.next-live-'));
  let child, logs = '';
  const save = (file, text) => { const target = path.join(root, file); fs.mkdirSync(path.dirname(target), { recursive: true }); fs.writeFileSync(target, text); };
  try {
    save('package.json', JSON.stringify({ private: true, dependencies: { next: require('next/package.json').version, react: require('react/package.json').version, 'react-dom': require('react-dom/package.json').version } }));
    save('app/auto/route.js', `export function GET() { return new Response('get', {headers:{'x-handler':'get'}}); }\nexport async function POST(request) { return new Response(await request.text()); }`);
    save('app/explicit/route.js', `export function GET() { return new Response('get'); }\nexport function HEAD() { return new Response(null,{status:202,headers:{'x-handler':'explicit-head'}}); }\nexport function OPTIONS() { return new Response(null,{status:200,headers:{Allow:'GET, HEAD, OPTIONS','x-handler':'explicit-options'}}); }`);
    save('app/post/route.js', `export async function POST(request) { return new Response(await request.text()); }`);
    const output = path.join(root, 'policy.json');
    assert.equal(await runInit(['--framework','next','--source',root,'--output',output]), 0);
    const routes = JSON.parse(fs.readFileSync(output)).routes;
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
      assert.notEqual(routes[route].inputs_complete, true);
      const options = await fetch(base + route, {method:'OPTIONS'});
      assert.deepEqual(options.headers.get('allow').split(',').map(x=>x.trim()).sort(), routes[route].methods, route);
      for (const method of ['GET','HEAD','POST','PUT','PATCH','DELETE','OPTIONS']) {
        const response = await fetch(base + route, {method, ...(method === 'POST' ? {body:'unchanged'} : {})});
        assert.equal(response.status !== 405, routes[route].methods.includes(method), `${route} ${method}`);
        if (method === 'HEAD' && route === '/auto') { assert.equal(response.status,200); assert.equal(response.headers.get('x-handler'),'get'); assert.equal(await response.text(),''); }
        if (method === 'HEAD' && route === '/explicit') { assert.equal(response.status,202); assert.equal(response.headers.get('x-handler'),'explicit-head'); }
        if (method === 'OPTIONS' && route === '/explicit') assert.equal(response.headers.get('x-handler'),'explicit-options');
        if (method === 'POST' && routes[route].methods.includes(method)) assert.equal(await response.text(),'unchanged');
      }
    }
    console.log('PASS: real Next App Router methods and Allow headers match generated policy; explicit handlers preserved.');
  } finally {
    if (child && child.exitCode === null) { child.kill('SIGTERM'); await new Promise(resolve => child.once('exit', resolve)); }
    fs.rmSync(root, {recursive:true,force:true});
  }
}
main().catch(error => { console.error(error); process.exitCode=1; });
