const fs = require('fs');
const os = require('os');
const path = require('path');
const { runInit } = require('../lib/initCommand');
let root;
beforeEach(() => { root = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-next-discovery-')); });
afterEach(() => fs.rmSync(root, { recursive: true, force: true }));
const save = (name, content) => { const file = path.join(root, name); fs.mkdirSync(path.dirname(file), { recursive: true }); fs.writeFileSync(file, content); };
async function init(args = []) {
  const errors = [], output = path.join(root, 'paths.json');
  const status = await runInit(['--source', root, '--output', output, ...args], { out() {}, err: msg => errors.push(msg) });
  expect([status, errors.filter(msg => !msg.includes('discovered from build'))]).toEqual([0, []]);
  return JSON.parse(fs.readFileSync(output, 'utf8'));
}
test('Pages Router is automatic without a supplied route list or app import', async () => {
  save('package.json', JSON.stringify({ dependencies: { next: '*' } }));
  save('pages/index.tsx', 'export default function Page() { return <h1>Hello</h1>; }');
  save('pages/_app.tsx', 'export default function App() { return null; }');
  save('pages/api/items.ts', `export default function items(req,res) { if(req.method === 'GET') return res.json({page:parseInt(req.query.page)}); if(req.method === 'POST') return res.json({title:req.body.title}); }`);
  save('pages/api/[id].ts', 'export default function item(req,res) { return res.json({id:req.query.id}); }');
  save('pages/docs/[[...slug]].tsx', 'export default function Page() { return null; }');
  const { routes } = await init();
  expect(Object.keys(routes).sort()).toEqual(['/', '/api/:id', '/api/items', '/docs', '/docs/:slug*']);
  expect(routes['/api/items'].methods).toEqual(['GET','POST']);
  expect(routes['/'].inputs_complete).not.toBe(true);
  expect(routes['/api/items'].inputs_by_method).toEqual({GET:['page'],POST:['title']});
});
test('App Router discovers named HTTP exports and excludes layout/private files separately', async () => {
  save('src/app/(shop)/api/items/route.ts', `export async function GET(request) { return Response.json({ok:true}); }\nexport async function POST(request) { const body = await request.json(); return Response.json({title:body.title}); }`);
  save('src/app/(shop)/products/[id]/page.tsx', 'export default function Page() { return null; }');
  save('src/app/layout.tsx', 'export default function Layout() { return null; }');
  save('src/app/_private/page.tsx', 'export default function Private() { return null; }');
  const { routes } = await init(['--framework', 'next']);
  expect(Object.keys(routes).sort()).toEqual(['/api/items', '/products/:id']);
  expect(routes['/api/items'].methods).toEqual(['GET','HEAD','OPTIONS','POST']);
  expect(routes['/api/items'].implicit_methods).toEqual(['HEAD','OPTIONS']);
  expect(routes['/api/items'].inputs_complete).toBe(false);
  expect(routes['/api/items'].inputs_incomplete).toEqual(expect.arrayContaining([expect.objectContaining({code:'fetch_request'})]));
});
test.each(['pages', 'app'])('%s build output supplies paths without pretending to infer bundled schemas', async kind => {
  save(`.next/server/${kind === 'pages' ? 'pages-manifest' : 'app-paths-manifest'}.json`, JSON.stringify(kind === 'pages'
    ? {'/api/items':'pages/api/items.js','/about':'pages/about.js','/_app':'pages/_app.js'}
    : {'/api/items/route':'app/api/items/route.js','/(site)/about/page':'app/(site)/about/page.js'}));
  const manifest = await init(['--framework', 'next']);
  expect(Object.keys(manifest.routes).sort()).toEqual(['/about', '/api/items']);
  expect(manifest.routes['/api/items'].inputs_complete).not.toBe(true);
  expect(manifest.discovery_warnings).toEqual([expect.stringContaining('HTTP methods and inputs need source')]);
});

test('init loads .aiwaf/inputs.json relative to --source and computes distinct policy_hash', async () => {
  save('package.json', JSON.stringify({ dependencies: { next: '*' } }));
  save('app/api/items/route.ts', 'export async function GET(request) { return Response.json({ ok: true }); }\n');

  const outside = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-next-outside-'));
  const previousCwd = process.cwd();
  try {
    const captureInit = async (cwd, args) => {
      const out = [], err = [];
      const output = path.join(outside, `paths-${Math.random().toString(36).slice(2)}.json`);
      process.chdir(cwd);
      const status = await runInit([...args, '--output', output], { out: msg => out.push(msg), err: msg => err.push(msg) });
      expect([status, err]).toEqual([0, []]);
      return { manifest: JSON.parse(fs.readFileSync(output, 'utf8')), text: out.join('\n') };
    };

    const withoutInputs = await captureInit(outside, ['--source', root]);
    expect(withoutInputs.manifest.routes['/api/items'].inputs_complete).toBe(false);
    expect(withoutInputs.manifest.context_hash).toBeTruthy();
    expect(withoutInputs.manifest.policy_hash).toBeTruthy();
    expect(withoutInputs.text).toContain(`Context hash: ${withoutInputs.manifest.context_hash}`);
    expect(withoutInputs.text).toContain(`Policy hash: ${withoutInputs.manifest.policy_hash}`);

    save('.aiwaf/inputs.json', JSON.stringify({ '/api/items': { inputs: { page: 'int' }, complete: true } }));
    const fromInside = await captureInit(root, ['--source', '.']);
    const fromOutside = await captureInit(outside, ['--source', root]);

    expect(fromInside.manifest.routes['/api/items']).toMatchObject({ inputs: { page: 'int' }, inputs_complete: true });
    expect(fromOutside.manifest.routes['/api/items']).toMatchObject({ inputs: { page: 'int' }, inputs_complete: true });
    expect(fromOutside.manifest.context_hash).toBe(fromInside.manifest.context_hash);
    expect(fromOutside.manifest.policy_hash).toBe(fromInside.manifest.policy_hash);
    expect(fromOutside.manifest.context_hash).toBe(withoutInputs.manifest.context_hash);
    expect(fromOutside.manifest.policy_hash).not.toBe(withoutInputs.manifest.policy_hash);

    const noAuditOutside = await captureInit(outside, ['--source', root, '--no-audit']);
    expect(noAuditOutside.manifest.routes['/api/items'].inputs).toEqual({ page: 'int' });
    expect(noAuditOutside.manifest.policy_hash).not.toBe(withoutInputs.manifest.policy_hash);
  } finally {
    process.chdir(previousCwd);
    fs.rmSync(outside, { recursive: true, force: true });
  }
});

test('App Router OpenAPI merging handles implicit and explicit HEAD and OPTIONS', async () => {
  save('package.json', JSON.stringify({ dependencies: { next: '*' } }));
  save('app/api/implicit/route.ts', [
    'export async function GET(request) { return Response.json({ ok: true }); }',
    'export async function POST(request) { return Response.json({ ok: true }); }'
  ].join('\n'));
  save('app/api/explicit/route.ts', [
    'export async function GET(request) { return Response.json({ ok: true }); }',
    'export async function HEAD(request) { return new Response(null, { status: 200 }); }',
    'export async function OPTIONS(request) { return new Response(null, { status: 204 }); }'
  ].join('\n'));
  save('app/api/explicit-head/route.ts', [
    'export async function GET(request) { return Response.json({ ok: true }); }',
    'export async function HEAD(request) { return new Response(null, { status: 200 }); }'
  ].join('\n'));
  save('app/api/explicit-options/route.ts', [
    'export async function GET(request) { return Response.json({ ok: true }); }',
    'export async function OPTIONS(request) { return new Response(null, { status: 204 }); }'
  ].join('\n'));

  const specPath = path.join(root, 'openapi.json');
  const runWithSpec = async spec => {
    fs.writeFileSync(specPath, JSON.stringify(spec));
    const prev = process.env.AIWAF_OPENAPI_SPEC;
    process.env.AIWAF_OPENAPI_SPEC = specPath;
    try {
      return await init();
    } finally {
      if (prev === undefined) delete process.env.AIWAF_OPENAPI_SPEC;
      else process.env.AIWAF_OPENAPI_SPEC = prev;
    }
  };

  // Spec omits HEAD and OPTIONS everywhere:
  // - /api/implicit completes because HEAD inherits GET's query and OPTIONS is framework-generated
  // - /api/explicit, /api/explicit-head, /api/explicit-options stay incomplete because explicit handlers need own contracts
  const partial = await runWithSpec({
    paths: {
      '/api/implicit': {
        get: { parameters: [{ name: 'page', in: 'query', schema: { type: 'integer' } }] },
        post: { requestBody: { content: { 'application/json': { schema: {
          type: 'object', additionalProperties: false, properties: { page: { type: 'string' }, title: { type: 'string' } }
        } } } } }
      },
      '/api/explicit': { get: { parameters: [{ name: 'q', in: 'query', schema: { type: 'string' } }] } },
      '/api/explicit-head': { get: { parameters: [{ name: 'q', in: 'query', schema: { type: 'string' } }] } },
      '/api/explicit-options': { get: { parameters: [{ name: 'q', in: 'query', schema: { type: 'string' } }] } }
    }
  });

  expect(partial.routes['/api/implicit'].implicit_methods).toEqual(['HEAD', 'OPTIONS']);
  expect(partial.routes['/api/implicit'].inputs_complete).toBe(true);
  expect(partial.routes['/api/implicit'].inputs).toEqual({ page: 'text', title: 'text' });
  expect(partial.routes['/api/implicit'].inputs_by_method).toEqual({
    GET: ['page'],
    HEAD: ['page'],
    OPTIONS: [],
    POST: ['page', 'title']
  });
  expect(partial.routes['/api/implicit'].inputs_types_by_method).toEqual({
    GET: { page: 'int' },
    HEAD: { page: 'int' }
  });
  expect(partial.routes['/api/explicit'].implicit_methods).toBeUndefined();
  expect(partial.routes['/api/explicit'].inputs_complete).toBe(false);
  expect(partial.routes['/api/explicit-head'].implicit_methods).toEqual(['OPTIONS']);
  expect(partial.routes['/api/explicit-head'].inputs_complete).toBe(false);
  expect(partial.routes['/api/explicit-options'].implicit_methods).toEqual(['HEAD']);
  expect(partial.routes['/api/explicit-options'].inputs_complete).toBe(false);

  // Spec supplies explicit HEAD and OPTIONS contracts:
  const complete = await runWithSpec({
    paths: {
      '/api/implicit': {
        get: { parameters: [{ name: 'page', in: 'query', schema: { type: 'integer' } }] },
        post: { requestBody: { content: { 'application/json': { schema: {
          type: 'object', additionalProperties: false, properties: { title: { type: 'string' } }
        } } } } }
      },
      '/api/explicit': {
        get: { parameters: [{ name: 'q', in: 'query', schema: { type: 'string' } }] },
        head: { parameters: [{ name: 'probe', in: 'query', schema: { type: 'boolean' } }] },
        options: { parameters: [{ name: 'origin', in: 'query', schema: { type: 'string' } }] }
      },
      '/api/explicit-head': {
        get: { parameters: [{ name: 'q', in: 'query', schema: { type: 'string' } }] },
        head: { parameters: [{ name: 'probe', in: 'query', schema: { type: 'boolean' } }] }
      },
      '/api/explicit-options': {
        get: { parameters: [{ name: 'q', in: 'query', schema: { type: 'string' } }] },
        options: { parameters: [{ name: 'origin', in: 'query', schema: { type: 'string' } }] }
      }
    }
  });

  expect(complete.routes['/api/explicit'].inputs_complete).toBe(true);
  expect(complete.routes['/api/explicit'].inputs_by_method).toEqual({ GET: ['q'], HEAD: ['probe'], OPTIONS: ['origin'] });
  expect(complete.routes['/api/explicit-head'].inputs_complete).toBe(true);
  expect(complete.routes['/api/explicit-head'].inputs_by_method).toEqual({ GET: ['q'], HEAD: ['probe'], OPTIONS: [] });
  expect(complete.routes['/api/explicit-options'].inputs_complete).toBe(true);
  expect(complete.routes['/api/explicit-options'].inputs_by_method).toEqual({ GET: ['q'], HEAD: ['q'], OPTIONS: ['origin'] });
});

test('policy_hash stays portable when moving checkouts and changes when a rule changes', async () => {
  const buildCheckout = async (subdir, inputsSpec) => {
    const checkout = path.join(root, subdir);
    fs.mkdirSync(path.join(checkout, 'app/api/items'), { recursive: true });
    fs.mkdirSync(path.join(checkout, '.aiwaf'), { recursive: true });
    fs.writeFileSync(path.join(checkout, 'package.json'), JSON.stringify({ dependencies: { next: '*' } }));
    fs.writeFileSync(path.join(checkout, 'app/api/items/route.ts'), 'export async function GET(request) { return Response.json({ ok: true }); }\n');
    fs.writeFileSync(path.join(checkout, '.aiwaf/inputs.json'), JSON.stringify(inputsSpec));
    const output = path.join(checkout, 'paths.json');
    const errors = [];
    const status = await runInit(['--source', checkout, '--output', output], { out() {}, err: msg => errors.push(msg) });
    expect([status, errors]).toEqual([0, []]);
    return JSON.parse(fs.readFileSync(output, 'utf8'));
  };

  const first = await buildCheckout('checkout-one', { '/api/items': { inputs: { page: 'int' }, complete: true } });
  const moved = await buildCheckout('checkout-two', { '/api/items': { inputs: { page: 'int' }, complete: true } });
  const changed = await buildCheckout('checkout-three', { '/api/items': { inputs: { page: 'text' }, complete: true } });

  expect(first.routes['/api/items'].source_file).not.toBe(moved.routes['/api/items'].source_file);
  expect(first.routes['/api/items'].source_file).toContain('checkout-one');
  expect(moved.routes['/api/items'].source_file).toContain('checkout-two');
  expect(moved.policy_hash).toBe(first.policy_hash);
  expect(changed.policy_hash).not.toBe(first.policy_hash);
});

test('init reads Next.js basePath from build metadata and refuses to guess from config alone', async () => {
  save('package.json', JSON.stringify({ dependencies: { next: '*' } }));
  save('pages/index.tsx', 'export default function Page() { return null; }');
  save('app/api/reports/route.ts', 'export async function GET(request) { return Response.json({ ok: true }); }\n');
  save('next.config.mjs', '// comment about basePath\nexport default { basePath: "/portal" };\n');

  const previousManifest = JSON.stringify({ schema_version: '1.0', routes: { '/kept': { methods: ['GET'] } } });
  const output = path.join(root, 'paths.json');
  fs.writeFileSync(output, previousManifest);

  const errors = [];
  const failedCode = await runInit(['--source', root, '--output', output], { out() {}, err: msg => errors.push(msg) });
  expect(failedCode).toBe(1);
  expect(errors.join('\n')).toMatch(/basePath/);
  expect(fs.readFileSync(output, 'utf8')).toBe(previousManifest);

  const explicitRoutes = path.join(root, 'effective-routes.json');
  fs.writeFileSync(explicitRoutes, JSON.stringify([{ path: '/portal/api/reports', methods: ['GET'], view: 'GET' }]));
  expect(await runInit(['--framework', 'next', '--routes', explicitRoutes, '--source', root, '--output', output], { out() {}, err() {} })).toBe(0);
  expect(Object.keys(JSON.parse(fs.readFileSync(output, 'utf8')).routes)).toEqual(['/portal/api/reports']);

  save('.next/routes-manifest.json', JSON.stringify({ basePath: '/portal' }));
  save('.aiwaf/inputs.json', JSON.stringify({ '/portal/api/reports': { inputs: { page: 'int' }, complete: true } }));
  const built = await init();
  expect(Object.keys(built.routes).sort()).toEqual(['/portal', '/portal/api/reports']);
  expect(built.routes['/portal/api/reports']).toMatchObject({ inputs: { page: 'int' }, inputs_complete: true });
});

test('Next.js config with basePath only in comments does not require build metadata', async () => {
  save('package.json', JSON.stringify({ dependencies: { next: '*' } }));
  save('next.config.mjs', '// basePath: "/portal"\nexport default { reactStrictMode: true };\n');
  save('app/api/reports/route.ts', 'export async function GET(request) { return Response.json({ ok: true }); }\n');
  const manifest = await init();
  expect(Object.keys(manifest.routes)).toEqual(['/api/reports']);
});
test('methods Next.js code does not declare are marked as inferred', async () => {
  save('package.json', JSON.stringify({ dependencies: { next: '*' } }));
  // Checks only for POST, yet answers GET too: the methods its code mentions are a guess.
  save('pages/api/items.ts', `export default function items(req,res) { if (req.method === 'POST') return res.status(201).json({ok:true}); return res.json([]); }`);
  save('pages/about.tsx', 'export default function Page() { return null; }');
  // Server actions POST to a page, so a page's GET is a guess as well.
  save('app/contact/page.tsx', 'export default function Page() { return null; }');
  save('app/api/orders/route.ts', 'export async function POST(request) { return Response.json({ ok: true }); }');
  const { routes } = await init(['--framework', 'next']);
  expect(routes['/api/items'].methods).toEqual(['POST']);
  expect(routes['/api/items'].methods_inferred).toBe(true);
  expect(routes['/about'].methods_inferred).toBe(true);
  expect(routes['/contact'].methods_inferred).toBe(true);
  // Route handlers declare theirs by their exports.
  expect(routes['/api/orders'].methods_inferred).toBeUndefined();
});
