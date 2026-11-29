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
