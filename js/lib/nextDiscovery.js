'use strict';

// Static Next.js route discovery. Never import next.config or execute application modules.
const fs = require('fs');
const path = require('path');
const { HandlerSource } = require('./sourceRoutes');
const VERBS = ['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'HEAD', 'OPTIONS'];
const EXT = /\.(?:js|jsx|ts|tsx|mjs|cjs)$/;

function isProject(root) {
  try { const pkg = JSON.parse(fs.readFileSync(path.join(root, 'package.json'), 'utf8')); return Boolean(pkg.dependencies?.next || pkg.devDependencies?.next); }
  catch (_) { return false; }
}

function pathsFor(route) {
  const parts = route.split('/').filter(Boolean).filter(part => !/^\([^)]*\)$/.test(part) && !part.startsWith('@'));
  if (parts.some(part => /^\(\.{1,3}\)/.test(part))) throw new Error(`Next interception route ${route} requires a resolved build route mapping`);
  const optional = parts.at(-1)?.match(/^\[\[\.\.\.(.+)\]\]$/);
  const converted = parts.map(part => part.replace(/^\[\[\.\.\.(.+)\]\]$/, ':$1*').replace(/^\[\.\.\.(.+)\]$/, ':$1*').replace(/^\[(.+)\]$/, ':$1'));
  const full = '/' + converted.join('/');
  return optional ? ['/' + converted.slice(0, -1).join('/'), full] : [full];
}

function exportedHandlers(file) {
  const source = fs.readFileSync(file, 'utf8');
  if (Buffer.byteLength(source) > 1024 * 1024) throw new Error(`Next route source is too large: ${file}`);
  const ast = require('@babel/parser').parse(source, { sourceType: 'unambiguous', plugins: ['typescript', 'jsx'] });
  const locals = new Map(), exports = new Map();
  const remember = node => {
    if (node?.type === 'FunctionDeclaration' && node.id) locals.set(node.id.name, node);
    if (node?.type === 'VariableDeclaration') for (const d of node.declarations) if (d.id.type === 'Identifier') locals.set(d.id.name, d.init);
  };
  for (const statement of ast.program.body) remember(statement.declaration || statement);
  for (const statement of ast.program.body) {
    if (statement.type === 'ExportDefaultDeclaration') exports.set('default', statement.declaration);
    if (statement.type === 'ExportNamedDeclaration') {
      const node = statement.declaration;
      if (node?.id) exports.set(node.id.name, node);
      if (node?.declarations) for (const d of node.declarations) exports.set(d.id.name, d.init);
      for (const spec of statement.specifiers || []) exports.set(spec.exported.name || spec.exported.value, statement.source ? null : locals.get(spec.local.name));
    }
  }
  const found = new Map();
  for (const [name, value] of exports) {
    const node = value?.type === 'Identifier' ? locals.get(value.name) : value;
    found.set(name, node && ['FunctionDeclaration', 'FunctionExpression', 'ArrowFunctionExpression'].includes(node.type)
      ? new HandlerSource(source.slice(node.start, node.end), node.id?.name || (value?.type === 'Identifier' ? value.name : name)) : null);
  }
  return found;
}

function discover(root = '.') {
  root = path.resolve(root);
  const routes = [], warnings = [];
  const sourceKinds = new Set();
  const add = (url, methods, handler, file, inputGap = null, implicitMethods = []) => {
    for (const route of pathsFor(url)) routes.push({ path: route, methods, handler, sourceFile: file, inputGap, preserveMethods: true,
      implicitMethods,
      handlerMethods: handler ? [[handler.name, methods]] : [] });
  };
  for (const kind of ['pages', 'app']) {
    const dir = [path.join(root, kind), path.join(root, 'src', kind)].find(p => fs.existsSync(p) && fs.statSync(p).isDirectory());
    if (!dir) continue;
    sourceKinds.add(kind);
    const walk = folder => {
      for (const item of fs.readdirSync(folder, { withFileTypes: true }).sort((a,b) => a.name.localeCompare(b.name))) {
        if (item.name.startsWith('.') || (kind === 'app' && item.name.startsWith('_'))) continue;
        const file = path.join(folder, item.name);
        if (item.isDirectory()) { walk(file); continue; }
        if (!item.isFile() || !EXT.test(item.name) || /\.d\.ts$/.test(item.name)) continue;
        const relative = path.relative(dir, file).replace(/\\/g, '/').replace(EXT, '');
        if (kind === 'pages' && /^_(?:app|document|error)$/.test(relative)) continue;
        if (kind === 'app' && !/(?:^|\/)(?:page|route)$/.test(relative)) continue;
        const api = kind === 'pages' ? relative.startsWith('api/') : /(?:^|\/)route$/.test(relative);
        const url = '/' + relative.replace(kind === 'pages' ? /(?:^|\/)index$/ : /(?:^|\/)(?:page|route)$/, '');
        const exported = exportedHandlers(file);
        if (kind === 'app' && api) {
          const methods = VERBS.filter(verb => exported.has(verb));
          if (!methods.length) {
            warnings.push(`${file}: HTTP exports could not be resolved; methods and inputs remain unknown`);
            add(url, VERBS, null, file);
          }
          const implicit = new Set();
          if (methods.includes('GET') && !exported.has('HEAD')) {
            methods.push('HEAD');
            exported.set('HEAD', exported.get('GET'));
            implicit.add('HEAD');
          }
          if (!exported.has('OPTIONS') && methods.length) {
            methods.push('OPTIONS');
            implicit.add('OPTIONS');
          }
          const fetchGap = { code: 'fetch_request', detail: 'Next.js App Router Fetch Request inputs require an explicit input schema; route discovery does not prove their names or types' };
          for (const method of methods) {
            add(
              url,
              [method],
              exported.get(method),
              file,
              method === 'OPTIONS' && implicit.has('OPTIONS') ? null : fetchGap,
              implicit.has(method) ? [method] : []
            );
          }
        } else {
          const handler = exported.get('default');
          const methods = api && handler ? require('./sourceAst').analyzeHandlerAst(handler).methods : [];
          add(url, api ? (methods.length ? methods : VERBS) : ['GET'], api ? handler : null, file, api ? null : {code: 'next_page', detail: 'Page props, search parameters and server actions require an explicit input schema'});
        }
      }
    };
    walk(dir);
  }
  // A deployment may ship only .next. Its route manifests still give paths, but bundled code
  // is not treated as a source schema. Unknown API methods remain permissive and inputs open.
  for (const [kind, name] of [['pages', 'pages-manifest.json'], ['app', 'app-paths-manifest.json']]) {
    if (sourceKinds.has(kind)) continue;
    const file = path.join(root, '.next', 'server', name);
    if (!fs.existsSync(file)) continue;
    const manifest = JSON.parse(fs.readFileSync(file, 'utf8'));
    let resolved = {};
    const resolvedFile = path.join(root, '.next', 'app-path-routes-manifest.json');
    if (kind === 'app' && fs.existsSync(resolvedFile)) resolved = JSON.parse(fs.readFileSync(resolvedFile, 'utf8'));
    for (const key of Object.keys(manifest).sort()) {
      if (kind === 'pages' && /^\/_(?:app|document|error)$/.test(key)) continue;
      const api = kind === 'pages' ? key.startsWith('/api/') : key.endsWith('/route');
      const url = resolved[key] || (kind === 'app' ? key.replace(/\/(?:page|route)$/, '') || '/' : key);
      add(url, api ? VERBS : ['GET'], null, null);
      if (api) warnings.push(`${url}: discovered from build output; HTTP methods and inputs need source or an explicit schema`);
    }
  }
  if (!routes.length) throw new Error(`No Next.js routes found in ${root}: expected pages/, src/pages/, app/, src/app/ or .next/server route manifests`);
  return { routes, warnings };
}
module.exports = { discover, isProject, pathsFor };
