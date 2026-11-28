const Hapi = require('@hapi/hapi');
const fs = require('fs');
const os = require('os');
const path = require('path');
const plugin = require('../lib/hapiPlugin');

const rows = [
  ['GET', '/items?tag=one&tag=two', undefined, undefined, 200, { tag: ['one', 'two'] }],
  ['GET', '/items?extra=x', undefined, undefined, 403, { error: 'schema_unexpected_input' }],
  ['GET', '/items?page=bad', undefined, undefined, 403, { error: 'schema_type_mismatch' }],
  ['GET', '/items?page=1&page=bad', undefined, undefined, 403, { error: 'schema_type_mismatch' }],
  ['POST', '/items', { page: '2' }, 'application/json', 200, { page: '2' }],
  ['POST', '/items', { extra: 'x' }, 'application/json', 403, { error: 'schema_unexpected_input' }],
  ['POST', '/items', { page: 'bad' }, 'application/json', 403, { error: 'schema_type_mismatch' }],
  ['POST', '/items?extra=x', { page: '2' }, 'application/json', 403, { error: 'schema_unexpected_input' }],
  ['POST', '/items', 'tag=one&tag=two', 'application/x-www-form-urlencoded', 200, { tag: ['one', 'two'] }],
  ['POST', '/items', 'page=bad', 'application/x-www-form-urlencoded', 403, { error: 'schema_type_mismatch' }],
  ['POST', '/items', 'extra=x', 'application/x-www-form-urlencoded', 403, { error: 'schema_unexpected_input' }]
];
describe.each(['regular', 'native'])('Hapi release schema checks: %s', mode => {
  test.each(rows)('%s %s %s', async (method, url, payload, contentType, status, expected) => {
    // Each case owns its state: a previous rejection cannot satisfy this assertion via a blocklist.
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-hapi-release-'));
    const manifest = path.join(dir, 'paths.json');
    fs.writeFileSync(manifest, JSON.stringify({ routes: { '/items': {
      methods: ['GET', 'POST'], inputs: { tag: 'text', page: 'int' }, inputs_complete: true
    } } }));
    const server = Hapi.server();
    try {
      await server.register({ plugin, options: mode === 'native' ? { AIWAF_NATIVE_PIPELINE: {
        dataDir: dir, manifestPath: manifest, routeSchemaMode: 'enforce', strictInputs: true,
        profile: { enabled: ['ip_keyword_block'] }
      } } : { AIWAF_NATIVE_PIPELINE: false, AIWAF_PATH_MANIFEST: manifest,
        AIWAF_ROUTE_SCHEMA_MODE: 'enforce', AIWAF_STRICT_INPUTS: true, AIWAF_MIDDLEWARES: ['ip_keyword_block'] } });
      server.route({ method: ['GET', 'POST'], path: '/items', handler: request => request.method === 'get' ? request.query : request.payload });
      const response = await server.inject({ method, url, ...(payload === undefined ? {} : { payload }),
        headers: contentType ? { 'content-type': contentType } : {}, remoteAddress: '198.51.100.210' });
      expect([response.statusCode, response.result]).toEqual([status, expected]);
    } finally { await server.stop(); fs.rmSync(dir, { recursive: true, force: true }); }
  });
});
