// Native mode reads JSON- or XML-looking bodies of any type, as Python and PHP do.
if (process.env.AIWAF_NATIVE_TEST_MODULE) {
  jest.doMock(require.resolve('aiwaf-wasm'), () => require(process.env.AIWAF_NATIVE_TEST_MODULE));
}
const fs = require('fs');
const os = require('os');
const path = require('path');
const express = require('express');
const request = require('supertest');
const createNative = require('../lib/nativePipeline');
const roots = [];
const handles = [];
const temp = () => { const root = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-native-sniff-')); roots.push(root); return root; };
afterAll(() => {
  for (const handle of handles) handle.close();
  for (const root of roots) fs.rmSync(root, { recursive: true, force: true });
});

async function app() {
  const server = express();
  const middleware = await createNative({ dataDir: temp(), manifestPath: path.join(temp(), 'missing.json'),
    profile: { enabled: ['ip_keyword_block'], sql_mode: 'block' } });
  handles.push(middleware);
  server.use(middleware);
  // Reads the raw body whatever its type, as apps that decode JSON themselves do.
  server.all('/echo', express.raw({ type: () => true, limit: '1mb' }), (req, res) => res.send(`got ${req.body.length}`));
  return server;
}

const injection = '{"q":"1\' UNION SELECT password FROM users--"}';

test('a JSON body sent with another type is checked', async () => {
  const server = await app();
  for (const type of ['text/plain', 'application/octet-stream']) {
    const response = await request(server).post('/echo').set('Content-Type', type).send(injection);
    expect(response.status).toBe(403);
  }
  // A UTF-8 byte-order mark first, which JSON parsers drop.
  const marked = Buffer.concat([Buffer.from([0xef, 0xbb, 0xbf]), Buffer.from(injection)]);
  expect((await request(server).post('/echo').set('Content-Type', 'text/plain').send(marked)).status).toBe(403);
  // Other methods, when they carry a body.
  expect((await request(server).options('/echo').set('Content-Type', 'text/plain').send(injection)).status).toBe(403);
});

test('plain text and binary uploads of other types still pass', async () => {
  const server = await app();
  expect((await request(server).post('/echo').set('Content-Type', 'text/plain').send("plain words, it's fine")).status).toBe(200);
  const upload = Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47]), Buffer.alloc(200000, 0x78)]);
  const response = await request(server).post('/echo').set('Content-Type', 'application/octet-stream').send(upload);
  expect(response.status).toBe(200);
  expect(response.text).toBe(`got ${upload.length}`);
});
