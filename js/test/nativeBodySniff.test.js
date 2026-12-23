// Native mode reads JSON- or XML-looking bodies of any type, as Python and PHP do.
if (process.env.AIWAF_NATIVE_TEST_MODULE) {
  jest.doMock(require.resolve('aiwaf-wasm'), () => require(process.env.AIWAF_NATIVE_TEST_MODULE));
}
const fs = require('fs');
const http = require('http');
const os = require('os');
const path = require('path');
const zlib = require('zlib');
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

test('a compressed body of another type is checked when it holds JSON or XML', async () => {
  const words = 'the quick brown fox '.repeat(20);
  const bad = Buffer.from(` \n${JSON.stringify({ a: words, q: "1' UNION SELECT password FROM users--" })}`);
  const good = Buffer.from(JSON.stringify({ a: words, q: 'hello' }));
  const large = Buffer.from(JSON.stringify({ a: require('crypto').randomBytes(150000).toString('hex'), q: 1 }));
  const encoders = [['gzip', zlib.gzipSync], ['br', zlib.brotliCompressSync], ['deflate', zlib.deflateSync], ['deflate', zlib.deflateRawSync]];
  // A new pipeline each time, as a refusal blocks the address.
  const send = (encoding, body, type = 'text/plain') => app().then(server => new Promise((resolve, reject) => {
    const listener = server.listen(0, '127.0.0.1', () => {
      const req = http.request({ port: listener.address().port, host: '127.0.0.1', method: 'POST', path: '/echo',
        headers: { 'content-type': type, 'content-encoding': encoding, 'content-length': body.length, connection: 'close' } }, res => {
        let text = '';
        res.on('data', chunk => { text += chunk; }).on('end', () => { listener.close(); resolve([res.statusCode, text]); });
      });
      req.on('error', reject);
      req.end(body);
    });
  }));
  for (const [encoding, encode] of encoders) {
    expect([encoding, ...await send(encoding, encode(bad))]).toEqual([encoding, 403, expect.any(String)]);
    // Express 4's parser answers 415 for br and 400 for deflate without its header: AIWAF let it through.
    expect([encoding, [403, 413].includes((await send(encoding, encode(good)))[0])]).toEqual([encoding, false]);
    // Too large to check once decompressed, or as sent.
    expect([encoding, (await send(encoding, encode(Buffer.from(`[${' '.repeat(200000)}]`))))[0]]).toEqual([encoding, 413]);
    expect([encoding, (await send(encoding, encode(large)))[0]]).toEqual([encoding, 413]);
  }
  // The part read holds only empty or blank gzip members, wherever it's cut.
  for (const [blank, extra] of [['', 0], ['', 7], [' ', 13]]) {
    const member = zlib.gzipSync(blank);
    const hidden = Buffer.concat([zlib.gzipSync(' '.repeat(extra)), ...Array(Math.ceil(300000 / member.length)).fill(member),
      zlib.gzipSync(bad)]);
    expect([blank, extra, (await send('gzip', hidden))[0]]).toEqual([blank, extra, 413]);
  }
  // The app gets the body whole, and reads the character set it names.
  expect(await send('gzip', zlib.gzipSync(good))).toEqual([200, `got ${good.length}`]);
  expect((await send('gzip', zlib.gzipSync(good), 'text/plain; charset=gbk'))[0]).toBe(200);
  // Files pass, compressed or not, as does what the app can't decompress either.
  const file = require('crypto').randomBytes(200000);
  file[0] = 1;
  expect(await send('gzip', zlib.gzipSync(file), 'application/octet-stream')).toEqual([200, `got ${file.length}`]);
  const disk = Buffer.concat([Buffer.alloc(100000), file]);
  expect(await send('gzip', zlib.gzipSync(disk), 'application/octet-stream')).toEqual([200, `got ${disk.length}`]);
  expect((await send('gzip', file))[0]).toBe(400);
  expect((await send('zstd', file))[0]).toBe(415);
  // An app that ignores the header would read these as they are.
  expect((await send('zstd', bad))[0]).toBe(403);
  expect((await send('gzip', bad))[0]).toBe(403);
  // Compressed data that starts with a [ itself is still a file.
  const { inflateStart } = require('../lib/bodyPeek');
  const start = (encoding, body) => inflateStart({ headers: {} }, body, 65536, encoding);
  const br = zlib.brotliCompressSync(Array.from({ length: 12000 }, (_, n) => `word${n * 7919 % 1000}`).join(' '));
  expect(br[0]).toBe(0x5b);
  expect(await start('br', br)).toHaveLength(0);
  const bracket = Buffer.concat([Buffer.from('['), file]);
  expect(await start('zstd', bracket)).toHaveLength(0);
  // Several encodings named, one of them no encoding at all.
  expect((await send('gzip, identity', zlib.gzipSync(bad)))[0]).toBe(403);
  // An attack in \\u escapes in one of several records.
  expect((await send('', Buffer.from('{"q":"1\\u0027 \\u004fR 1=1--"}\n{"b":2}\n')))[0]).toBe(403);
  expect((await send('', Buffer.from('{"a":"%22","q":"1\\u0027 \\u004fR 1=1--"}\r{"b":2}\n')))[0]).toBe(403);
  // JSON as a form's name, and a JSON text sequence.
  expect((await send('', Buffer.from('{"q":"1\\u0027 UNION SELECT password FROM users--"}='), 'application/x-www-form-urlencoded'))[0]).toBe(403);
  expect((await send('', Buffer.from('\x1e{"q":"1\\u0027 \\u004fR 1=1--"}\n'), 'application/json-seq'))[0]).toBe(403);
  // Records whose first is a number or a string.
  for (const type of ['application/x-ndjson', 'application/jsonl', 'application/json-seq', 'application/geo+json-seq', 'text/x-ndjson', 'text/plain', '']) {
    for (const first of ['0\n', '"x"\n', 'null\n', '0 ', '0,', '0', '[1]\n0\u2028', '"a\\n"\n']) {
      expect((await send('', Buffer.from(`${first}{"q":"1\\u0027 UNION SELECT password FROM users--"}`), type))[0]).toBe(403);
    }
    expect((await send('', Buffer.from('1\n"it\\u0027s"\n{}'), type))[0]).toBe(200);
  }
  expect((await send('', Buffer.from('"1\\u0027 UNION SELECT password FROM users--"')))[0]).toBe(403);
  // Text and lists still pass, large ones too.
  for (const text of ['"name"\n"O\'Brien"\n', '3 [draft] notes\n', '1\n2\n', '"a" "b"\n', '"path"\n"C:\\Users\\bob"\n', '2024\n[draft] notes\n', '2024-01-01 {"a":1}\n']) {
    const list = Buffer.from(text.repeat(70000 / text.length));
    expect(await send('', list, 'text/csv')).toEqual([200, `got ${list.length}`]);
  }
  // Spaces that JSON.parse(body.trim()) drops, JSON for lenient parsers, and a repeated name.
  const record = '{"q":"1\\u0027 UNION SELECT password FROM users--"}';
  for (const space of ['\x85', '\xa0', '\u1680', '\u2003', '\u2028', '\u3000', '\x1f']) {
    expect((await send('', Buffer.from(space + record)))[0]).toBe(403);
    expect((await send('', Buffer.from(space.repeat(70000)), 'text/plain'))[0]).toBe(413);
    expect((await send('', Buffer.from(`${space}text`)))[0]).toBe(200);
  }
  for (const json of [record.replace('"q"', 'q'), record.replace('}', ',}'), `{"a":"\t",${record.slice(1)}`, `${record.slice(0, -1)},"q":"a"}`, `{"a":[${record.slice(0, -1)},"q" : 1}]}`]) {
    expect([json, (await send('', Buffer.from(json), 'application/json'))[0]]).toEqual([json, 403]);
  }
  expect((await send('', Buffer.from('{"a":"b\\":","c":{"a":["it\\u0027s",":"]}}'), 'application/json'))[0]).toBe(200);
  // Any escape, line ends dropped after a backslash, prototype names, and a form's last field of many.
  for (const json of ['{q:"1\'\\nUNION\\nSELECT\\npassword\\nFROM\\nusers--"}', '{q:"1\\u0027 UNI\\\r\nON SEL\\\r\nECT password FR\\\r\nOM users--"}',
    '{"__proto__":{"shell":"x"},}', '{constructor:{prototype:{a:1}}}', '{"\\u005f_proto__":{},}']) {
    expect([json, (await send('', Buffer.from(json), 'application/json'))[0]]).toEqual([json, 403]);
  }
  expect((await send('', Buffer.from('{constructor:1,b:"a\\nb"}'), 'text/plain'))[0]).toBe(200);
  const fields = 'a=1&'.repeat(1500);
  expect((await send('', Buffer.from(`${fields}q=1+OR+1%3D1`), 'application/x-www-form-urlencoded'))[0]).toBe(403);
  // Compressed records, whose encoding must be one that can be read.
  const logs = Buffer.from('1\n{"message":"it\\u0027s up"}\n');
  for (const [encoding, encode] of encoders) {
    expect([encoding, [403, 413].includes((await send(encoding, encode(logs), 'application/x-ndjson'))[0])]).toEqual([encoding, false]);
    expect((await send(encoding, encode(Buffer.from('0\n{"q":"1\\u0027 UNION SELECT password FROM users--"}')), 'application/x-ndjson'))[0]).toBe(403);
  }
  expect(await send('gzip', zlib.gzipSync(logs), 'application/x-ndjson')).toEqual([200, `got ${logs.length}`]);
  // Whatever they start with, compressed or only said to be.
  const attack = "1' UNION SELECT password FROM users--";
  for (const [body, status] of [[JSON.stringify(attack), 403], [attack, 403], [`x\n{"q":"${attack.replace("'", '\\u0027')}"}`, 403], ['1\n'.repeat(40000), 413], ['1\n2\n', 200]]) {
    expect((await send('gzip', zlib.gzipSync(body), 'application/x-ndjson'))[0]).toBe(status);
    if (status !== 200) expect((await send('gzip', Buffer.from(body), 'application/x-ndjson'))[0]).toBe(status);
  }
  expect((await send('gzip', zlib.gzipSync('1\n'.repeat(9000)).subarray(0, 12).fill(255, 10), 'application/x-ndjson'))[0]).toBe(413);
  expect((await send('zstd', logs, 'application/x-ndjson'))[0]).toBe(413);
  // A multipart text field that holds JSON.
  expect((await send('', Buffer.from('--b\r\nContent-Disposition: form-data; name="d"\r\n\r\n{"q":"1\\u0027 \\u004fR 1=1--"}\r\n--b--\r\n'), 'multipart/form-data; boundary=b'))[0]).toBe(403);
  // The wrong one of gzip and deflate named.
  expect((await send('deflate', zlib.gzipSync(bad)))[0]).toBe(403);
  expect((await send('gzip', zlib.deflateSync(bad)))[0]).toBe(403);
  expect(await start('gzip', zlib.deflateSync(file))).toHaveLength(0);
  expect((await send('gzip, gzip', zlib.gzipSync(zlib.gzipSync(bad))))[0]).toBe(413);
  expect(await start('deflate, gzip', zlib.deflateSync(bad))).toHaveLength(65537);
  expect(await start('gzip, br', Buffer.from('x^2 + y^2'))).toHaveLength(0);
  // Text cut inside its last character, and a document either way it's read.
  expect(await start('zstd', Buffer.from('["é').subarray(0, -1))).toHaveLength(3);
});
