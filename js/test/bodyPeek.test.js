const { PassThrough } = require('stream');
const { peekBody, isMultipart, wholeForm, watchFields } = require('../lib/bodyPeek');

const stream = headers => Object.assign(new PassThrough(), { headers });

test('reads the start of a body and puts it back for the next reader', async () => {
  const req = stream({ 'content-length': '20' });
  req.end(Buffer.from('a'.repeat(20)));
  const prefix = await peekBody(req, 8);
  expect(prefix.length).toBeGreaterThan(8);
  const rest = [];
  for await (const chunk of req) rest.push(chunk);
  expect(Buffer.concat(rest).toString()).toBe('a'.repeat(20));
});

test('a whole body shorter than the limit is read and put back', async () => {
  const req = stream({});
  req.end('short');
  expect((await peekBody(req, 1024)).toString()).toBe('short');
});

test('a failing stream rejects', async () => {
  const req = stream({});
  const peeked = peekBody(req, 8);
  req.destroy(new Error('gone'));
  await expect(peeked).rejects.toThrow('gone');
});

test('multipart forms are recognised by their content type', () => {
  expect(isMultipart({ headers: { 'content-type': 'multipart/form-data; boundary=x' } })).toBe(true);
  expect(isMultipart({ headers: { 'content-type': 'application/json' } })).toBe(false);
  expect(isMultipart({})).toBe(false);
});

describe('multipart parts, read in aiwaf-wasm', () => {
  const headers = { 'content-type': 'multipart/form-data; boundary=b' };
  const part = (value, more = '') => `--b\r\nContent-Disposition: form-data; name="a"${more}\r\n\r\n${value}\r\n`;
  const attack = "1' OR '1'='1";
  const limit = { rule: 'payload_inspection_limit', status: 413 };
  beforeAll(() => require('../lib/wasmChecks').load());

  test('a whole form is checked for its shape and for files without a type', () => {
    const whole = (text, type = headers) => wholeForm({ headers: type }, Buffer.from(text), 1000);
    expect(whole('')).toBeNull();
    expect(whole(`${part('one')}--b--\r\n`)).toBeNull();
    expect(whole(`${part('one')}--b--\r\n--b`)).toEqual(limit);
    expect(whole(`${part(attack, '; filename="a.txt"')}--b--\r\n`)).toMatchObject({ status: 403 });
    expect(whole(part('one'), { 'content-type': 'multipart/form-data; boundary=b; boundary=c' })).toEqual(limit);
  });

  test('the caller\'s own check sees every part, until its first finding', () => {
    const req = stream(headers);
    const seen = [];
    const check = form => { seen.push(form.toString()); return seen.length === 2 ? { rule: 'own', status: 403 } : null; };
    expect(watchFields(req, Buffer.from(part('1') + part('2') + part('3')), 1000, check, () => true)).toEqual({ rule: 'own', status: 403 });
    expect(seen).toEqual([`${part('1')}--b--\r\n`, `${part('2')}--b--\r\n`]);
  });

  test('a form read to its end without a finding frees the scanner', async () => {
    const req = stream(headers);
    expect(watchFields(req, Buffer.from(part('1')), 1000, null, () => { throw new Error('no finding expected'); })).toBeNull();
    req.push(Buffer.from('--b--\r\n'));
    req.push(null);
    const rest = [];
    for await (const chunk of req) rest.push(chunk);
    expect(Buffer.concat(rest).toString()).toBe('--b--\r\n');
  });

  test('an upload the client cuts off frees the scanner', async () => {
    const free = jest.spyOn(require('../lib/wasmChecks').get().MultipartScanner.prototype, 'free');
    const req = stream(headers);
    watchFields(req, Buffer.from('--b\r\nContent-Disposition: form-data; name="a"\r\n\r\nleft open'), 1000, null, () => true);
    expect(free).not.toHaveBeenCalled();
    req.destroy();
    await new Promise(resolve => req.once('close', resolve));
    expect(free).toHaveBeenCalledTimes(1);
    free.mockRestore();
  });

  test('a large form is given to the engine in slices', () => {
    const feed = jest.spyOn(require('../lib/wasmChecks').get().MultipartScanner.prototype, 'feed');
    const file = '--b\r\nContent-Disposition: form-data; name="f"; filename="a"\r\nContent-Type: a/b\r\n\r\n';
    const form = end => Buffer.from(`${file}${'x'.repeat(200000)}\r\n${end}`);
    expect(wholeForm({ headers }, form('--b--\r\n'), 1000)).toBeNull();
    expect(wholeForm({ headers }, form('--b--\r\n--b'), 1000)).toEqual(limit);
    expect(Math.max(...feed.mock.calls.map(([chunk]) => chunk.length))).toBe(65536);
    feed.mockRestore();
  });
});
