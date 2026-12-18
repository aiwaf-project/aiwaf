const { CLOUDFLARE_PROXIES, getRequestIp, resetUntrustedPeerWarning, _resolveRequestIpInJavaScript } = require('../lib/runtimeUtils');

const PUBLIC_PEER = '198.51.100.7';
const PROXY = '10.0.0.1';
const CLIENT = '203.0.113.5';
const SPOOFED = '127.0.0.1';

function request(peer, xff, extra = {}) {
  return {
    socket: { remoteAddress: peer },
    ip: peer,
    headers: xff === undefined ? {} : { 'x-forwarded-for': xff },
    ...extra
  };
}

describe('getRequestIp trusted proxies', () => {
  const originalEnv = process.env.AIWAF_TRUSTED_PROXIES;

  beforeEach(() => {
    delete process.env.AIWAF_TRUSTED_PROXIES;
  });

  afterAll(() => {
    if (originalEnv === undefined) delete process.env.AIWAF_TRUSTED_PROXIES;
    else process.env.AIWAF_TRUSTED_PROXIES = originalEnv;
  });

  test('a direct public client cannot spoof its address', () => {
    expect(getRequestIp(request(PUBLIC_PEER, SPOOFED))).toBe(PUBLIC_PEER);
    expect(getRequestIp(request(`::ffff:${PUBLIC_PEER}`, SPOOFED))).toBe(PUBLIC_PEER);
    expect(getRequestIp(request(PUBLIC_PEER, undefined, { headers: { 'x-real-ip': SPOOFED } }))).toBe(PUBLIC_PEER);
  });

  test.each([
    ['ignores a spoofed prefix', `${SPOOFED}, ${CLIENT}`, CLIENT],
    ['skips trusted hops', `${CLIENT}, 10.0.0.2, 10.0.0.3`, CLIENT],
    ['keeps internal clients from choosing an address', '10.0.0.9, 10.0.0.5', '10.0.0.5'],
    ['stops at a malformed hop', `${SPOOFED}, garbage`, PROXY],
    ['stops at an unknown hop', `${CLIENT}, unknown`, PROXY],
    ['accepts an IPv4 port', `${CLIENT}:4711`, CLIENT],
    ['accepts a bracketed IPv6 port', '[2001:db8::1]:4711', '2001:db8::1'],
    ['normalizes IPv4-mapped addresses', `::ffff:${CLIENT}`, CLIENT],
    ['ignores an oversized header', '1.1.1.1,'.repeat(1000), PROXY]
  ])('from a trusted proxy it %s', (_name, xff, expected) => {
    expect(getRequestIp(request(PROXY, xff))).toBe(expected);
  });

  test('uses X-Real-IP only from a trusted peer without X-Forwarded-For', () => {
    expect(getRequestIp(request(PROXY, undefined, { headers: { 'x-real-ip': CLIENT } }))).toBe(CLIENT);
  });

  test('treats a missing peer as a local Unix socket', () => {
    expect(getRequestIp({ headers: { 'x-forwarded-for': CLIENT } })).toBe(CLIENT);
  });

  test('respects an address the framework already resolved', () => {
    const req = request(PUBLIC_PEER, SPOOFED, { ip: CLIENT });
    expect(getRequestIp(req)).toBe(CLIENT);
  });

  test('explicit configuration overrides the defaults', () => {
    expect(getRequestIp(request(PROXY, CLIENT), [PUBLIC_PEER])).toBe(PROXY);
    expect(getRequestIp(request(PUBLIC_PEER, CLIENT), [`${PUBLIC_PEER}/32`])).toBe(CLIENT);
    expect(getRequestIp(request(PROXY, CLIENT), [])).toBe(PROXY);
  });

  test('reads AIWAF_TRUSTED_PROXIES from the environment', () => {
    process.env.AIWAF_TRUSTED_PROXIES = `${PUBLIC_PEER}/32, 2001:db8::/32`;
    expect(getRequestIp(request(PUBLIC_PEER, CLIENT))).toBe(CLIENT);
    process.env.AIWAF_TRUSTED_PROXIES = '';
    expect(getRequestIp(request(PROXY, CLIENT))).toBe(PROXY);
  });

  test('invalid entries do not widen trust', () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    expect(getRequestIp(request(PUBLIC_PEER, SPOOFED), ['not-a-network', '10.0.0.0/99'])).toBe(PUBLIC_PEER);
    expect(warn).toHaveBeenCalledWith(expect.stringContaining('Ignoring invalid AIWAF_TRUSTED_PROXIES entry'));
    warn.mockRestore();
  });

  test('reuses the address the middleware resolved', () => {
    expect(getRequestIp(request(PROXY, CLIENT, { aiwafClientIp: '192.0.2.9' }))).toBe('192.0.2.9');
  });
});

describe('AIWAF_PROXY_HEADER', () => {
  const originalMode = process.env.AIWAF_PROXY_HEADER;

  afterEach(() => {
    if (originalMode === undefined) delete process.env.AIWAF_PROXY_HEADER;
    else process.env.AIWAF_PROXY_HEADER = originalMode;
  });

  const both = (xff, realIp) => request(PROXY, undefined, {
    headers: { ...(xff ? { 'x-forwarded-for': xff } : {}), ...(realIp ? { 'x-real-ip': realIp } : {}) }
  });

  test.each([
    // nginx that only sets X-Real-IP passes the client's own X-Forwarded-For through.
    ['x-real-ip', '8.8.8.8', CLIENT, CLIENT],
    ['x-real-ip', '8.8.8.8', undefined, PROXY],
    // A proxy that only appends X-Forwarded-For passes a client's X-Real-IP through.
    ['x-forwarded-for', undefined, '8.8.8.8', PROXY],
    ['x-forwarded-for', CLIENT, '8.8.8.8', CLIENT],
    ['auto', '8.8.8.8', CLIENT, '8.8.8.8'],
    ['bogus', undefined, CLIENT, CLIENT]
  ])('%s reads only the header the proxy sets', (mode, xff, realIp, expected) => {
    process.env.AIWAF_PROXY_HEADER = mode;
    expect(getRequestIp(both(xff, realIp))).toBe(expected);
  });

  test('the option overrides the environment variable', () => {
    process.env.AIWAF_PROXY_HEADER = 'auto';
    expect(getRequestIp(both('8.8.8.8', CLIENT))).toBe('8.8.8.8');
    expect(getRequestIp(both('8.8.8.8', CLIENT), undefined, 'x-real-ip')).toBe(CLIENT);
    expect(_resolveRequestIpInJavaScript(both('8.8.8.8', CLIENT), undefined, 'X-Real-IP')).toBe(CLIENT);
  });

  test('settings carry the option to the regular and native middleware', () => {
    delete process.env.AIWAF_PROXY_HEADER;
    const { normalizeSettings } = require('../lib/settingsCompat');
    expect(normalizeSettings({ proxyHeader: 'x-real-ip' }).AIWAF_PROXY_HEADER).toBe('x-real-ip');
    const { nativeOptionsFromSettings } = require('../lib/nativeSettings');
    expect(nativeOptionsFromSettings({ AIWAF_PROXY_HEADER: 'x-real-ip' }).options.proxyHeader).toBe('x-real-ip');
    expect(nativeOptionsFromSettings({}).options).not.toHaveProperty('proxyHeader');
  });
});

describe('trusted proxy shortcuts', () => {
  const CLOUDFLARE_PEER = '104.16.0.1';
  const CLOUDFLARE_PEER_V6 = '2606:4700::1';
  const originalEnv = process.env.AIWAF_TRUSTED_PROXIES;

  beforeEach(() => {
    delete process.env.AIWAF_TRUSTED_PROXIES;
  });

  afterAll(() => {
    if (originalEnv === undefined) delete process.env.AIWAF_TRUSTED_PROXIES;
    else process.env.AIWAF_TRUSTED_PROXIES = originalEnv;
  });

  test.each(['cloudflare', 'Cloudflare', ['cloudflare']])('%p trusts Cloudflare ranges only', configured => {
    expect(getRequestIp(request(CLOUDFLARE_PEER, CLIENT), configured)).toBe(CLIENT);
    expect(getRequestIp(request(CLOUDFLARE_PEER_V6, CLIENT), configured)).toBe(CLIENT);
    // Setting the option replaces the defaults, so a local proxy is no longer trusted.
    expect(getRequestIp(request(PROXY, CLIENT), configured)).toBe(PROXY);
    expect(getRequestIp(request(PUBLIC_PEER, CLIENT), configured)).toBe(PUBLIC_PEER);
  });

  test('default keeps the built-in ranges alongside cloudflare', () => {
    process.env.AIWAF_TRUSTED_PROXIES = 'default, cloudflare';
    expect(getRequestIp(request(PROXY, CLIENT))).toBe(CLIENT);
    expect(getRequestIp(request(CLOUDFLARE_PEER, CLIENT))).toBe(CLIENT);
    expect(getRequestIp(request(PROXY, `${CLIENT}, ${CLOUDFLARE_PEER}`))).toBe(CLIENT);
    expect(getRequestIp(request(PUBLIC_PEER, CLIENT))).toBe(PUBLIC_PEER);
  });

  test('the Cloudflare list has 22 ranges', () => {
    expect(CLOUDFLARE_PROXIES).toHaveLength(22);
  });
});

describe('untrusted peer warning', () => {
  let warn;

  beforeEach(() => {
    delete process.env.AIWAF_TRUSTED_PROXIES;
    resetUntrustedPeerWarning();
    warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  });

  afterEach(() => {
    warn.mockRestore();
    resetUntrustedPeerWarning();
  });

  const proxyWarnings = () => warn.mock.calls.map(([message]) => String(message))
    .filter(message => message.includes('untrusted peer'));

  test('is logged once for an untrusted peer sending X-Forwarded-For', () => {
    expect(getRequestIp(request(PUBLIC_PEER, CLIENT))).toBe(PUBLIC_PEER);
    expect(getRequestIp(request('198.51.100.8', CLIENT))).toBe('198.51.100.8');
    const messages = proxyWarnings();
    expect(messages).toHaveLength(1);
    expect(messages[0]).toContain('X-Forwarded-For');
    expect(messages[0]).toContain(PUBLIC_PEER);
    expect(messages[0]).toContain('default,cloudflare');
  });

  test('names X-Real-IP when only that header is sent', () => {
    const req = request(PUBLIC_PEER, undefined, { headers: { 'x-real-ip': CLIENT } });
    expect(getRequestIp(req)).toBe(PUBLIC_PEER);
    expect(proxyWarnings()[0]).toContain('X-Real-IP');
  });

  test.each([
    ['a direct client with no proxy headers', request(PUBLIC_PEER), undefined],
    ['a trusted proxy', request(PROXY, CLIENT), undefined],
    ['trusting no proxy on purpose', request(PUBLIC_PEER, CLIENT), ''],
    ['a local Unix socket', { socket: {}, headers: { 'x-forwarded-for': CLIENT } }, undefined]
  ])('is not logged for %s', (_name, req, configured) => {
    getRequestIp(req, configured);
    expect(proxyWarnings()).toEqual([]);
  });
});
