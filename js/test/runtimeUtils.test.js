const runtimeUtils = require('../lib/runtimeUtils');

describe('runtime utils parity helpers', () => {
  test('detects static files and private IPs', () => {
    expect(runtimeUtils.isStaticFile('/assets/app.css')).toBe(true);
    expect(runtimeUtils.isStaticFile('/api/users')).toBe(false);
    expect(runtimeUtils.isPrivateIp('10.1.2.3')).toBe(true);
    expect(runtimeUtils.isPrivateIp('8.8.8.8')).toBe(false);
  });

  test('sanitizes headers and parses user agents', () => {
    expect(runtimeUtils.sanitizeHeaderValue(`abc${String.fromCharCode(1)}def`, 3)).toBe('abc...');
    expect(runtimeUtils.parseUserAgent('Mozilla/5.0 Windows Chrome/120').browser).toBe('chrome');
    expect(runtimeUtils.parseUserAgent('Mozilla/5.0 Windows Chrome/120').os).toBe('windows');
  });

  test('generates stable request fingerprints', () => {
    const req = {
      method: 'GET',
      headers: {
        'user-agent': 'ua',
        accept: '*/*',
        'accept-language': 'en',
        'accept-encoding': 'gzip',
        connection: 'keep-alive'
      }
    };
    expect(runtimeUtils.getRequestFingerprint(req)).toHaveLength(16);
    expect(runtimeUtils.getRequestFingerprint(req)).toBe(runtimeUtils.getRequestFingerprint(req));
  });

  test('extracts request IPs, allowlists, and redacted extended details', () => {
    const req = {
      method: 'POST',
      url: '/submit',
      headers: {
        'x-forwarded-for': '::ffff:203.0.113.7, 10.0.0.1',
        authorization: 'secret',
        accept: 'application/json'
      }
    };
    expect(runtimeUtils.getRequestIp(req)).toBe('203.0.113.7');
    expect(runtimeUtils.ipInAllowlist('203.0.113.7', ['203.0.113.*'])).toBe(true);
    const details = runtimeUtils.extractExtendedRequestInfo(req, { enabled: true });
    expect(details.ip).toBe('203.0.113.7');
    expect(details.headers.authorization).toBe('[redacted]');
    expect(runtimeUtils.extractExtendedRequestInfo(req, { enabled: false })).toBeNull();
  });

  test('rate limiter follows the python helper contract', () => {
    const limiter = new runtimeUtils.RateLimiter();
    expect(limiter.isRateLimited('1.2.3.4', '/a', 2, 60)).toBe(false);
    expect(limiter.isRateLimited('1.2.3.4', '/b', 2, 60)).toBe(false);
    expect(limiter.isRateLimited('1.2.3.4', '/c', 2, 60)).toBe(true);
  });

  test('counts IPv6 addresses by their /64 network for rate limits', () => {
    const { rateLimitAddress } = runtimeUtils;
    expect(rateLimitAddress('2001:db8:1:2:aaaa:bbbb:cccc:dddd')).toBe('2001:db8:1:2::/64');
    expect(rateLimitAddress('2001:DB8:1:2::1')).toBe(rateLimitAddress('2001:db8:1:2::ffff'));
    expect(rateLimitAddress('2001:db8:1:2::1.2.3.4')).toBe('2001:db8:1:2::/64');
    expect(rateLimitAddress('2001:db8:1:3::1')).not.toBe(rateLimitAddress('2001:db8:1:2::1'));
    expect(rateLimitAddress('203.0.113.5')).toBe('203.0.113.5');
    expect(rateLimitAddress('::ffff:203.0.113.5')).toBe('::ffff:203.0.113.5');
    expect(rateLimitAddress('unknown')).toBe('unknown');
  });
});
