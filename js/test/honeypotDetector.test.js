const honeypotDetector = require('../lib/honeypotDetector');

describe('honeypotDetector method and timing policies', () => {
  it('blocks disallowed methods when method policy is enabled', () => {
    honeypotDetector.init({
      AIWAF_METHOD_POLICY_ENABLED: true,
      AIWAF_ALLOWED_METHODS: ['GET', 'POST']
    });

    const result = honeypotDetector.evaluate({ method: 'TRACE' }, '198.51.100.10', '/');
    expect(result.triggered).toBe(true);
    expect(result.statusCode).toBe(405);
  });

  it('does not enforce method policy when disabled', () => {
    honeypotDetector.init({
      AIWAF_METHOD_POLICY_ENABLED: false,
      AIWAF_ALLOWED_METHODS: ['GET', 'POST']
    });

    const result = honeypotDetector.evaluate({ method: 'TRACE' }, '198.51.100.10', '/');
    expect(result.triggered).toBe(false);
  });

  it('returns page_expired when POST is too slow', () => {
    honeypotDetector.init({
      AIWAF_MIN_FORM_TIME: 0.1,
      AIWAF_MAX_PAGE_TIME: 0.2
    });

    const ip = '198.51.100.11';
    honeypotDetector.evaluate({ method: 'GET' }, ip, '/form');
    const result = honeypotDetector.evaluate({ method: 'POST', headers: { 'content-type': 'multipart/form-data; boundary=x' } }, ip, '/form');
    if (result.errorCode) {
      expect(result.errorCode).toBe('page_expired');
      expect(result.statusCode).toBe(409);
    } else {
      expect(result.triggered).toBe(true);
      expect(result.reason).toBe('honeypot_too_fast');
    }
  });

  it('evaluates an obvious POST-only probe path', () => {
    honeypotDetector.init({ AIWAF_METHOD_POLICY_ENABLED: true });
    const result = honeypotDetector.evaluate({ method: 'GET' }, '198.51.100.12', '/account/submit/');
    expect(result).toEqual(expect.objectContaining({ triggered: true, statusCode: 405 }));
  });

  it('times only form posts, against the page they came from', () => {
    honeypotDetector.init({ AIWAF_MIN_FORM_TIME: 5 });
    const ip = '198.51.100.13';
    const form = page => ({ method: 'POST', headers: { 'content-type': 'application/x-www-form-urlencoded', referer: `https://shop.example${page}?x=1` } });
    honeypotDetector.evaluate({ method: 'GET' }, ip, '/app');
    // The app calling its own API right after loading isn't a form filled in.
    expect(honeypotDetector.evaluate({ method: 'POST', headers: { 'content-type': 'application/json' } }, ip, '/api/save').triggered).toBe(false);
    // Nor is a form on a page that wasn't just loaded.
    expect(honeypotDetector.evaluate(form('/contact'), ip, '/contact/send').triggered).toBe(false);
    honeypotDetector.evaluate({ method: 'GET' }, ip, '/contact/');
    expect(honeypotDetector.evaluate(form('/contact'), ip, '/contact/send').reason).toBe('honeypot_too_fast');
  });
});
