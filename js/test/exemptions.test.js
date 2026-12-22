const exemptions = require('../lib/exemptions');

describe('exemptions module contract', () => {
  test('exports initialization and decision helpers', () => {
    expect(exemptions).toEqual(expect.objectContaining({
      init: expect.any(Function),
      isExemptRequest: expect.any(Function),
      shouldSkipKeyword: expect.any(Function)
    }));
  });
});

test('an exempt path covers itself and the paths below it, not look-alikes', async () => {
  const exemptions = require('../lib/exemptions');
  exemptions.init({ AIWAF_EXEMPT_PATHS: ['/health', '/static/'], AIWAF_EXEMPTIONS_DB: false });
  for (const path of ['/health', '/health/live', '/static', '/static/app.css']) {
    expect(await exemptions.isExemptRequest('203.0.113.5', path)).toBe(true);
  }
  for (const path of ['/healthz', '/healthcare/records', '/health-admin', '/staticx']) {
    expect(await exemptions.isExemptRequest('203.0.113.5', path)).toBe(false);
  }
});
