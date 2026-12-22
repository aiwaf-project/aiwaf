const uuidDetector = require('../lib/uuidDetector');

describe('uuidDetector', () => {
  it('flags non-uuid path segments', async () => {
    uuidDetector.init({ uuidRoutePrefix: '/user' });
    const req = { path: '/user/not-a-uuid' };
    const result = await uuidDetector.isSuspicious(req);
    expect(result).toBe(true);
  });

  it('uses resolver when provided', async () => {
    uuidDetector.init({
      uuidRoutePrefix: '/user',
      uuidResolver: async (uuid) => uuid !== '00000000-0000-0000-0000-000000000000'
    });
    const req = { path: '/user/00000000-0000-0000-0000-000000000000' };
    const result = await uuidDetector.isSuspicious(req);
    expect(result).toBe(true);
  });

  it('applies only to uuid routes, or to an explicit prefix when routes are unknown', () => {
    uuidDetector.init({});
    expect(uuidDetector.applies({ params: { name: 'alice' } }, null)).toBe(false);
    expect(uuidDetector.applies({}, null)).toBe(false);
    expect(uuidDetector.applies({}, false)).toBe(false);
    expect(uuidDetector.applies({}, true)).toBe(true);
    expect(uuidDetector.applies({ params: { uuid: 'x' } }, true)).toBe(true);
    uuidDetector.init({ uuidRoutePrefix: '/user' });
    expect(uuidDetector.applies({}, null)).toBe(true);
    expect(uuidDetector.applies({ params: { name: 'alice' } }, false)).toBe(true);
  });
});
