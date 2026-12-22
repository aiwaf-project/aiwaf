const blocklistManager = require('../lib/blocklistManager');
const rateLimiter = require('../lib/rateLimiter');

describe('rateLimiter', () => {
  afterEach(() => rateLimiter.cleanup());

  test('unavailable external cache fails closed by default without leaking backend details', async () => {
    const cache = Object.fromEntries(['lPush', 'expire', 'lLen', 'lRange'].map(name =>
      [name, jest.fn().mockRejectedValue(new Error('redis://secret-password@private-host'))]));
    const blocklist = jest.spyOn(blocklistManager, 'isBlocked').mockResolvedValue(false);
    await rateLimiter.init({ cache });
    await expect(rateLimiter.record('93.1.2.3')).rejects.toMatchObject({ code: 'AIWAF_RATE_CACHE_UNAVAILABLE', message: 'Rate cache unavailable' });
    await expect(rateLimiter.isBlocked('93.1.2.3')).rejects.toMatchObject({ code: 'AIWAF_RATE_CACHE_UNAVAILABLE' });
    await rateLimiter.init({ cache, AIWAF_RATE_CACHE_FAILURE_MODE: 'open' });
    await expect(rateLimiter.record('93.1.2.3')).resolves.toBeUndefined();
    await expect(rateLimiter.isBlocked('93.1.2.3')).resolves.toBe(false);
    blocklist.mockRestore();
  });

  test('a flood is counted inside the window, and an external list stays bounded', async () => {
    // As Redis keeps them: lists last until their key expires, and each push renews the expiry.
    const lists = new Map();
    const cache = {
      lPush: async (key, value) => { (lists.get(key) || lists.set(key, []).get(key)).unshift(value); },
      expire: async () => true,
      lLen: async key => (lists.get(key) || []).length,
      lRange: async key => [...(lists.get(key) || [])],
      lTrim: async (key, start, end) => { const list = lists.get(key); if (list) list.length = Math.min(list.length, end + 1); }
    };
    const block = jest.spyOn(blocklistManager, 'block').mockResolvedValue(undefined);
    jest.spyOn(blocklistManager, 'isBlocked').mockResolvedValue(false);
    await rateLimiter.init({ WINDOW_SEC: 1, MAX_REQ: 3, FLOOD_REQ: 5, cache });
    const now = jest.spyOn(Date, 'now');
    // A slow client: never more than one request a window, for many windows.
    for (let i = 0; i < 20; i++) {
      now.mockReturnValue(1_000_000 + i * 1_500);
      expect(await rateLimiter.record('203.0.113.20')).toBeUndefined();
    }
    expect(block).not.toHaveBeenCalled();
    expect(lists.get('ratelimit:203.0.113.20').length).toBe(6);
    // A burst inside one window is still a flood.
    now.mockReturnValue(2_000_000);
    const results = [];
    for (let i = 0; i < 7; i++) results.push(await rateLimiter.record('203.0.113.21'));
    expect(results).toEqual([undefined, undefined, undefined, undefined, undefined, true, true]);
    expect(block).toHaveBeenCalledWith('203.0.113.21', 'flood');
    jest.restoreAllMocks();
  });

  test('a route with its own window counts its own requests, for that whole window', async () => {
    jest.spyOn(blocklistManager, 'block').mockResolvedValue(undefined);
    jest.spyOn(blocklistManager, 'isBlocked').mockResolvedValue(false);
    const login = { WINDOW_SEC: 3600, MAX_REQ: 5, FLOOD_REQ: 50 };
    const now = jest.spyOn(Date, 'now');
    let t = 1_000_000_000;
    now.mockImplementation(() => t);
    // In memory: five attempts two minutes apart, cleanup running, many page views between.
    await rateLimiter.init({ WINDOW_SEC: 60, MAX_REQ: 100, FLOOD_REQ: 200 });
    for (let i = 0; i < 5; i++) {
      await rateLimiter.record('203.0.113.24', login);
      for (let v = 0; v < 3; v++) await rateLimiter.record('203.0.113.24');
      rateLimiter.cleanupExpired();
      t += 120_000;
    }
    // Page views don't count against the login limit...
    expect(await rateLimiter.isBlocked('203.0.113.24', login)).toBe(false);
    // ...and the sixth attempt, 10 minutes after the first, is over it.
    await rateLimiter.record('203.0.113.24', login);
    expect(await rateLimiter.isBlocked('203.0.113.24', login)).toBe(true);

    // With an external cache, another route's request can't shorten the login list's expiry.
    const expiries = new Map();
    const lists = new Map();
    const cache = {
      lPush: async (key, value) => { (lists.get(key) || lists.set(key, []).get(key)).unshift(value); },
      expire: async (key, seconds) => { expiries.set(key, seconds); },
      lLen: async key => (lists.get(key) || []).length,
      lRange: async key => [...(lists.get(key) || [])]
    };
    await rateLimiter.init({ WINDOW_SEC: 60, MAX_REQ: 100, FLOOD_REQ: 200, cache });
    await rateLimiter.record('203.0.113.25', login);
    await rateLimiter.record('203.0.113.25');
    expect(expiries.get('ratelimit:203.0.113.25:w3600')).toBe(7200);
    expect(expiries.get('ratelimit:203.0.113.25')).toBe(120);
    jest.restoreAllMocks();
  });

  test('the in-memory list is trimmed without hiding a flood', async () => {
    const block = jest.spyOn(blocklistManager, 'block').mockResolvedValue(undefined);
    await rateLimiter.init({ WINDOW_SEC: 60, MAX_REQ: 3, FLOOD_REQ: 5 });
    const results = [];
    for (let i = 0; i < 12; i++) results.push(await rateLimiter.record('203.0.113.22'));
    // Only the newest six are kept, and six inside the window is still a flood.
    expect(results.slice(0, 5)).toEqual([undefined, undefined, undefined, undefined, undefined]);
    expect(results.slice(5)).toEqual(Array(7).fill(true));
    expect(block).toHaveBeenCalledWith('203.0.113.22', 'flood');
    jest.restoreAllMocks();
  });

  test('uses fallback cache operations and performs cleanup', async () => {
    jest.spyOn(blocklistManager, 'isBlocked').mockResolvedValue(false);
    await rateLimiter.init({ WINDOW_SEC: 1, MAX_REQ: 1, FLOOD_REQ: 20 });
    await rateLimiter.record('203.0.113.9');
    expect(await rateLimiter.isBlocked('203.0.113.9')).toBe(false);
    await rateLimiter.record('203.0.113.9');
    expect(await rateLimiter.isBlocked('203.0.113.9')).toBe(true);

    rateLimiter.cleanupExpired();
    const now = Date.now();
    jest.spyOn(Date, 'now').mockReturnValue(now + 3000);
    rateLimiter.cleanupExpired();
    expect(await rateLimiter.isBlocked('203.0.113.9')).toBe(false);
    Date.now.mockRestore();

    rateLimiter.cleanup();
    blocklistManager.isBlocked.mockRestore();
  });
});
