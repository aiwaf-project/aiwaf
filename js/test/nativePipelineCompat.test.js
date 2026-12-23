// The native adapter must keep working with an engine whose pipeline lacks optional features. The
// request checks aren't optional: without them it must refuse to start.
const mockProfiles = [];
let mockWithoutScanner = false;
jest.mock('../lib/wasmAdapter', () => ({
  loadWasm: async () => {
    const real = await jest.requireActual('../lib/wasmAdapter').loadWasm();
    return mockWithoutScanner ? { ...real, MultipartScanner: undefined } : real;
  },
  createRequestPipeline: async profile => {
    mockProfiles.push(profile);
    // Older engines reject monitor mode when they're constructed.
    if (profile.sql_mode === 'monitor') throw new Error('Unsupported native policy');
    return {
    // An older engine: no supports() method.
    native: { begin: () => '{"context":"1","status":0,"reason":""}', finish: () => '{}', free: jest.fn(), diagnostics: () => '{}' },
    setModel: () => {}
    };
  }
}));
const fs = require('fs');
const os = require('os');
const path = require('path');
const createNative = require('../lib/nativePipeline');

const temp = () => fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-native-compat-'));

test('an engine without the multipart scanner fails at startup, not on each upload', async () => {
  mockWithoutScanner = true;
  const open = jest.spyOn(fs, 'openSync');
  const close = jest.spyOn(fs, 'closeSync');
  try {
    await expect(createNative({ dataDir: temp(), manifestPath: path.join(temp(), 'missing.json') })).rejects.toThrow('need aiwaf-wasm 0.2.21 or newer');
    expect(open).toHaveBeenCalled();
    expect(close).toHaveBeenCalledTimes(open.mock.calls.length);
  } finally { mockWithoutScanner = false; open.mockRestore(); close.mockRestore(); }
});

test('path rules without RATE_LIMIT work with an older engine', async () => {
  const middleware = await createNative({ dataDir: temp(), persistBlocks: false, profile: { enabled: [] },
    manifestPath: path.join(temp(), 'missing.json'), pathRules: [{ PREFIX: '/health/', DISABLE: ['rate_limit'] }] });
  middleware.close();
});

test('an older engine runs without keyword learning rather than learn the app\'s own route words', async () => {
  const middleware = await createNative({ dataDir: temp(), persistBlocks: false,
    profile: { enabled: [], learning: true, learn_legitimate_keywords: ['checkout'] },
    manifestPath: path.join(temp(), 'missing.json') });
  const profile = mockProfiles.at(-1);
  expect(profile.learning).toBe(false);
  expect(profile).not.toHaveProperty('learn_legitimate_keywords');
  middleware.close();
});

test('RATE_LIMIT rules need a newer engine and fail at startup', async () => {
  await expect(createNative({ dataDir: temp(), persistBlocks: false, profile: { enabled: [] },
    manifestPath: path.join(temp(), 'missing.json'), pathRules: [{ PREFIX: '/api/', RATE_LIMIT: { MAX: 1 } }] }))
    .rejects.toThrow(/needs a newer aiwaf-wasm/);
});

test('monitor mode on an older engine fails at startup with an upgrade message', async () => {
  await expect(createNative({ dataDir: temp(), persistBlocks: false, profile: { sql_mode: 'monitor' },
    manifestPath: path.join(temp(), 'missing.json') })).rejects.toThrow(/sql_mode "monitor" needs a newer aiwaf-wasm/);
});

test('uuidResolver on an older engine fails at startup with an upgrade message', async () => {
  await expect(createNative({ dataDir: temp(), persistBlocks: false, profile: { enabled: [] },
    manifestPath: path.join(temp(), 'missing.json'), uuidResolver: async () => true })).rejects.toThrow(/uuidResolver needs a newer aiwaf-wasm/);
});

test('stores on an older engine fail at startup, or fall back to dataDir when asked', async () => {
  const stores = { isBlocked() {}, isExempted() {}, topKeywords() {}, blockedCountries() {}, block() {}, learn() {} };
  const base = { dataDir: temp(), profile: { enabled: [] }, manifestPath: path.join(temp(), 'missing.json'), stores };
  await expect(createNative(base)).rejects.toThrow(/stores needs a newer aiwaf-wasm/);
  const logger = { warn: jest.fn() };
  const middleware = await createNative({ ...base, storesFallback: 'csv', logger });
  expect(logger.warn).toHaveBeenCalledWith(expect.stringContaining('kept in dataDir'));
  expect(fs.existsSync(path.join(base.dataDir, 'native_blocks.csv'))).toBe(true);
  middleware.close();
});

test('a rate counter on an older engine fails at startup, or counts per worker when asked', async () => {
  const base = { dataDir: temp(), persistBlocks: false, profile: { enabled: [] }, manifestPath: path.join(temp(), 'missing.json'),
    rateCounter: { count: async () => 1 } };
  await expect(createNative(base)).rejects.toThrow(/rateCounter needs a newer aiwaf-wasm/);
  const logger = { warn: jest.fn() };
  const middleware = await createNative({ ...base, rateCounterFallback: 'memory', logger });
  expect(logger.warn).toHaveBeenCalledWith(expect.stringContaining('counted in each worker'));
  middleware.close();
});
