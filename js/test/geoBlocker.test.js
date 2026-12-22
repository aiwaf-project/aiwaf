const fs = require('fs');
const path = require('path');

describe('geoBlocker MMDB lookup', () => {
  let mmdbPath;

  beforeEach(() => {
    jest.resetModules();
    const baseDir = path.join(process.cwd(), 'logs', 'test-mmdb');
    fs.mkdirSync(baseDir, { recursive: true });
    mmdbPath = path.join(baseDir, 'test.mmdb');
    fs.writeFileSync(mmdbPath, '');

    // maxmind 4's API: a Reader over the database's bytes. IPinfo records name country_code.
    jest.doMock('maxmind', () => ({ Reader: function Reader() { return { get: () => ({ country_code: 'US' }) }; } }));

    jest.doMock('../lib/geoStore', () => ({
      initialize: jest.fn(async () => {}),
      isBlockedCountry: jest.fn(async () => false)
    }));
  });

  afterEach(() => {
    jest.restoreAllMocks();
    try {
      fs.rmSync(path.dirname(mmdbPath), { recursive: true, force: true });
    } catch (err) {
      // noop
    }
  });

  it('blocks based on MMDB lookup', async () => {
    let result;
    jest.isolateModules(() => {
      const geoBlocker = require('../lib/geoBlocker');
      geoBlocker.init({
        AIWAF_GEO_BLOCK_ENABLED: true,
        AIWAF_GEO_BLOCK_COUNTRIES: ['US'],
        AIWAF_GEO_MMDB_PATH: mmdbPath
      });
      result = geoBlocker.check({
        headers: { 'x-forwarded-for': '203.0.113.10' }
      });
    });
    result = await result;

    expect(result.blocked).toBe(true);
    expect(result.country).toBe('US');
  });

  it('skips blocking when allow/block lists are empty', async () => {
    let result;
    jest.doMock('../lib/geoStore', () => ({
      initialize: jest.fn(async () => {}),
      isBlockedCountry: jest.fn(async () => true)
    }));

    jest.isolateModules(() => {
      const geoBlocker = require('../lib/geoBlocker');
      geoBlocker.init({
        AIWAF_GEO_BLOCK_ENABLED: true,
        AIWAF_GEO_BLOCK_COUNTRIES: [],
        AIWAF_GEO_ALLOW_COUNTRIES: [],
        AIWAF_GEO_MMDB_PATH: mmdbPath
      });
      result = geoBlocker.check({
        headers: { 'x-forwarded-for': '203.0.113.10' }
      });
    });
    result = await result;

    expect(result.blocked).toBe(false);
    expect(result.country).toBe('');
  });

  it('uses the shared monorepo MMDB when no packaged copy exists', () => {
    jest.doMock('maxmind', () => ({ Reader: function Reader() { return { get: jest.fn() }; } }));
    const packaged = path.resolve(__dirname, '..', 'geolock', 'ipinfo_lite.mmdb');
    const existsSync = fs.existsSync.bind(fs);
    jest.spyOn(fs, 'existsSync').mockImplementation(file => file === packaged ? false : existsSync(file));
    const opened = jest.spyOn(fs, 'readFileSync').mockImplementation(() => Buffer.alloc(0));

    jest.isolateModules(() => {
      const geoBlocker = require('../lib/geoBlocker');
      geoBlocker.init({ AIWAF_GEO_BLOCK_ENABLED: true });
    });

    expect(opened).toHaveBeenCalledWith(path.resolve(
      __dirname,
      '..',
      '..',
      'py',
      'aiwaf',
      'core',
      'geolock',
      'ipinfo_lite.mmdb'
    ));
  });

  it('prefers the MMDB shipped in the npm package', () => {
    const packaged = path.resolve(__dirname, '..', 'geolock', 'ipinfo_lite.mmdb');
    jest.doMock('maxmind', () => ({ Reader: function Reader() { return { get: jest.fn() }; } }));
    const existsSync = fs.existsSync.bind(fs);
    jest.spyOn(fs, 'existsSync').mockImplementation(file => file === packaged || existsSync(file));
    const opened = jest.spyOn(fs, 'readFileSync').mockImplementation(() => Buffer.alloc(0));
    jest.isolateModules(() => {
      require('../lib/geoBlocker').init({ AIWAF_GEO_BLOCK_ENABLED: true });
    });
    expect(opened).toHaveBeenCalledWith(packaged);
  });

  it('gives the native pipeline a synchronous lookup: database first, then a trusted proxy\'s header, cached', () => {
    jest.isolateModules(() => {
      const gets = jest.fn(ip => (ip === '203.0.113.10' ? { country: { iso_code: 'us' } } : null));
      jest.doMock('maxmind', () => ({ Reader: function Reader() { return { get: gets }; } }));
      const { createCountryLookup } = require('../lib/geoBlocker');
      const lookup = createCountryLookup({ AIWAF_GEO_MMDB_PATH: mmdbPath }, 'default');
      expect(gets).not.toHaveBeenCalled();
      const from = (ip, headers = {}) => ({ socket: { remoteAddress: ip }, headers });
      expect(lookup(from('203.0.113.10'))).toBe('US');
      expect(lookup(from('203.0.113.10'))).toBe('US');
      expect(gets).toHaveBeenCalledTimes(1);
      // The header names the country only when a trusted proxy sent it.
      expect(lookup(from('203.0.113.11', { 'x-country-code': 'fr' }))).toBe('');
      expect(lookup(from('10.0.0.2', { 'x-country-code': 'fr', 'x-forwarded-for': '203.0.113.13' }))).toBe('FR');
      expect(lookup(from('203.0.113.12'))).toBe('');
      // Without a cache, every request is looked up.
      const uncached = createCountryLookup({ AIWAF_GEO_MMDB_PATH: mmdbPath, AIWAF_GEO_CACHE_SECONDS: 0 }, 'default');
      uncached(from('203.0.113.10'));
      uncached(from('203.0.113.10'));
      expect(gets).toHaveBeenCalledTimes(6);
    });
  });

  it('reads the bundled database with the installed maxmind, and ignores a client\'s own country', async () => {
    jest.dontMock('maxmind');
    const bundled = path.resolve(__dirname, '..', '..', 'py', 'aiwaf', 'core', 'geolock', 'ipinfo_lite.mmdb');
    if (!fs.existsSync(bundled)) return;
    let check;
    let lookup;
    jest.isolateModules(() => {
      const geoBlocker = require('../lib/geoBlocker');
      geoBlocker.init({ AIWAF_GEO_BLOCK_ENABLED: true, AIWAF_GEO_BLOCK_COUNTRIES: ['US'], AIWAF_GEO_MMDB_PATH: bundled, AIWAF_TRUSTED_PROXIES: '' });
      check = geoBlocker.check;
      lookup = geoBlocker.createCountryLookup({ AIWAF_GEO_MMDB_PATH: bundled }, '');
    });
    const from = (ip, headers = {}) => ({ socket: { remoteAddress: ip }, headers });
    expect(await check(from('8.8.8.8', { 'x-country-code': 'DE' }))).toEqual(expect.objectContaining({ blocked: true, country: 'US' }));
    expect((await check(from('198.51.100.3', { 'x-country-code': 'US' }))).blocked).toBe(false);
    expect(lookup(from('8.8.8.8', { 'x-country-code': 'DE' }))).toBe('US');
    expect(lookup(from('198.51.100.3', { 'x-country-code': 'US' }))).toBe('');
  });
});
