const fs = require('fs');
const path = require('path');
const geoStore = require('./geoStore');
const { evaluateGeoPolicy } = require('./geoPolicy');
const { getRequestIp, fromTrustedProxy } = require('./runtimeUtils');

let config = {
  enabled: false,
  blocked: [],
  allowed: [],
  resolver: null,
  mmdbPath: '',
  mmdbReader: null,
  cacheSeconds: 3600,
  cachePrefix: 'aiwaf:geo:',
  cache: new Map()
};

function normalizeCountry(value) {
  return String(value || '').trim().toUpperCase();
}

// The country of a database record: IPinfo's databases, bundled here, name it country_code;
// MaxMind's name it country.iso_code (or registered_country.iso_code).
function recordCountry(record) {
  return normalizeCountry(record?.country_code || record?.country?.iso_code || record?.registered_country?.iso_code);
}

// x-country-code is believed only from a trusted proxy, which sets it, as Java reads X-Country;
// from anyone else it's the client's own claim, which would choose its side of a country rule.
function headerCountry(req, trustedProxies) {
  return fromTrustedProxy(req, trustedProxies) ? normalizeCountry(req.headers?.['x-country-code']) : '';
}

function getCachedCountry(ip) {
  if (!ip || config.cacheSeconds <= 0) return '';
  const key = `${config.cachePrefix}${ip}`;
  const entry = config.cache.get(key);
  if (!entry) return '';
  if (Date.now() > entry.expiresAt) {
    config.cache.delete(key);
    return '';
  }
  return entry.country || '';
}

function setCachedCountry(ip, country) {
  if (!ip || config.cacheSeconds <= 0) return;
  const key = `${config.cachePrefix}${ip}`;
  config.cache.set(key, {
    country,
    expiresAt: Date.now() + config.cacheSeconds * 1000
  });
}

async function resolveCountry(req) {
  const ip = getRequestIp(req, config.trustedProxies, config.proxyHeader);
  const cached = getCachedCountry(ip);
  if (cached) {
    return { country: cached, ip };
  }

  if (typeof config.resolver === 'function') {
    try {
      const result = normalizeCountry(await config.resolver(req));
      if (result) setCachedCountry(ip, result);
      return { country: result, ip };
    } catch (err) {
      return { country: '', ip };
    }
  }

  if (config.mmdbReader) {
    try {
      if (ip) {
        const normalized = recordCountry(config.mmdbReader.get(ip));
        if (normalized) {
          setCachedCountry(ip, normalized);
          return { country: normalized, ip };
        }
      }
    } catch (err) {
      // Fall through to header fallback.
    }
  }

  // Fallback when no MMDB reader is available.
  const fallback = headerCountry(req, config.trustedProxies);
  if (fallback) setCachedCountry(ip, fallback);
  return { country: fallback, ip };
}

function tryLoadMmdbReader(mmdbPath) {
  if (!mmdbPath || !fs.existsSync(mmdbPath)) return null;
  try {
    // Optional dependency by design.
    // eslint-disable-next-line global-require, import/no-extraneous-dependencies
    const maxmind = require('maxmind');
    // maxmind 4 opens a database from its bytes; its openSync only throws, pointing to this.
    return new maxmind.Reader(fs.readFileSync(mmdbPath));
  } catch (err) {
    return null;
  }
}

function mmdbPath(opts) {
  const packagedDefault = path.resolve(__dirname, '..', 'geolock', 'ipinfo_lite.mmdb');
  const monorepoDefault = path.resolve(__dirname, '..', '..', 'py', 'aiwaf', 'core', 'geolock', 'ipinfo_lite.mmdb');
  return opts.AIWAF_GEO_MMDB_PATH
    ? path.resolve(opts.AIWAF_GEO_MMDB_PATH)
    : (fs.existsSync(packagedDefault) ? packagedDefault : monorepoDefault);
}

/**
 * A country lookup for the native pipeline, resolving as the regular geo check does: the
 * app's geoResolver when there is one (its promise is returned), otherwise the MMDB database,
 * then the x-country-code header from a trusted proxy, cached per address for AIWAF_GEO_CACHE_SECONDS.
 */
function createCountryLookup(opts = {}, trustedProxies, resolver = null) {
  // Opened on the first lookup, so converting options alone doesn't open the database.
  let reader;
  const cacheSeconds = Number.isFinite(Number(opts.AIWAF_GEO_CACHE_SECONDS)) ? Number(opts.AIWAF_GEO_CACHE_SECONDS) : 3600;
  const cache = new Map();
  const remember = (ip, country) => {
    if (!ip || !country || cacheSeconds <= 0) return country;
    // Bounded: a flood of new addresses drops the oldest entries instead of growing forever.
    if (cache.size >= 50000) cache.delete(cache.keys().next().value);
    cache.set(ip, { country, expiresAt: Date.now() + cacheSeconds * 1000 });
    return country;
  };
  return req => {
    const ip = getRequestIp(req, trustedProxies, opts.AIWAF_PROXY_HEADER);
    const entry = ip && cache.get(ip);
    if (entry) {
      if (Date.now() <= entry.expiresAt) return entry.country;
      cache.delete(ip);
    }
    if (typeof resolver === 'function') {
      // As the regular check: the app's resolver alone, which may be asynchronous; a failure finds
      // no country.
      const settle = value => remember(ip, normalizeCountry(value));
      try {
        const result = resolver(req);
        return result && typeof result.then === 'function' ? result.then(settle, () => '') : settle(result);
      } catch (_) {
        return '';
      }
    }
    if (reader === undefined) reader = tryLoadMmdbReader(mmdbPath(opts));
    if (reader && ip) {
      try {
        const country = recordCountry(reader.get(ip));
        if (country) return remember(ip, country);
      } catch (_) {
        // Fall through to the header, as the regular check does.
      }
    }
    return remember(ip, headerCountry(req, trustedProxies));
  };
}

module.exports = {
  createCountryLookup,
  init(opts = {}) {
    const packagedDefault = path.resolve(__dirname, '..', 'geolock', 'ipinfo_lite.mmdb');
    const monorepoDefault = path.resolve(
      __dirname,
      '..',
      '..',
      'py',
      'aiwaf',
      'core',
      'geolock',
      'ipinfo_lite.mmdb'
    );
    const resolvedPath = opts.AIWAF_GEO_MMDB_PATH
      ? path.resolve(opts.AIWAF_GEO_MMDB_PATH)
      : (fs.existsSync(packagedDefault) ? packagedDefault : monorepoDefault);
    config = {
      enabled: !!opts.AIWAF_GEO_BLOCK_ENABLED,
      blocked: (opts.AIWAF_GEO_BLOCK_COUNTRIES || []).map(normalizeCountry),
      allowed: (opts.AIWAF_GEO_ALLOW_COUNTRIES || []).map(normalizeCountry),
      resolver: opts.geoResolver || null,
      mmdbPath: resolvedPath,
      mmdbReader: tryLoadMmdbReader(resolvedPath),
      trustedProxies: opts.AIWAF_TRUSTED_PROXIES,
      proxyHeader: opts.AIWAF_PROXY_HEADER,
      cacheSeconds: Number.isFinite(Number(opts.AIWAF_GEO_CACHE_SECONDS))
        ? Number(opts.AIWAF_GEO_CACHE_SECONDS)
        : 3600,
      cachePrefix: opts.AIWAF_GEO_CACHE_PREFIX || 'aiwaf:geo:',
      cache: new Map()
    };
    geoStore.initialize().catch(() => {});
  },

  async check(req) {
    if (!config.enabled) {
      return { blocked: false, country: '' };
    }

    // If both allow and block lists are empty, then geo-blocking is effectively disabled
    // for static rules. Return no blocking and no country.
    if (config.allowed.length === 0 && config.blocked.length === 0) {
      return { blocked: false, country: '' };
    }

    const result = await resolveCountry(req);
    const country = result.country;
    if (!country) {
      return { blocked: false, country: '' };
    }

    let dynamicBlocked = [];
    try {
      dynamicBlocked = await geoStore.isBlockedCountry(country) ? [country] : [];
    } catch (err) {
      dynamicBlocked = [];
    }

    const decision = evaluateGeoPolicy({
      country,
      allowCountries: config.allowed,
      blockCountries: config.blocked,
      dynamicBlocked
    });

    if (decision.shouldBlock) {
      return { blocked: true, country: decision.country, reason: decision.reason };
    }

    return { blocked: false, country: decision.country };
  }
};
