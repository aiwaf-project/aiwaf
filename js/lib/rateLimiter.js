const NodeCache = require('node-cache');
const blocklistManager = require('./blocklistManager');
const { rateLimitAddress } = require('./runtimeUtils');

let cacheBackend;
let opts;
let cleanupInterval;
// The largest request limit any route has used: what a client's list must keep (see record()).
let largestKeep = 0;

// A client's requests, one list per window. A route whose RATE_LIMIT sets its own window (a
// login route allowing 5 an hour, say) counts its own list: one shared list would be cut to the
// shorter window by every other request, or, kept an hour, count every page the client viewed.
const WINDOW_SUFFIX = /:w(\d+(?:\.\d+)?)$/;
function rateKey(ip, effective) {
  const base = `ratelimit:${rateLimitAddress(ip)}`;
  return effective.WINDOW_SEC === opts.WINDOW_SEC ? base : `${base}:w${effective.WINDOW_SEC}`;
}
function windowOf(key) {
  const match = WINDOW_SUFFIX.exec(key);
  return match ? Number(match[1]) : opts.WINDOW_SEC;
}

function unavailable() {
  const error = new Error('Rate cache unavailable');
  error.code = 'AIWAF_RATE_CACHE_UNAVAILABLE';
  return error;
}

// useClones: false: each address's list is read and written on every request, and copying it each
// time cost more than the rest of the rate check. The lists are only changed here.
const defaultMemoryCache = new NodeCache({ stdTTL: 60, checkperiod: 120, useClones: false }); // Auto cleanup every 2 minutes

const fallbackCache = {
  lPush: async (key, value) => {
    const arr = defaultMemoryCache.get(key) || [];
    arr.unshift(value);
    defaultMemoryCache.set(key, arr, windowOf(key) * 2); // Keep for 2x the key's window
  },
  expire: (key, ttl) => Promise.resolve(defaultMemoryCache.ttl(key, ttl)),
  lRange: async (key, start, end) => {
    const arr = defaultMemoryCache.get(key) || [];
    const normalizedEnd = end < 0 ? arr.length - 1 : end;
    return arr.slice(start, normalizedEnd + 1);
  },
  // Keeps the first entries, start to end, as Redis LTRIM does (here start is always 0).
  lTrim: async (key, start, end) => {
    const arr = defaultMemoryCache.get(key);
    if (Array.isArray(arr) && arr.length > end + 1) arr.length = end + 1;
  }
};

// Additional cleanup for old timestamps within arrays
function cleanupOldTimestamps() {
  const now = Date.now();

  const keys = defaultMemoryCache.keys();
  for (const key of keys) {
    if (key.startsWith('ratelimit:')) {
      const arr = defaultMemoryCache.get(key);
      if (Array.isArray(arr)) {
        const cutoff = now - windowOf(key) * 2 * 1000; // Keep 2x the key's window
        const filtered = arr.filter(timestamp => timestamp > cutoff);
        if (filtered.length !== arr.length) {
          if (filtered.length > 0) {
            defaultMemoryCache.set(key, filtered, windowOf(key) * 2);
          } else {
            defaultMemoryCache.del(key);
          }
        }
      }
    }
  }
}

function getEffectiveOpts(overrides = {}) {
  const windowSec = Number(
    overrides.WINDOW_SEC
      ?? overrides.WINDOW
      ?? overrides.window_seconds
      ?? overrides.windowSeconds
      ?? opts.WINDOW_SEC
  );
  const maxReq = Number(
    overrides.MAX_REQ
      ?? overrides.MAX
      ?? overrides.max_requests
      ?? overrides.maxRequests
      ?? opts.MAX_REQ
  );
  const floodReq = Number(
    overrides.FLOOD_REQ
      ?? overrides.FLOOD
      ?? overrides.flood_threshold
      ?? overrides.floodThreshold
      ?? opts.FLOOD_REQ
  );

  return {
    WINDOW_SEC: Number.isFinite(windowSec) ? windowSec : opts.WINDOW_SEC,
    MAX_REQ: Number.isFinite(maxReq) ? maxReq : opts.MAX_REQ,
    FLOOD_REQ: Number.isFinite(floodReq) ? floodReq : opts.FLOOD_REQ
  };
}

module.exports = {
  async init(o) {
    largestKeep = 0;
    opts = {
      WINDOW_SEC: o?.WINDOW_SEC ?? 60,
      MAX_REQ: o?.MAX_REQ ?? 100,
      FLOOD_REQ: o?.FLOOD_REQ ?? 200,
      failureMode: o?.AIWAF_RATE_CACHE_FAILURE_MODE ?? 'closed',
      cache: o?.cache
    };
    const requiredOps = ['lPush', 'expire', 'lLen', 'lRange'];
    const externalCache = opts.cache;
    const hasRequiredOps = externalCache && requiredOps.every(op => typeof externalCache[op] === 'function');
    if (!['closed', 'open'].includes(opts.failureMode)) throw new Error('AIWAF_RATE_CACHE_FAILURE_MODE must be closed or open');
    cacheBackend = hasRequiredOps ? externalCache : fallbackCache;

    // Start cleanup interval for fallback cache
    if (cacheBackend === fallbackCache && !cleanupInterval) {
      cleanupInterval = setInterval(cleanupOldTimestamps, 60000); // Cleanup every minute
      if (typeof cleanupInterval.unref === 'function') {
        cleanupInterval.unref();
      }
      console.log('Rate limiter memory cleanup enabled');
    }
  },

  async record(ip, overrides = {}) {
    const nowMs = Date.now();
    const now = nowMs.toString();
    const effective = getEffectiveOpts(overrides);

    try {
      const key = rateKey(ip, effective);
      await cacheBackend.lPush(key, now);
      await cacheBackend.expire(key, Math.ceil(effective.WINDOW_SEC * 2)); // Extended TTL
      // A flood is FLOOD_REQ requests inside the window, as the rate limit counts them. The list
      // itself outlives the window (each request renews its expiry), so its length isn't that.
      const timestamps = (await cacheBackend.lRange(key, 0, -1)).map(Number);
      const count = timestamps.filter(t => nowMs - t < effective.WINDOW_SEC * 1000).length;
      // Newest first: no limit needs more than this many, so a client that keeps coming back
      // doesn't grow its list forever. Caches without lTrim keep relying on the key's expiry.
      // Every route counts the same list, and a route's RATE_LIMIT may have a longer window and
      // higher limits than this one, so the list keeps what the largest limit seen so far needs.
      largestKeep = Math.max(largestKeep, effective.MAX_REQ, effective.FLOOD_REQ, opts.MAX_REQ, opts.FLOOD_REQ);
      const keep = largestKeep + 1;
      if (timestamps.length > keep && typeof cacheBackend.lTrim === 'function') {
        await cacheBackend.lTrim(key, 0, keep - 1);
      }
      if (count > effective.FLOOD_REQ) {
        await blocklistManager.block(ip, 'flood');
        // Tells the caller this request added a block, so the blocklist must be read again.
        return true;
      }
    } catch (err) {
      console.warn('Rate cache unavailable in record().');
      if (opts.failureMode === 'closed') throw unavailable();
    }
    return undefined;
  },

  // checkBlocklist false: the caller has just found the address not blocklisted, and record()
  // reported no flood block since.
  async isBlocked(ip, overrides = {}, checkBlocklist = true) {
    const effective = getEffectiveOpts(overrides);
    try {
      if (checkBlocklist && await blocklistManager.isBlocked(ip)) return true;
    } catch (err) {
      console.warn('Blocklist unavailable during rate check.');
      if (opts.failureMode === 'closed') throw unavailable();
    }

    try {
      const key = rateKey(ip, effective);
      const now = Date.now();
      const timestamps = (await cacheBackend.lRange(key, 0, -1)).map(Number);
      const within = timestamps.filter(t => now - t < effective.WINDOW_SEC * 1000);
      return within.length > effective.MAX_REQ;
    } catch (err) {
      console.warn('Rate cache unavailable in isBlocked().');
      if (opts.failureMode === 'closed') throw unavailable();
      return false; // Fail open
    }
  },

  cleanupExpired: cleanupOldTimestamps,

  // Cleanup method for graceful shutdown
  cleanup() {
    if (cleanupInterval) {
      clearInterval(cleanupInterval);
      cleanupInterval = null;
    }
    if (defaultMemoryCache && typeof defaultMemoryCache.close === 'function') {
      defaultMemoryCache.close();
    }
  }
};
