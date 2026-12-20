'use strict';

// Search engine crawlers confirmed by DNS.
//
// A User-Agent can claim anything, so a request naming Googlebot, Bingbot, Applebot, YandexBot or
// Baiduspider is trusted only when its address is confirmed as the search engine's: the address's
// reverse DNS name ends in one of the engine's domains, and that name resolves back to the
// address. Other listed bots (link previews, uptime monitors) publish no such check and are still
// trusted on their User-Agent.

const dns = require('dns').promises;
const net = require('net');

const VERIFIABLE_CRAWLERS = [
  [/googlebot|google-inspectiontool|googleother|storebot-google|adsbot-google|mediapartners-google|feedfetcher-google/i,
    ['.googlebot.com', '.google.com', '.googleusercontent.com']],
  [/bingbot|adidxbot|bingpreview|msnbot/i, ['.search.msn.com']],
  [/applebot/i, ['.applebot.apple.com']],
  [/yandex(bot|images|mobilebot)/i, ['.yandex.ru', '.yandex.net', '.yandex.com']],
  [/baiduspider/i, ['.crawl.baidu.com', '.crawl.baidu.jp']]
];

const UNVERIFIED_CRAWLER_REASON = 'unverified_crawler';
const CACHE_MS = 24 * 60 * 60 * 1000;
const CACHE_MAX = 10000;
const cache = new Map();
let resolver = null;

/** The DNS domains of the search crawler `userAgent` names, or null when it names none. */
function claimedCrawlerDomains(userAgent) {
  const ua = String(userAgent || '');
  if (!ua) return null;
  const found = VERIFIABLE_CRAWLERS.find(([pattern]) => pattern.test(ua));
  return found ? found[1] : null;
}

/** Only public addresses are looked up: private, loopback and reserved ones never are. */
function isPublicAddress(ip) {
  const address = String(ip || '').replace(/^::ffff:(?=\d+\.)/i, '');
  const family = net.isIP(address);
  if (family === 4) {
    const [a, b] = address.split('.').map(Number);
    return !(a === 0 || a === 10 || a === 127 || a >= 224 || (a === 100 && b >= 64 && b <= 127)
      || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168)
      || (a === 192 && b === 0) || (a === 198 && (b === 18 || b === 19)));
  }
  if (family === 6) {
    const lower = address.toLowerCase();
    return !(lower === '::' || lower === '::1' || /^f[cd]/.test(lower) || /^fe[89ab]/.test(lower)
      || lower.startsWith('ff') || lower.startsWith('2001:db8'));
  }
  return false;
}

function sameAddress(a, b) {
  const normal = value => {
    const text = String(value).split('%')[0].replace(/^::ffff:(?=\d+\.)/i, '');
    if (net.isIP(text) !== 6) return text;
    // Expanded form, so ::1 and 0:0:0:0:0:0:0:1 compare equal.
    const [head, tail = ''] = text.toLowerCase().split('::');
    const left = head ? head.split(':') : [];
    const right = tail ? tail.split(':') : [];
    const groups = text.includes('::') ? [...left, ...Array(8 - left.length - right.length).fill('0'), ...right] : left;
    return groups.map(group => group.padStart(4, '0')).join(':');
  };
  return normal(a) === normal(b);
}

async function confirmByDns(ip, domains) {
  const address = String(ip).replace(/^::ffff:(?=\d+\.)/i, '');
  let names;
  try { names = await dns.reverse(address); } catch { return false; }
  for (const raw of names || []) {
    const host = String(raw).toLowerCase().replace(/\.$/, '');
    if (!domains.some(domain => host.endsWith(domain))) continue;
    let addresses;
    try { addresses = await dns.lookup(host, { all: true, family: net.isIP(address) }); } catch { continue; }
    if (addresses.some(entry => sameAddress(entry.address, address))) return true;
  }
  return false;
}

/**
 * Whether `userAgent` names a search crawler and DNS confirms `ip` is one of its addresses.
 * Answers are cached per process for a day.
 */
async function isVerifiedCrawler(userAgent, ip) {
  const domains = claimedCrawlerDomains(userAgent);
  if (!domains || !isPublicAddress(ip)) return false;
  const key = `${ip}|${domains.join(',')}`;
  const cached = cache.get(key);
  if (cached && cached.expires > Date.now()) return cached.verified;
  let verified = false;
  try { verified = !!(await (resolver || confirmByDns)(String(ip), domains)); } catch { verified = false; }
  if (cache.size >= CACHE_MAX) cache.clear();
  cache.set(key, { verified, expires: Date.now() + CACHE_MS });
  return verified;
}

/**
 * A refusal made on the User-Agent alone, which is refused but not blocklisted: a User-Agent
 * is easy to get wrong (an unverified crawler, a script) and easy to change.
 */
function isUserAgentOnly(reason) {
  const text = String(reason || '');
  return text === 'suspicious_user_agent' || text === 'blocked_user_agent' || text === UNVERIFIED_CRAWLER_REASON
    || text.startsWith('wasm_header:Suspicious user agent');
}

module.exports = {
  UNVERIFIED_CRAWLER_REASON,
  claimedCrawlerDomains,
  isVerifiedCrawler,
  isUserAgentOnly,
  isPublicAddress,
  clearCache: () => cache.clear(),
  // For tests: replaces the DNS lookups with `fn(ip, domains)`; null restores them.
  setResolver: fn => { resolver = fn; cache.clear(); }
};
