'use strict';

// Known bots confirmed by their published IP ranges, or by DNS.
//
// A User-Agent can claim anything, so a request naming a bot in botRegistry.json (Googlebot,
// Bingbot, OAI-SearchBot...) is trusted only when its address is the bot's: it is in the ranges the
// provider publishes, or its reverse DNS name ends in one of the provider's domains and that name
// resolves back to the address. The ranges are checked first, so most requests need no DNS.
//
// Search engines are always checked. AI search bots and AI assistants (which open a page for someone who
// asked about it) are let in by default; AI training bots and SEO crawlers are only when
// AIWAF_ALLOWED_BOTS names them or their category. A bot that isn't let in goes through the ordinary
// header checks, which refuse a User-Agent with a word like "bot" (Claude-User's and
// Perplexity-User's have none). Other
// listed bots (link previews, uptime monitors) publish no such check and are still trusted on their
// User-Agent.
//
// With AIWAF_BOT_LIST_REFRESH on (the default outside monitor mode), the AI bots' lists are downloaded again every day (botLists.js).
//
// aiwaf-wasm matches the ranges when its registry is at least as new as this one.

const dns = require('dns').promises;
const net = require('net');
const registry = require('./botRegistry.json');
const { BotLists, addressNumber, isPublicAddress, newStore, refreshable } = require('./botLists');
const { loadWasm } = require('./wasmAdapter');

const SEARCH_ENGINES = 'search_engine';
// Bot categories let in by default, besides search engines.
const DEFAULT_ALLOWED_BOTS = ['ai_search', 'ai_assistant'];

const UNVERIFIED_CRAWLER_REASON = 'unverified_crawler';
const CACHE_MS = 24 * 60 * 60 * 1000;
// A lookup that got no answer proves nothing, so it is tried again soon.
const UNRESOLVED_MS = 5 * 60 * 1000;
const CACHE_MAX = 10000;
const cache = new Map();
let resolver = null;

/** The registry entry of the bot `userAgent` names, when it is always checked or in `allowed`. */
function claimedBot(userAgent, allowed = DEFAULT_ALLOWED_BOTS) {
  const agent = String(userAgent || '').toLowerCase();
  if (!agent) return null;
  const bot = registry.bots.find(entry => entry.user_agents.some(token => agent.includes(token)));
  if (!bot) return null;
  return bot.category === SEARCH_ENGINES || allowed.includes(bot.id) || allowed.includes(bot.category) ? bot : null;
}

/** The DNS domains of the search crawler `userAgent` names, or null when it names none. */
function claimedCrawlerDomains(userAgent) {
  const bot = claimedBot(userAgent, []);
  return bot ? bot.dns_suffixes : null;
}

const parsedRanges = new Map();
// Downloaded ranges used in place of the registry's, by bot id.
const refreshed = new Map();
/** The bot's ranges as sorted [first, last] numbers for IPv4 and for IPv6, without overlaps. */
function rangesOf(bot) {
  if (!parsedRanges.has(bot.id)) {
    const found = { 4: [], 6: [] };
    for (const range of refreshed.get(bot.id) || bot.ranges) {
      const [address, bits] = range.split('/');
      const [version, first] = addressNumber(address);
      found[version].push([first, first + (1n << BigInt((version === 4 ? 32 : 128) - Number(bits))) - 1n]);
    }
    for (const version of [4, 6]) {
      // Networks are either nested or apart, so dropping the nested ones leaves no overlap.
      found[version].sort((a, b) => (a[0] === b[0] ? (a[1] > b[1] ? -1 : 1) : a[0] < b[0] ? -1 : 1));
      let last = -1n;
      found[version] = found[version].filter(range => range[1] > last && ((last = range[1]), true));
    }
    parsedRanges.set(bot.id, found);
  }
  return parsedRanges.get(bot.id);
}

function setRanges(id, ranges) {
  if (ranges) refreshed.set(id, ranges); else refreshed.delete(id);
  parsedRanges.delete(id);
}

const openLists = new Map();
const listStore = newStore();
/**
 * Keeps the AI bots' lists current in `file` when `userAgent` names a bot only a list can confirm.
 * Requests don't wait for a download; its promise is returned for tests.
 */
function checkLists(file, userAgent, allowed) {
  const bot = claimedBot(userAgent, allowed);
  if (!file || !bot || !refreshable([bot]).length) return null;
  if (!openLists.has(file)) openLists.set(file, new BotLists(file, registry, setRanges, { store: listStore }));
  return openLists.get(file).check(registry.bots.filter(entry => allowed.includes(entry.id) || allowed.includes(entry.category)));
}

/** Gives aiwaf-wasm the ranges in use, which it matches faster. */
const inWasm = new Map();
function syncWasm(wasm, bot) {
  const ranges = refreshed.get(bot.id);
  if (inWasm.get(bot.id) !== ranges) {
    wasm.set_bot_ranges(bot.id, ranges);
    inWasm.set(bot.id, ranges);
  }
}

function inRanges(bot, ip) {
  const parsed = addressNumber(ip);
  if (!parsed) return false;
  const [version, value] = parsed;
  const ranges = rangesOf(bot)[version];
  let low = 0;
  let high = ranges.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (ranges[middle][0] <= value) low = middle + 1; else high = middle;
  }
  return low > 0 && value <= ranges[low - 1][1];
}

/** identifyBot in JavaScript, for an aiwaf-wasm that is missing or has older ranges. */
function identifyBotInJs(userAgent, ip, allowed = DEFAULT_ALLOWED_BOTS) {
  const bot = claimedBot(userAgent, allowed);
  if (!bot) return null;
  const status = inRanges(bot, ip) ? 'verified' : bot.dns_suffixes.length ? 'dns' : 'unknown';
  return { id: bot.id, category: bot.category, status, dns_suffixes: bot.dns_suffixes };
}

/**
 * The registry bot `userAgent` names, as { id, category, status, dns_suffixes }. `status` is
 * "verified" when `ip` is in the bot's published ranges, "dns" when only DNS can confirm it, and
 * "unknown" when it isn't in them and nothing else can be checked. Null when it names no bot, or
 * one that `allowed` (ids and categories) leaves out.
 */
async function identifyBot(userAgent, ip, allowed = DEFAULT_ALLOWED_BOTS) {
  const bot = claimedBot(userAgent, allowed);
  if (!bot) return null;
  const wasm = await loadWasm();
  if (typeof wasm?.set_bot_ranges !== 'function' || wasm.bot_registry_version() < registry.version) {
    return identifyBotInJs(userAgent, ip, allowed);
  }
  syncWasm(wasm, bot);
  const found = wasm.identify_bot(String(userAgent), String(ip || ''), allowed);
  return found ? JSON.parse(found) : null;
}

/** AIWAF_ALLOWED_BOTS cleaned up; names that match no bot or category are reported and ignored. */
function allowedBots(value) {
  if (value === undefined || value === null) return DEFAULT_ALLOWED_BOTS;
  const known = new Set(registry.bots.flatMap(bot => [bot.id, bot.category]));
  const names = [].concat(value).map(name => String(name).trim().toLowerCase()).filter(Boolean);
  const unknown = names.filter(name => !known.has(name));
  if (unknown.length) {
    console.warn(`AIWAF_ALLOWED_BOTS: ignored ${unknown.join(', ')}. Use a bot or category from botRegistry.json: `
      + [...known].sort().join(', '));
  }
  return names.filter(name => known.has(name));
}

/**
 * Tells whether the app's own User-Agent lists refuse a User-Agent. They win over the registry, so
 * a site already refusing an AI bot keeps refusing it.
 */
function ownUserAgentBlocks({ AIWAF_BLOCKED_USER_AGENTS: blocked, AIWAF_SUSPICIOUS_USER_AGENTS: suspicious } = {}) {
  const words = [].concat(blocked || []).map(word => String(word).toLowerCase());
  const patterns = (Array.isArray(suspicious) ? suspicious : [])
    .map(item => (item instanceof RegExp ? item : new RegExp(String(item), 'i')));
  return userAgent => {
    const agent = String(userAgent || '').toLowerCase();
    // search() ignores lastIndex, which a pattern with the g flag would carry between requests.
    return words.some(word => agent.includes(word)) || patterns.some(pattern => agent.search(pattern) >= 0);
  };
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

/** True or false when DNS answers; throws when a lookup fails and no other name confirms `ip`. */
async function confirmByDns(ip, domains) {
  const address = String(ip).replace(/^::ffff:(?=\d+\.)/i, '');
  const names = await dns.reverse(address);
  let failure = null;
  for (const raw of names || []) {
    const host = String(raw).toLowerCase().replace(/\.$/, '');
    if (!domains.some(domain => host.endsWith(domain))) continue;
    let addresses;
    try { addresses = await dns.lookup(host, { all: true, family: net.isIP(address) }); } catch (error) { failure = error; continue; }
    if (addresses.some(entry => sameAddress(entry.address, address))) return true;
  }
  if (failure) throw failure;
  return false;
}

/** Whether DNS confirms `ip`. Answers are cached per process for a day, a failed lookup for five minutes. */
async function dnsConfirms(ip, domains) {
  if (!isPublicAddress(ip)) return false;
  const key = `${ip}|${domains.join(',')}`;
  const cached = cache.get(key);
  if (cached && cached.expires > Date.now()) return cached.verified;
  let verified = false;
  let lifetime = CACHE_MS;
  try { verified = !!(await (resolver || confirmByDns)(String(ip), domains)); } catch { lifetime = UNRESOLVED_MS; }
  if (cache.size >= CACHE_MAX) cache.clear();
  cache.set(key, { verified, expires: Date.now() + lifetime });
  return verified;
}

/**
 * What to do with a request naming a known bot. "verified": the address is the bot's, so the header
 * checks are skipped. "unverified": DNS says it isn't, so the request is refused. Null: no such bot
 * is named, the app's own lists refuse it (`blocked`), or nothing can settle it (an address missing
 * from the ranges of a bot without DNS names isn't proof of a fake); the ordinary checks decide.
 *
 * `listFile` is where the AI bots' lists are kept current, or null to use the built-in ones.
 */
async function botVerdict(userAgent, ip, allowed = DEFAULT_ALLOWED_BOTS, blocked = null, listFile = null) {
  checkLists(listFile, userAgent, allowed);
  const bot = await identifyBot(userAgent, ip, allowed);
  if (!bot || bot.status === 'unknown') return null;
  if (bot.category !== SEARCH_ENGINES && blocked?.(userAgent)) return null;
  return bot.status === 'verified' || await dnsConfirms(ip, bot.dns_suffixes) ? 'verified' : 'unverified';
}

/** Whether `userAgent` names a search crawler and `ip` is confirmed as one of its addresses. */
async function isVerifiedCrawler(userAgent, ip) {
  return await botVerdict(userAgent, ip, []) === 'verified';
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
  DEFAULT_ALLOWED_BOTS,
  allowedBots,
  botVerdict,
  checkLists,
  claimedBot,
  claimedCrawlerDomains,
  identifyBot,
  identifyBotInJs,
  ownUserAgentBlocks,
  isVerifiedCrawler,
  isUserAgentOnly,
  isPublicAddress,
  clearCache: () => cache.clear(),
  // For tests: replaces the DNS lookups with `fn(ip, domains)`, which throws when a lookup
  // fails; null restores them.
  setResolver: fn => { resolver = fn; cache.clear(); }
};
