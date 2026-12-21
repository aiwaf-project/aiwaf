'use strict';

// Daily downloads of the IP lists AI providers publish, when AIWAF_BOT_LIST_REFRESH is on.
//
// An AI bot can be confirmed only by its provider's IP list (search engines have DNS as well), so a
// list older than the provider's newest address refuses a real bot. With the setting on, a request
// naming such a bot makes this module check, at most once a day, the lists of the AI bots the site
// allows. The download runs in the background: that request and every other one use the lists
// already here.
//
// A list is taken whole or not at all, and only over HTTPS from the address in botRegistry.json. The
// last good lists are kept in one file, which the site's processes share, for up to seven days; then
// the ones that came with AIWAF are used again.

const crypto = require('crypto');
const fs = require('fs');
const net = require('net');
const path = require('path');

const DEFAULT_FILE = path.join('aiwaf_data', 'bot_lists.json');
const REFRESH_MS = 24 * 60 * 60 * 1000;
// Between attempts, so a provider that is down isn't asked again on every request.
const RETRY_MS = 60 * 60 * 1000;
const STALE_MS = 7 * 24 * 60 * 60 * 1000;
// How often a process looks for lists another one downloaded.
const REREAD_MS = 60 * 1000;
const DOWNLOAD_TIMEOUT_MS = 5000;
const MAX_BYTES = 1000000;
const MAX_RANGES = 10000;
// A published range wider than this is taken for a mistake.
const WIDEST = { 4: 14, 6: 32 };

/** An address as [version, number], reading IPv4-mapped IPv6 as IPv4; null when it isn't one. */
function addressNumber(ip) {
  const text = String(ip || '');
  const family = text.includes('%') ? 0 : net.isIP(text);
  if (family === 4) return [4, text.split('.').reduce((value, part) => value * 256n + BigInt(part), 0n)];
  if (family !== 6) return null;
  // The URL parser writes every IPv6 address in one form, without dotted parts.
  const [head, tail] = new URL(`http://[${text}]`).hostname.slice(1, -1).split('::');
  const left = head ? head.split(':') : [];
  const right = tail ? tail.split(':') : [];
  const groups = tail === undefined ? left : [...left, ...Array(8 - left.length - right.length).fill('0'), ...right];
  const value = groups.reduce((sum, group) => sum * 65536n + BigInt(`0x${group}`), 0n);
  return value >> 32n === 0xffffn ? [4, value & 0xffffffffn] : [6, value];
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

// Addresses that aren't on the public internet. A range that only partly covers one is refused too.
const RESERVED = [
  '0.0.0.0/8', '10.0.0.0/8', '100.64.0.0/10', '127.0.0.0/8', '169.254.0.0/16', '172.16.0.0/12',
  '192.0.0.0/24', '192.0.2.0/24', '192.168.0.0/16', '198.18.0.0/15', '198.51.100.0/24', '203.0.113.0/24',
  '224.0.0.0/3', '::/3', '2001::/23', '2001:db8::/32', '2002::/16', '3fff::/20',
  '4000::/2', '8000::/1'
].map(range => {
  const [address, bits] = range.split('/');
  return [...addressNumber(address), Number(bits)];
});

/** Whether no address of the network is reserved. Networks overlap when the shorter prefix matches. */
function isPublicNetwork(version, value, bits) {
  return !RESERVED.some(([family, reserved, length]) => {
    const shift = BigInt((version === 4 ? 32 : 128) - Math.min(bits, length));
    return family === version && value >> shift === reserved >> shift;
  });
}

/** `ranges` when every one is a public network of a believable size; throws otherwise. */
function parseRanges(ranges) {
  if (!Array.isArray(ranges) || !ranges.length || ranges.length > MAX_RANGES) throw new Error('not a list of ranges');
  for (const range of ranges) {
    const parts = typeof range === 'string' ? /^([0-9A-Fa-f.:]+)\/(\d{1,3})$/.exec(range) : null;
    const parsed = parts && addressNumber(parts[1]);
    if (!parsed) throw new Error('not a range');
    const version = net.isIP(parts[1]);
    const bits = Number(parts[2]);
    const size = version === 4 ? 32 : 128;
    // The version differs for an IPv4-mapped IPv6 address, which no list should hold.
    if (parsed[0] !== version || bits < WIDEST[version] || bits > size || !isPublicNetwork(version, parsed[1], bits)
      || parsed[1] & ((1n << BigInt(size - bits)) - 1n)) throw new Error(`unexpected range ${range}`);
  }
  return ranges;
}

/** The ranges in a provider's published list; throws when it isn't one. */
function parseList(body) {
  const prefixes = JSON.parse(body)?.prefixes;
  if (!Array.isArray(prefixes)) throw new Error('not a list of prefixes');
  return parseRanges(prefixes.map(entry => entry?.ipv4Prefix ?? entry?.ipv6Prefix));
}

async function download(url) {
  if (!url.startsWith('https://')) throw new Error('not an https address');
  const response = await fetch(url, {
    redirect: 'error',
    signal: AbortSignal.timeout(DOWNLOAD_TIMEOUT_MS),
    headers: { 'user-agent': 'aiwaf-bot-lists', accept: 'application/json' }
  });
  if (!response.ok) {
    await response.body?.cancel();
    throw new Error(`HTTP ${response.status}`);
  }
  const chunks = [];
  let size = 0;
  for await (const chunk of response.body) {
    size += chunk.length;
    if (size > MAX_BYTES) throw new Error('the list is too large');
    chunks.push(chunk);
  }
  return parseList(Buffer.concat(chunks).toString('utf8'));
}

/** The bots only a list can confirm. */
function refreshable(bots) {
  return bots.filter(bot => bot.sources.length && !bot.dns_suffixes.length);
}

const newStore = () => ({ lists: new Map(), applied: new Map() });

/**
 * The downloaded lists in one file. `apply(botId, ranges)` is told which ranges to use for a bot, or
 * null for the built-in ones. `store` holds this process's lists; files with the same `apply` share it.
 */
class BotLists {
  constructor(file, registry, apply, { logger = console, fetchList = download, store = newStore() } = {}) {
    this.file = path.resolve(file);
    this.bots = refreshable(registry.bots);
    // Lists that came with AIWAF replace older downloads.
    this.builtIn = Date.parse(registry.version);
    this.apply = apply;
    this.logger = logger;
    this.fetchList = fetchList;
    this.attempted = 0;
    this.lists = store.lists;
    this.applied = store.applied;
    this.readAt = null;
    this.running = null;
  }

  /**
   * Uses the newest lists on disk and starts a download when one of `bots`' lists is due. Returns
   * the download's promise, which never rejects, or null; requests don't wait for it.
   */
  check(bots) {
    const now = Date.now();
    if (this.readAt === null || now < this.readAt || now - this.readAt >= REREAD_MS) this.read(now);
    const urls = new Set(refreshable(bots).flatMap(bot => bot.sources));
    const due = [...urls].filter(url => this.age(url, now) >= REFRESH_MS).sort();
    if (!due.length || this.running || (now >= this.attempted && now - this.attempted < RETRY_MS)) return null;
    this.running = this.refresh(due)
      .catch(error => this.logger.warn(`AIWAF could not refresh its bot IP lists: ${error.message}`))
      .finally(() => { this.running = null; });
    return this.running;
  }

  age(url, now) {
    const entry = this.lists.get(url);
    // A time in the future (a clock set back) counts as too old.
    return entry && entry.fetched <= now ? now - entry.fetched : Infinity;
  }

  async refresh(urls) {
    // Saved first, so the site's other processes don't download the same lists.
    this.attempted = Date.now();
    this.write();
    for (const url of urls) {
      try {
        this.lists.set(url, { ranges: await this.fetchList(url), fetched: Date.now() });
      } catch (error) {
        this.logger.warn(`AIWAF kept its IP list for ${url}: the download failed (${error.message})`);
      }
    }
    this.write();
    this.use(Date.now());
  }

  read(now) {
    this.readAt = now;
    try {
      const data = JSON.parse(fs.readFileSync(this.file, 'utf8'));
      if (!Number.isFinite(data.attempted)) throw new Error('no attempt time');
      this.attempted = Math.max(this.attempted, Math.min(data.attempted * 1000, now));
      for (const [url, entry] of Object.entries(data.lists)) {
        const fetched = entry.fetched * 1000;
        if (!Number.isFinite(fetched)) throw new Error('no download time');
        if (!(this.lists.get(url)?.fetched >= fetched)) this.lists.set(url, { ranges: parseRanges(entry.ranges), fetched });
      }
    } catch (error) {
      if (error.code !== 'ENOENT') this.logger.warn(`AIWAF ignored ${this.file}: it isn't a list file AIWAF wrote`);
    }
    this.use(now);
  }

  use(now) {
    for (const bot of this.bots) {
      const fresh = bot.sources.every(url => this.age(url, now) <= STALE_MS && this.lists.get(url).fetched >= this.builtIn);
      const ranges = fresh ? bot.sources.flatMap(url => this.lists.get(url).ranges) : null;
      const key = JSON.stringify(ranges);
      if (this.applied.get(bot.id) !== key) {
        this.apply(bot.id, ranges);
        this.applied.set(bot.id, key);
      }
    }
  }

  write() {
    const temporary = `${this.file}.${crypto.randomBytes(6).toString('hex')}`;
    const lists = Object.fromEntries([...this.lists].map(([url, entry]) => [url, { fetched: Math.floor(entry.fetched / 1000), ranges: entry.ranges }]));
    try {
      fs.mkdirSync(path.dirname(this.file), { recursive: true });
      fs.writeFileSync(temporary, JSON.stringify({ attempted: Math.floor(this.attempted / 1000), lists }), { mode: 0o600 });
      fs.renameSync(temporary, this.file);
    } catch (error) {
      try { fs.unlinkSync(temporary); } catch { /* it was never created */ }
      // The lists still work in this process.
      this.logger.warn(`AIWAF could not save its bot IP lists in ${this.file}: ${error.message}`);
    }
  }
}

module.exports = { BotLists, DEFAULT_FILE, addressNumber, download, isPublicAddress, parseList, newStore, parseRanges, refreshable };
