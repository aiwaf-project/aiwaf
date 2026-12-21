const crawlers = require('../lib/crawlerVerification');

// The DNS tests use 8.8.4.4: it isn't in any crawler's published ranges, so DNS is asked.
const GOOGLEBOT = 'Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)';

afterEach(() => crawlers.setResolver(null));

describe('crawlerVerification', () => {
  test('names the DNS domains of the search crawler a User-Agent claims', () => {
    expect(crawlers.claimedCrawlerDomains(GOOGLEBOT)).toContain('.googlebot.com');
    expect(crawlers.claimedCrawlerDomains('Mozilla/5.0 (compatible; bingbot/2.0)')).toEqual(['.search.msn.com']);
    expect(crawlers.claimedCrawlerDomains('Mozilla/5.0 (compatible; YandexBot/3.0)')).toContain('.yandex.ru');
    // Link previews and monitors publish no DNS check.
    expect(crawlers.claimedCrawlerDomains('facebookexternalhit/1.1')).toBeNull();
    expect(crawlers.claimedCrawlerDomains('Mozilla/5.0 (compatible; UptimeRobot/2.0)')).toBeNull();
    expect(crawlers.claimedCrawlerDomains('')).toBeNull();
    expect(crawlers.claimedCrawlerDomains(undefined)).toBeNull();
  });

  test('looks up only public addresses', () => {
    for (const ip of ['66.249.66.1', '8.8.8.8', '2001:4860:4860::8888', '::ffff:8.8.4.4']) {
      expect(crawlers.isPublicAddress(ip)).toBe(true);
    }
    for (const ip of ['10.0.0.1', '127.0.0.1', '172.16.5.4', '192.168.1.1', '169.254.1.1', '100.64.0.1',
      '198.18.0.1', '0.0.0.0', '224.0.0.1', '::1', 'fd00::1', 'fe80::1', '2001:db8::1', 'not-an-ip', '']) {
      expect(crawlers.isPublicAddress(ip)).toBe(false);
    }
  });

  test('trusts a claimed crawler only when DNS confirms it, and caches the answer', async () => {
    const looked = [];
    crawlers.setResolver(async (ip, domains) => {
      looked.push([ip, domains]);
      return ip === '8.8.4.4';
    });
    expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '8.8.4.4')).toBe(true);
    expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '203.0.113.7')).toBe(false);
    expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '8.8.4.4')).toBe(true);
    // Private addresses and User-Agents naming no crawler are never looked up.
    expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '10.0.0.8')).toBe(false);
    expect(await crawlers.isVerifiedCrawler('curl/8.4.0', '8.8.4.4')).toBe(false);
    expect(looked.map(([ip]) => ip)).toEqual(['8.8.4.4', '203.0.113.7']);
    expect(looked[0][1]).toContain('.googlebot.com');

    crawlers.clearCache();
    await crawlers.isVerifiedCrawler(GOOGLEBOT, '8.8.4.4');
    expect(looked).toHaveLength(3);
  });

  describe('the DNS check itself', () => {
    const dns = require('dns').promises;
    let reverse;
    let lookup;
    beforeEach(() => {
      crawlers.clearCache();
      reverse = jest.spyOn(dns, 'reverse');
      lookup = jest.spyOn(dns, 'lookup');
    });
    afterEach(() => {
      jest.restoreAllMocks();
      crawlers.clearCache();
    });

    test('confirms an address whose crawler name resolves back to it', async () => {
      reverse.mockResolvedValue(['crawl-8-8-4-4.googlebot.com.']);
      lookup.mockResolvedValue([{ address: '8.8.4.4', family: 4 }]);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '8.8.4.4')).toBe(true);
      expect(reverse).toHaveBeenCalledWith('8.8.4.4');
      expect(lookup).toHaveBeenCalledWith('crawl-8-8-4-4.googlebot.com', { all: true, family: 4 });
    });

    test('checks an IPv4-mapped address as plain IPv4', async () => {
      reverse.mockResolvedValue(['crawl-8-8-4-4.googlebot.com']);
      lookup.mockResolvedValue([{ address: '8.8.4.4', family: 4 }]);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '::ffff:8.8.4.4')).toBe(true);
      expect(reverse).toHaveBeenCalledWith('8.8.4.4');
    });

    test('compares IPv6 addresses in their expanded form', async () => {
      reverse.mockResolvedValue(['crawl.googlebot.com']);
      lookup.mockResolvedValue([{ address: '2001:4860:9:0:0:0:0:1', family: 6 }]);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '2001:4860:9::1')).toBe(true);
      expect(lookup).toHaveBeenCalledWith('crawl.googlebot.com', { all: true, family: 6 });
    });

    test('refuses a name outside the crawler domains without looking it up', async () => {
      reverse.mockResolvedValue(['googlebot.com.attacker.example', 'host.example.net']);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '203.0.113.9')).toBe(false);
      expect(lookup).not.toHaveBeenCalled();
    });

    test('refuses a crawler name that resolves to another address', async () => {
      reverse.mockResolvedValue(['crawl.googlebot.com']);
      lookup.mockResolvedValue([{ address: '8.8.4.5', family: 4 }]);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '8.8.4.4')).toBe(false);
    });

    test('tries the next name when a forward lookup fails', async () => {
      reverse.mockResolvedValue(['a.googlebot.com', 'b.googlebot.com']);
      lookup.mockRejectedValueOnce(new Error('ENOTFOUND'))
        .mockResolvedValueOnce([{ address: '8.8.4.4', family: 4 }]);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '8.8.4.4')).toBe(true);
      expect(lookup).toHaveBeenCalledTimes(2);
    });

    test('refuses a Google Cloud server claiming to be Googlebot', async () => {
      // Google Cloud names every customer's server like this, and the name resolves back to it.
      reverse.mockResolvedValue(['20.10.68.34.bc.googleusercontent.com']);
      lookup.mockResolvedValue([{ address: '34.68.10.20', family: 4 }]);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '34.68.10.20')).toBe(false);
    });

    test.each(['reverse', 'forward'])('tries a failed %s lookup again after five minutes', async failing => {
      const start = Date.now();
      const now = jest.spyOn(Date, 'now').mockReturnValue(start);
      reverse.mockResolvedValue(['crawl-8-8-4-4.googlebot.com']);
      lookup.mockResolvedValue([{ address: '8.8.4.4', family: 4 }]);
      (failing === 'reverse' ? reverse : lookup).mockRejectedValueOnce(new Error('ESERVFAIL'));
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '8.8.4.4')).toBe(false);
      now.mockReturnValue(start + 299 * 1000);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '8.8.4.4')).toBe(false);
      expect(reverse).toHaveBeenCalledTimes(1);
      now.mockReturnValue(start + 301 * 1000);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '8.8.4.4')).toBe(true);
    });

    test('keeps a refused claim cached for a day', async () => {
      const start = Date.now();
      const now = jest.spyOn(Date, 'now').mockReturnValue(start);
      reverse.mockResolvedValue(['host.example.net']);
      for (const seconds of [0, 3600, 86401]) {
        now.mockReturnValue(start + seconds * 1000);
        expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '203.0.113.9')).toBe(false);
      }
      expect(reverse).toHaveBeenCalledTimes(2);
    });

    test('a failing reverse lookup or no names counts as unconfirmed', async () => {
      reverse.mockRejectedValueOnce(new Error('ENOTFOUND')).mockResolvedValueOnce(null);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '8.8.4.4')).toBe(false);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '8.8.4.6')).toBe(false);
      expect(lookup).not.toHaveBeenCalled();
    });
  });

  test('a failing lookup counts as unconfirmed', async () => {
    crawlers.setResolver(async () => { throw new Error('SERVFAIL'); });
    expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '8.8.4.4')).toBe(false);
  });

  describe('the bot registry', () => {
    const shared = require('../../tests/fixtures/bot_registry_cases.json').cases;
    const listed = id => shared.find(entry => entry.bot === id && entry.status === 'verified').ip;
    const SEARCHBOT = 'Mozilla/5.0 (compatible; OAI-SearchBot/1.0; +https://openai.com/searchbot)';
    const GPTBOT = 'Mozilla/5.0 (compatible; GPTBot/1.2; +https://openai.com/gptbot)';
    beforeEach(() => crawlers.setResolver(async () => { throw new Error('looked up'); }));

    test.each(['identifyBot', 'identifyBotInJs'])('%s gives the shared answers', async name => {
      for (const entry of shared) {
        const found = await crawlers[name](entry.user_agent, entry.ip, entry.allowed);
        expect([entry, found && [found.id, found.category, found.status]])
          .toEqual([entry, entry.bot && [entry.bot, entry.category, entry.status]]);
      }
    });

    test('uses aiwaf-wasm only when its ranges are as new as these', async () => {
      const wasm = require('../lib/wasmAdapter');
      const { version } = require('../lib/botRegistry.json');
      const load = jest.spyOn(wasm, 'loadWasm');
      try {
        jest.isolateModules(() => {
          jest.doMock('../lib/wasmAdapter', () => ({ loadWasm: load }));
          const isolated = require('../lib/crawlerVerification');
          load.isolated = isolated;
        });
        const identify = () => load.isolated.identifyBot(GOOGLEBOT, '8.8.4.4');
        const answer = '{"id":"googlebot","category":"search_engine","status":"verified","dns_suffixes":[]}';
        load.mockResolvedValue({ identify_bot: () => answer, set_bot_ranges: () => {}, bot_registry_version: () => version });
        expect((await identify()).status).toBe('verified');
        load.mockResolvedValue({ identify_bot: () => answer, set_bot_ranges: () => {}, bot_registry_version: () => '2000-01-01' });
        expect((await identify()).status).toBe('dns');
        load.mockResolvedValue(null);
        expect((await identify()).status).toBe('dns');
      } finally {
        jest.dontMock('../lib/wasmAdapter');
        load.mockRestore();
      }
    });

    test('a listed address needs no DNS, and an unlisted one of a bot without DNS proves nothing', async () => {
      expect(await crawlers.botVerdict(GOOGLEBOT, listed('googlebot'))).toBe('verified');
      expect(await crawlers.botVerdict(SEARCHBOT, listed('oai-searchbot'))).toBe('verified');
      expect(await crawlers.botVerdict(SEARCHBOT, '8.8.4.4')).toBeNull();
    });

    test('training bots are let in only when allowed', async () => {
      const ip = listed('gptbot');
      expect(await crawlers.botVerdict(GPTBOT, ip)).toBeNull();
      for (const names of [['gptbot'], ['AI_Training'], 'gptbot']) {
        expect(await crawlers.botVerdict(GPTBOT, ip, crawlers.allowedBots(names))).toBe('verified');
      }
      expect(await crawlers.botVerdict(SEARCHBOT, listed('oai-searchbot'), [])).toBeNull();
    });

    test('the app\'s own lists win, except over search engines', async () => {
      const verdict = (agent, ip, own) => crawlers.botVerdict(agent, ip, undefined, crawlers.ownUserAgentBlocks(own));
      const ip = listed('oai-searchbot');
      expect(await verdict(SEARCHBOT, ip, { AIWAF_BLOCKED_USER_AGENTS: ['OAI-Search'] })).toBeNull();
      const own = { AIWAF_SUSPICIOUS_USER_AGENTS: [/oai-/g, 'x'] };
      const blocks = crawlers.ownUserAgentBlocks(own);
      expect([blocks(SEARCHBOT), blocks(SEARCHBOT), blocks('Mozilla')]).toEqual([true, true, false]);
      expect(await verdict(SEARCHBOT, ip, {})).toBe('verified');
      expect(await verdict(GOOGLEBOT, listed('googlebot'), { AIWAF_BLOCKED_USER_AGENTS: ['bot'] })).toBe('verified');
    });

    test('reports names that match no bot', () => {
      const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
      try {
        expect(crawlers.allowedBots(['gptbot', 'gptbto'])).toEqual(['gptbot']);
        expect(warn.mock.calls[0][0]).toContain('ignored gptbto.');
        expect(crawlers.allowedBots()).toEqual(['ai_search', 'ai_assistant']);
      } finally { warn.mockRestore(); }
    });
  });

  test('tells refusals for the User-Agent alone from the rest', () => {
    for (const reason of ['suspicious_user_agent', 'blocked_user_agent', crawlers.UNVERIFIED_CRAWLER_REASON,
      'wasm_header:Suspicious user agent: Pattern: curl']) {
      expect(crawlers.isUserAgentOnly(reason)).toBe(true);
    }
    for (const reason of ['missing_header:accept', 'header_quality_low', 'suspicious_headers:generic_accept_no_locale',
      'wasm_header:Missing required headers: accept', '', undefined]) {
      expect(crawlers.isUserAgentOnly(reason)).toBe(false);
    }
  });
});
