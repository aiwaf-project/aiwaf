const crawlers = require('../lib/crawlerVerification');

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
    for (const ip of ['66.249.66.1', '8.8.8.8', '2001:4860:4860::8888', '::ffff:66.249.66.1']) {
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
      return ip === '66.249.66.1';
    });
    expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '66.249.66.1')).toBe(true);
    expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '203.0.113.7')).toBe(false);
    expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '66.249.66.1')).toBe(true);
    // Private addresses and User-Agents naming no crawler are never looked up.
    expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '10.0.0.8')).toBe(false);
    expect(await crawlers.isVerifiedCrawler('curl/8.4.0', '66.249.66.1')).toBe(false);
    expect(looked.map(([ip]) => ip)).toEqual(['66.249.66.1', '203.0.113.7']);
    expect(looked[0][1]).toContain('.googlebot.com');

    crawlers.clearCache();
    await crawlers.isVerifiedCrawler(GOOGLEBOT, '66.249.66.1');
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
      reverse.mockResolvedValue(['crawl-66-249-66-1.googlebot.com.']);
      lookup.mockResolvedValue([{ address: '66.249.66.1', family: 4 }]);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '66.249.66.1')).toBe(true);
      expect(reverse).toHaveBeenCalledWith('66.249.66.1');
      expect(lookup).toHaveBeenCalledWith('crawl-66-249-66-1.googlebot.com', { all: true, family: 4 });
    });

    test('checks an IPv4-mapped address as plain IPv4', async () => {
      reverse.mockResolvedValue(['crawl-66-249-66-1.googlebot.com']);
      lookup.mockResolvedValue([{ address: '66.249.66.1', family: 4 }]);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '::ffff:66.249.66.1')).toBe(true);
      expect(reverse).toHaveBeenCalledWith('66.249.66.1');
    });

    test('compares IPv6 addresses in their expanded form', async () => {
      reverse.mockResolvedValue(['crawl.googlebot.com']);
      lookup.mockResolvedValue([{ address: '2001:4860:0:0:0:0:0:1', family: 6 }]);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '2001:4860::1')).toBe(true);
      expect(lookup).toHaveBeenCalledWith('crawl.googlebot.com', { all: true, family: 6 });
    });

    test('refuses a name outside the crawler domains without looking it up', async () => {
      reverse.mockResolvedValue(['googlebot.com.attacker.example', 'host.example.net']);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '203.0.113.9')).toBe(false);
      expect(lookup).not.toHaveBeenCalled();
    });

    test('refuses a crawler name that resolves to another address', async () => {
      reverse.mockResolvedValue(['crawl.googlebot.com']);
      lookup.mockResolvedValue([{ address: '66.249.66.2', family: 4 }]);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '66.249.66.1')).toBe(false);
    });

    test('tries the next name when a forward lookup fails', async () => {
      reverse.mockResolvedValue(['a.googlebot.com', 'b.googlebot.com']);
      lookup.mockRejectedValueOnce(new Error('ENOTFOUND'))
        .mockResolvedValueOnce([{ address: '66.249.66.1', family: 4 }]);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '66.249.66.1')).toBe(true);
      expect(lookup).toHaveBeenCalledTimes(2);
    });

    test('a failing reverse lookup or no names counts as unconfirmed', async () => {
      reverse.mockRejectedValueOnce(new Error('ENOTFOUND')).mockResolvedValueOnce(null);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '66.249.66.1')).toBe(false);
      expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '66.249.66.3')).toBe(false);
      expect(lookup).not.toHaveBeenCalled();
    });
  });

  test('a failing lookup counts as unconfirmed', async () => {
    crawlers.setResolver(async () => { throw new Error('SERVFAIL'); });
    expect(await crawlers.isVerifiedCrawler(GOOGLEBOT, '66.249.66.1')).toBe(false);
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
