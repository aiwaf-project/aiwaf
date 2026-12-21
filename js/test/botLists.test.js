const fs = require('fs');
const os = require('os');
const path = require('path');
const { BotLists, download, newStore, parseList, refreshable } = require('../lib/botLists');
const registry = require('../lib/botRegistry.json');
const crawlers = require('../lib/crawlerVerification');

const DAY = 24 * 60 * 60 * 1000;
const SEARCHBOT = 'Mozilla/5.0 (compatible; OAI-SearchBot/1.0; +https://openai.com/searchbot)';
const SEARCH_BOTS = registry.bots.filter(bot => bot.category === 'ai_search');
const URLS = SEARCH_BOTS.flatMap(bot => bot.sources).sort();

describe('botLists', () => {
  let file;
  let now;
  let warnings;
  beforeEach(() => {
    file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-lists-')), 'data', 'bot_lists.json');
    // After the built-in lists' date, whatever day the tests run.
    now = Date.parse(registry.version) + 2 * DAY;
    jest.spyOn(Date, 'now').mockImplementation(() => now);
    warnings = [];
  });
  afterEach(() => {
    jest.restoreAllMocks();
    fs.rmSync(path.dirname(path.dirname(file)), { recursive: true, force: true });
  });
  const open = (fetchList, applied = {}) => {
    const lists = new BotLists(file, registry, (id, ranges) => { applied[id] = ranges; },
      { fetchList, logger: { warn: text => warnings.push(text) } });
    return { lists, applied };
  };

  test('takes the shared provider lists, or refuses them whole', () => {
    for (const { name, body, ranges } of require('../../tests/fixtures/bot_list_cases.json').cases) {
      let found = null;
      try { found = parseList(body); } catch { /* refused */ }
      expect([name, found]).toEqual([name, ranges]);
    }
  });

  test('only AI bots need refreshing', () => {
    expect(new Set(refreshable(registry.bots).map(bot => bot.category))).toEqual(new Set(['ai_search', 'ai_assistant', 'ai_training']));
  });

  test('downloads once a day, shares the file and keeps the lists for seven days', async () => {
    const asked = [];
    const { lists, applied } = open(async url => { asked.push(url); return ['8.8.8.0/24']; });
    await lists.check(SEARCH_BOTS);
    expect(asked).toEqual(URLS);
    expect(applied['oai-searchbot']).toEqual(['8.8.8.0/24']);
    expect(applied.gptbot).toBeNull();
    now += DAY - 1000;
    expect(lists.check(SEARCH_BOTS)).toBeNull();

    // Another process finds them on disk, and doesn't download while they are current.
    const other = open(async () => { throw new Error('asked again'); });
    expect(other.lists.check(SEARCH_BOTS)).toBeNull();
    expect(other.applied['oai-searchbot']).toEqual(['8.8.8.0/24']);

    // A day later they are due; the failed download keeps them, and is tried again after an hour.
    now += 2000;
    await other.lists.check(SEARCH_BOTS);
    expect(warnings).toHaveLength(URLS.length);
    expect(other.applied['oai-searchbot']).toEqual(['8.8.8.0/24']);
    now += 59 * 60 * 1000;
    expect(other.lists.check(SEARCH_BOTS)).toBeNull();
    now += 2 * 60 * 1000;
    expect(await other.lists.check(SEARCH_BOTS)).toBeUndefined();
    expect(warnings).toHaveLength(2 * URLS.length);
    now += 7 * DAY;
    await other.lists.check(SEARCH_BOTS);
    expect(other.applied['oai-searchbot']).toBeNull();
  });

  test('one failed list leaves the others updated', async () => {
    const { lists, applied } = open(async url => {
      if (url.includes('perplexity')) throw new Error('down');
      return ['8.8.8.0/24'];
    });
    await lists.check(SEARCH_BOTS);
    expect(applied.perplexitybot).toBeNull();
    expect(applied['claude-searchbot']).toEqual(['8.8.8.0/24']);
    expect(warnings).toHaveLength(1);
  });

  test('lists older than the built-in ones, or from the future, are not used', () => {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    for (const fetched of [Date.parse(registry.version) / 1000 - 1, now / 1000 + 3600]) {
      const saved = Object.fromEntries(URLS.map(url => [url, { fetched, ranges: ['8.8.8.0/24'] }]));
      fs.writeFileSync(file, JSON.stringify({ attempted: now / 1000, lists: saved }));
      const { lists, applied } = open(async () => ['1.1.1.0/24']);
      lists.check(SEARCH_BOTS);
      expect(applied['oai-searchbot']).toBeNull();
    }
  });

  test.each(['', '{}', '{"attempted":1,"lists":{"https://openai.com/searchbot.json":{"fetched":1,"ranges":["0.0.0.0/0"]}}}'])(
    'ignores a damaged file: %s', async contents => {
      fs.mkdirSync(path.dirname(file), { recursive: true });
      fs.writeFileSync(file, contents);
      const { lists, applied } = open(async () => ['8.8.8.0/24']);
      const running = lists.check(SEARCH_BOTS);
      expect(applied['oai-searchbot']).toBeNull();
      expect(warnings).toHaveLength(1);
      await running;
      expect(applied['oai-searchbot']).toEqual(['8.8.8.0/24']);
    });

  test('a folder that cannot be written keeps the lists in memory', async () => {
    fs.writeFileSync(path.dirname(file), 'a file, not a folder');
    const { lists, applied } = open(async () => ['8.8.8.0/24']);
    await lists.check(SEARCH_BOTS);
    expect(applied['oai-searchbot']).toEqual(['8.8.8.0/24']);
    expect(warnings.some(text => text.includes('could not save'))).toBe(true);
  });

  test('downloads over https only, without redirects, up to a size', async () => {
    await expect(download('http://openai.com/searchbot.json')).rejects.toThrow('https');
    const answer = jest.spyOn(global, 'fetch');
    answer.mockResolvedValueOnce(new Response('{"prefixes":[{"ipv4Prefix":"8.8.8.0/24"}]}'));
    expect(await download(URLS[0])).toEqual(['8.8.8.0/24']);
    expect(answer.mock.calls[0][1]).toMatchObject({ redirect: 'error', headers: { 'user-agent': 'aiwaf-bot-lists' } });
    answer.mockResolvedValueOnce(new Response('{}', { status: 503 }));
    await expect(download(URLS[0])).rejects.toThrow('503');
    answer.mockResolvedValueOnce(new Response(' '.repeat(1000001)));
    await expect(download(URLS[0])).rejects.toThrow('too large');
  });

  test('apps with different files keep each other\'s lists', async () => {
    const applied = {};
    const store = newStore();
    const app = name => new BotLists(path.join(path.dirname(file), name, 'bot_lists.json'), registry,
      (id, ranges) => { applied[id] = ranges; }, { fetchList: async () => ['8.8.8.0/24'], store });
    await app('a').check(registry.bots.filter(bot => bot.id === 'gptbot'));
    await app('b').check(SEARCH_BOTS);
    expect(applied.gptbot).toEqual(['8.8.8.0/24']);
    expect(applied['oai-searchbot']).toEqual(['8.8.8.0/24']);
  });

  test('a refreshed list decides the verdict, in aiwaf-wasm and in JavaScript', async () => {
    jest.spyOn(console, 'warn').mockImplementation(() => {});
    const fetched = jest.spyOn(global, 'fetch')
      .mockImplementation(async () => new Response('{"prefixes":[{"ipv4Prefix":"8.8.0.0/16"},{"ipv4Prefix":"8.8.4.0/24"}]}'));
    const old = SEARCH_BOTS[0].ranges[0].split('/')[0];
    expect(crawlers.checkLists(file, 'Googlebot/2.1', ['ai_search'])).toBeNull();
    expect(crawlers.checkLists(null, SEARCHBOT, ['ai_search'])).toBeNull();
    expect(await crawlers.botVerdict(SEARCHBOT, '8.8.8.8')).toBeNull();
    expect(fetched).not.toHaveBeenCalled();
    await crawlers.checkLists(file, SEARCHBOT, ['ai_search']);
    // In the wider of two nested ranges, past the end of the inner one.
    for (const ip of ['8.8.8.8', '8.8.4.4']) {
      expect(await crawlers.botVerdict(SEARCHBOT, ip, undefined, null, file)).toBe('verified');
      expect(crawlers.identifyBotInJs(SEARCHBOT, ip).status).toBe('verified');
    }
    expect(await crawlers.botVerdict(SEARCHBOT, old, undefined, null, file)).toBeNull();
    // Eight days on with no newer list, the built-in ones are back.
    fetched.mockRejectedValue(new Error('down'));
    now += 8 * DAY;
    await crawlers.checkLists(file, SEARCHBOT, ['ai_search']);
    expect(await crawlers.botVerdict(SEARCHBOT, old)).toBe('verified');
    expect(await crawlers.botVerdict(SEARCHBOT, '8.8.8.8')).toBeNull();
  });
});
