// Requests that arrive together before the tables exist, and lookups in the CSV blocklist.
const fs = require('fs');
const os = require('os');
const path = require('path');

let dir;
beforeEach(() => {
  jest.resetModules();
  jest.dontMock('../utils/db');
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-startup-'));
  process.env.AIWAF_BLOCKED_IPS_CSV_PATH = path.join(dir, 'blocked.csv');
});
afterEach(() => {
  delete process.env.AIWAF_BLOCKED_IPS_CSV_PATH;
  jest.restoreAllMocks();
  fs.rmSync(dir, { recursive: true, force: true });
});

test('simultaneous first requests all use the database', async () => {
  const db = require('../utils/db');
  const manager = require('../lib/blocklistManager');
  await Promise.all(Array.from({ length: 10 }, (_, i) => manager.isBlocked(`203.0.113.${i}`)));
  await manager.block('203.0.113.200', 'test', { checkExemptions: false });
  expect(await db('blocked_ips').where('ip_address', '203.0.113.200')).toHaveLength(1);
  expect(fs.existsSync(process.env.AIWAF_BLOCKED_IPS_CSV_PATH)).toBe(false);
  await db.destroy();
});

test('a table another process creates first is used, and a real failure is reported', async () => {
  const { ensureTable } = require('../lib/dbTables');
  const schema = (...exists) => ({ schema: { hasTable: async () => exists.shift(), createTable: async () => { throw new Error('create failed'); } } });
  await expect(ensureTable(schema(false, true), 't', () => {})).resolves.toBe(true);
  await expect(ensureTable(schema(false, false), 't', () => {})).rejects.toThrow('create failed');
  await expect(ensureTable(schema(true), 't', () => {})).resolves.toBe(false);
});

test('the CSV blocklist is read again only when it changes', async () => {
  jest.doMock('../utils/db', () => ({ schema: { hasTable: async () => { throw new Error('Force CSV'); } } }));
  const manager = require('../lib/blocklistManager');
  const csv = require('../lib/csvStore');
  const file = process.env.AIWAF_BLOCKED_IPS_CSV_PATH;
  expect(await manager.isBlocked('203.0.113.1')).toBe(false);
  await manager.block('203.0.113.1', 'one', { checkExemptions: false });
  expect(await manager.isBlocked('203.0.113.1')).toBe(true);
  const read = jest.spyOn(csv, 'readRows');
  for (let i = 0; i < 5; i += 1) expect(await manager.isBlocked('203.0.113.1')).toBe(true);
  expect(read).not.toHaveBeenCalled();
  // What a caller does to its copy changes nothing.
  (await manager.getBlockInfo('203.0.113.1')).permanent = false;
  // Another process adds and removes addresses.
  fs.writeFileSync(file, fs.readFileSync(file, 'utf8').replace('203.0.113.1', '203.0.113.2'));
  expect([await manager.isBlocked('203.0.113.1'), await manager.isBlocked('203.0.113.2')]).toEqual([false, true]);
  fs.unlinkSync(file);
  expect(await manager.isBlocked('203.0.113.2')).toBe(false);
});

describe('a database that fails for a while', () => {
  // The in-memory database, with a switch that makes every use of it fail as a locked file does.
  const load = (locked = false, real = jest.requireActual('../utils/db')) => {
    const state = { locked, code: 'SQLITE_BUSY' };
    const check = () => { if (state.locked) throw Object.assign(new Error(`${state.code}: failed`), { code: state.code }); };
    const fake = (...args) => { check(); return real(...args); };
    Object.defineProperties(fake, { schema: { get() { check(); return real.schema; } }, fn: { get: () => real.fn },
      raw: { value: (...args) => real.raw(...args) } });
    jest.doMock('../utils/db', () => fake);
    for (const name of ['IP_EXEMPTIONS', 'PATH_EXEMPTIONS', 'GEO_BLOCKED_COUNTRIES', 'DYNAMIC_KEYWORDS', 'REQUEST_LOGS']) {
      process.env[`AIWAF_${name}_CSV_PATH`] = path.join(dir, `${name}.csv`);
    }
    return { state, real };
  };
  let clock;
  beforeEach(() => { clock = 1_800_000_000_000; jest.spyOn(Date, 'now').mockImplementation(() => clock); });
  afterEach(() => { for (const key of Object.keys(process.env)) if (/^AIWAF_.*_CSV_PATH$/.test(key)) delete process.env[key]; });
  // Past the wait, one use starts the retry, which runs alongside it.
  const recover = async use => { clock += 6000; await use(); await new Promise(resolve => setTimeout(resolve, 300)); };

  test('blocks hold through it, and changes made meanwhile reach the database', async () => {
    const { state, real } = load();
    const manager = require('../lib/blocklistManager');
    const quick = { checkExemptions: false };
    await manager.block('203.0.113.1', 'before', quick);
    await manager.block('203.0.113.2', 'before', quick);
    state.locked = true;
    expect(await manager.isBlocked('203.0.113.1')).toBe(true);
    await manager.block('203.0.113.3', 'during', quick);
    expect(await manager.unblock('203.0.113.2')).toBe(true);
    expect((await manager.getBlockedIPs()).map(row => row.ip_address).sort()).toEqual(['203.0.113.1', '203.0.113.3']);
    // Still locked at the next try, then free.
    await recover(() => manager.isBlocked('203.0.113.1'));
    state.locked = false;
    expect(await real('blocked_ips').where('ip_address', '203.0.113.3')).toHaveLength(0);
    await recover(() => manager.isBlocked('203.0.113.1'));
    expect((await real('blocked_ips').pluck('ip_address')).sort()).toEqual(['203.0.113.1', '203.0.113.3']);
    expect(fs.readFileSync(process.env.AIWAF_BLOCKED_IPS_CSV_PATH, 'utf8')).not.toContain('203.0.113.3');
    // Cleared while locked: the database is cleared too.
    state.locked = true;
    await manager.clear();
    expect(await manager.isBlocked('203.0.113.1')).toBe(false);
    state.locked = false;
    await recover(() => manager.isBlocked('203.0.113.1'));
    expect(await real('blocked_ips')).toHaveLength(0);
    await real.destroy();
  });

  test('one at startup ends too, and a later block by another process is kept', async () => {
    const { state, real } = load(true);
    const manager = require('../lib/blocklistManager');
    await manager.block('203.0.113.4', 'during', { checkExemptions: false });
    expect(await manager.isBlocked('203.0.113.4')).toBe(true);
    state.locked = false;
    await recover(() => manager.isBlocked('203.0.113.4'));
    expect(await real('blocked_ips').pluck('ip_address')).toEqual(['203.0.113.4']);
    state.locked = true;
    await manager.block('203.0.113.4', 'again', { checkExemptions: false });
    await real('blocked_ips').update({ reason: 'theirs', permanent: true });
    state.locked = false;
    await recover(() => manager.isBlocked('203.0.113.4'));
    expect(await manager.getBlockInfo('203.0.113.4')).toMatchObject({ reason: 'theirs', permanent: true });
    await real.destroy();
  });

  test('exemptions, countries and keywords hold through it', async () => {
    const { state, real } = load();
    const exemptions = require('../lib/exemptionStore');
    const geo = require('../lib/geoStore');
    const keywords = require('../lib/dynamicKeywordStore');
    await exemptions.addIp('203.0.113.1'); await exemptions.addIp('203.0.113.2'); await exemptions.addPath('/open');
    await geo.addBlockedCountry('AA'); await geo.addBlockedCountry('BB');
    await keywords.add('wordone'); await keywords.list();
    state.locked = true;
    expect([await exemptions.isIpExempt('203.0.113.1'), await exemptions.isPathExempt('/open/x'), await geo.isBlockedCountry('AA')])
      .toEqual([true, true, true]);
    expect((await keywords.list()).map(row => row.keyword)).toEqual(['wordone']);
    await exemptions.addIp('203.0.113.3'); await exemptions.removePath('/open');
    expect(await exemptions.removeIp('203.0.113.2')).toBe(1);
    await geo.addBlockedCountry('CC');
    expect(await geo.removeBlockedCountry('BB')).toBe(1);
    expect((await geo.listBlockedCountries()).map(row => row.country_code)).toEqual(['AA', 'CC']);
    state.locked = false;
    await recover(() => Promise.all([exemptions.isIpExempt('x'), geo.isBlockedCountry('x'), keywords.list()]));
    expect((await real('ip_exemptions').pluck('ip_address')).sort()).toEqual(['203.0.113.1', '203.0.113.3']);
    expect(await real('path_exemptions')).toHaveLength(0);
    expect((await real('geo_blocked_countries').pluck('country_code')).sort()).toEqual(['AA', 'CC']);
    state.locked = true;
    await exemptions.clear();
    state.locked = false;
    await recover(() => exemptions.isIpExempt('x'));
    expect(await real('ip_exemptions')).toHaveLength(0);
    await real.destroy();
  });

  test('an unblocked address stays unblocked when its row was left in the CSV file', async () => {
    const { state, real } = load();
    const manager = require('../lib/blocklistManager');
    const csv = require('../lib/csvStore');
    const file = process.env.AIWAF_BLOCKED_IPS_CSV_PATH;
    const quick = { checkExemptions: false };
    await manager.block('203.0.113.1', 'x', quick);
    state.locked = true;
    await manager.isBlocked('x');
    await manager.block('203.0.113.2', 'during', quick); await manager.block('203.0.113.3', 'during', quick);
    state.locked = false;
    // Stored after the outage, but the rows can't be dropped from the file then.
    const update = jest.spyOn(csv, 'updateRows').mockRejectedValue(new Error('lock timeout'));
    await recover(() => manager.isBlocked('x'));
    update.mockRestore();
    expect(csv.readRows(file, ['ip_address'])).toHaveLength(2);
    expect([await manager.unblock('203.0.113.2'), await manager.unblock('203.0.113.2')]).toEqual([true, false]);
    state.locked = true;
    expect([await manager.isBlocked('203.0.113.2'), await manager.isBlocked('203.0.113.3')]).toEqual([false, true]);
    state.locked = false;
    await recover(() => manager.isBlocked('x'));
    expect(await manager.clear()).toBe(2);
    state.locked = true;
    expect(await manager.isBlocked('203.0.113.3')).toBe(false);
    await real.destroy();
  });

  test('changes left by another user are stored, and a file that can\'t be read is reported once', async () => {
    const { pendingChanges } = require('../lib/pendingChanges');
    const prefix = path.join(dir, 'z.csv.pending.');
    const name = n => `${prefix}999999999-00000000-0000-4000-8000-00000000000${n}.jsonl`;
    fs.writeFileSync(name(1), JSON.stringify({ key: 'theirs', at: 1 }));
    fs.writeFileSync(name(2), JSON.stringify({ key: 'secret', at: 2 }));
    const denied = code => Object.assign(new Error(code), { code });
    // As for a file root made: only its owner may set its times.
    jest.spyOn(fs, 'utimesSync').mockImplementation(() => { throw denied('EPERM'); });
    jest.spyOn(fs, 'accessSync').mockImplementation(file => { if (file === name(2)) throw denied('EACCES'); });
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    const queue = pendingChanges(prefix);
    queue.adopt(); queue.adopt();
    let stored;
    await queue.drain(async changes => { stored = changes.map(change => change.key); });
    expect([stored, queue.waiting(), pendingFiles()]).toEqual([['theirs'], false, [path.basename(name(2))]]);
    expect(warn.mock.calls).toEqual([[expect.stringContaining(`${name(2)} can't be stored (EACCES)`)]]);
  });

  test('a removed exemption or country stays removed when its row was left in the CSV file', async () => {
    const { state, real } = load();
    const exemptions = require('../lib/exemptionStore');
    const geo = require('../lib/geoStore');
    const csv = require('../lib/csvStore');
    const seen = async () => [await exemptions.isIpExempt('203.0.113.1'), await exemptions.isPathExempt('/open'), await geo.isBlockedCountry('AA')];
    const outage = async change => {
      state.locked = true;
      await seen();
      await change();
      state.locked = false;
    };
    // Stored after the outage, but the rows can't be dropped from the files then.
    await seen();
    await outage(async () => { await exemptions.addIp('203.0.113.1'); await exemptions.addPath('/open'); await geo.addBlockedCountry('AA'); });
    const update = jest.spyOn(csv, 'updateRows').mockRejectedValue(new Error('lock timeout'));
    await recover(seen);
    update.mockRestore();
    expect(await seen()).toEqual([true, true, true]);
    expect(csv.readRows(process.env.AIWAF_IP_EXEMPTIONS_CSV_PATH, ['ip_address'])).toHaveLength(1);
    expect([await exemptions.removeIp('203.0.113.1'), await exemptions.removePath('/open'), await geo.removeBlockedCountry('AA')]).toEqual([1, 1, 1]);
    state.locked = true;
    expect(await seen()).toEqual([false, false, false]);
    state.locked = false;
    await recover(seen);
    // Clearing them all does the same.
    csv.writeRows(process.env.AIWAF_IP_EXEMPTIONS_CSV_PATH, ['id', 'ip_address'], [{ id: 1, ip_address: '203.0.113.1' }]);
    expect(await exemptions.clear()).toBe(0);
    state.locked = true;
    expect(await exemptions.isIpExempt('203.0.113.1')).toBe(false);
    await real.destroy();
  });

  test('a removal the database made counts, though its row can\'t be dropped from the CSV file', async () => {
    const { state, real } = load();
    const manager = require('../lib/blocklistManager');
    const exemptions = require('../lib/exemptionStore');
    const geo = require('../lib/geoStore');
    const csv = require('../lib/csvStore');
    const ip = '203.0.113.1';
    const add = async () => {
      await manager.block(ip, 'x', { checkExemptions: false }); await exemptions.addIp(ip); await geo.addBlockedCountry('AA');
      for (const [name, field, value] of [['BLOCKED_IPS', 'ip_address', ip], ['IP_EXEMPTIONS', 'ip_address', ip], ['GEO_BLOCKED_COUNTRIES', 'country_code', 'AA']]) {
        csv.writeRows(process.env[`AIWAF_${name}_CSV_PATH`], ['id', field], [{ id: 1, [field]: value }]);
      }
    };
    await add();
    jest.spyOn(csv, 'updateRows').mockRejectedValue(Object.assign(new Error('denied'), { code: 'EACCES' }));
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    expect([await manager.unblock(ip), await exemptions.removeIp(ip), await geo.removeBlockedCountry('AA')]).toEqual([true, 1, 1]);
    expect(warn.mock.calls.flat().filter(text => /not from .*\(EACCES\)/.test(text))).toHaveLength(3);
    await add();
    expect([await manager.clear(), await exemptions.clear()]).toEqual([1, 1]);
    expect(warn).toHaveBeenCalledTimes(5);
    // Without the database nothing has removed it yet, so the failure is the caller's.
    state.locked = true;
    await expect(manager.unblock(ip)).rejects.toThrow('denied');
    await real.destroy();
  });

  test('a change to the exemption file waits for the process that holds it', async () => {
    load(true);
    const exemptions = require('../lib/exemptionStore');
    const file = process.env.AIWAF_IP_EXEMPTIONS_CSV_PATH;
    await exemptions.isIpExempt('x');
    fs.mkdirSync(`${file}.lock`);
    const adding = exemptions.addIp('203.0.113.2');
    await new Promise(resolve => setTimeout(resolve, 40));
    fs.writeFileSync(file, 'id,ip_address,reason,created_at\n1,203.0.113.1,theirs,x\n');
    fs.rmdirSync(`${file}.lock`);
    await adding;
    expect((await exemptions.listIps()).map(row => row.ip_address).sort()).toEqual(['203.0.113.1', '203.0.113.2']);
  });

  test('a change the database refuses is dropped, and a missing driver is not retried', async () => {
    const { link } = require('../lib/dbTables');
    const outage = code => Object.assign(new Error(code), { code });
    let error = outage('SQLITE_BUSY');
    let opens = 0;
    let stored = 0;
    const store = link(async () => { opens += 1; if (error) throw error; }, { csvPath: path.join(dir, 'x.csv'),
      apply: async changes => { if (changes.some(change => change.key === 'a')) throw outage('SQLITE_CONSTRAINT'); stored += changes.length; } });
    expect(await store.ready()).toBe(false);
    store.later({ key: 'a' });
    store.later({ key: 'b' });
    error = null;
    await recover(() => store.ready());
    expect([await store.ready(), stored, opens]).toEqual([true, 1, 2]);
    // One made just as the database came back is stored at once.
    store.later({ key: 'c' });
    await recover(() => null);
    expect(stored).toBe(2);
    error = outage('AIWAF_SQLITE_UNAVAILABLE');
    const missing = link(async () => { opens += 1; throw error; });
    opens = 0;
    for (let i = 0; i < 3; i += 1) { expect(await missing.ready()).toBe(false); clock += 6000; }
    missing.later({ key: 'd' });
    expect(fs.readdirSync(dir)).toEqual([]);
    expect(opens).toBe(1);
  });

  // Reads work and writes fail, as when another process holds SQLite's write lock.
  const readOnly = real => {
    const busy = () => { throw Object.assign(new Error('SQLITE_BUSY: failed'), { code: 'SQLITE_BUSY' }); };
    const wrap = query => new Proxy(query, { get(target, name) {
      if (['insert', 'del', 'update'].includes(name)) return state.writable ? target[name].bind(target) : busy;
      const value = target[name];
      return typeof value === 'function' && name !== 'then' ? (...args) => { const next = value.apply(target, args); return next === target ? wrap(target) : next; }
        : typeof value === 'function' ? value.bind(target) : value;
    } });
    const state = { writable: true };
    const fake = (...args) => wrap(real(...args));
    Object.assign(fake, { schema: real.schema, fn: real.fn, raw: real.raw.bind(real) });
    jest.doMock('../utils/db', () => fake);
    return state;
  };

  test('what was removed stays removed while the database can only be read', async () => {
    const { real } = load();
    const state = readOnly(real);
    const manager = require('../lib/blocklistManager');
    const exemptions = require('../lib/exemptionStore');
    const geo = require('../lib/geoStore');
    const quick = { checkExemptions: false };
    for (const n of [1, 2]) await manager.block(`203.0.113.${n}`, 'before', quick);
    await exemptions.addIp('203.0.113.6'); await exemptions.addPath('/open'); await geo.addBlockedCountry('AA');
    clock = Math.max(clock, Date.parse('2100-01-01'));
    state.writable = false;
    await manager.unblock('203.0.113.1'); await exemptions.removeIp('203.0.113.6'); await geo.removeBlockedCountry('AA');
    const seen = async () => [await manager.isBlocked('203.0.113.1'), await exemptions.isIpExempt('203.0.113.6'), await geo.isBlockedCountry('AA')];
    await recover(seen);
    expect(await seen()).toEqual([false, false, false]);
    expect([await exemptions.isPathExempt('/open')]).toEqual([true]);
    await manager.clear(); await exemptions.clear();
    await recover(seen);
    expect([await manager.isBlocked('203.0.113.2'), await exemptions.isPathExempt('/open')]).toEqual([false, false]);
    await real.destroy();
  });

  test('a removal made after a waiting addition wins', async () => {
    const { state, real } = load();
    const manager = require('../lib/blocklistManager');
    const exemptions = require('../lib/exemptionStore');
    const geo = require('../lib/geoStore');
    state.locked = true;
    await manager.block('203.0.113.1', 'during', { checkExemptions: false });
    await manager.block('203.0.113.2', 'during', { checkExemptions: false });
    await exemptions.addIp('203.0.113.8'); await exemptions.addPath('/a'); await geo.addBlockedCountry('AA');
    // Another process, with the database working again, removes them.
    const other = path.join(dir, 'other');
    fs.mkdirSync(other);
    clock += 1000;
    restart(real, false);
    for (const name of ['BLOCKED_IPS', 'IP_EXEMPTIONS', 'PATH_EXEMPTIONS', 'GEO_BLOCKED_COUNTRIES']) process.env[`AIWAF_${name}_CSV_PATH`] = path.join(other, `${name}.csv`);
    await require('../lib/blocklistManager').unblock('203.0.113.1');
    await require('../lib/exemptionStore').clear();
    await require('../lib/geoStore').removeBlockedCountry('AA');
    state.locked = false;
    await recover(() => Promise.all([manager.isBlocked('x'), exemptions.isIpExempt('x'), geo.isBlockedCountry('x')]));
    expect([await manager.isBlocked('203.0.113.1'), await manager.isBlocked('203.0.113.2'), await exemptions.isIpExempt('203.0.113.8'),
      await exemptions.isPathExempt('/a'), await geo.isBlockedCountry('AA')]).toEqual([false, true, false, false, false]);
    await real.destroy();
  });

  test('what other processes changed before it holds during it', async () => {
    const { state, real } = load();
    const exemptions = require('../lib/exemptionStore');
    const geo = require('../lib/geoStore');
    const manager = require('../lib/blocklistManager');
    await manager.initialize();
    await exemptions.addIp('203.0.113.7'); await geo.addBlockedCountry('AA');
    await real('ip_exemptions').del(); await real('geo_blocked_countries').del();
    await real('ip_exemptions').insert([{ ip_address: '203.0.113.8' }, { ip_address: '203.0.113.9' }]);
    await real('geo_blocked_countries').insert({ country_code: 'BB' });
    const seen = async () => [await exemptions.isIpExempt('203.0.113.7'), await exemptions.isIpExempt('203.0.113.8'),
      await geo.isBlockedCountry('AA'), await geo.isBlockedCountry('BB')];
    await seen();
    state.locked = true;
    expect(await seen()).toEqual([false, true, false, true]);
    expect(await exemptions.isIpExempt('203.0.113.9')).toBe(false);
    state.locked = false;
    await recover(seen);
    // The whole list is read again every minute, along with changes left by a process that ended.
    await real('ip_exemptions').insert({ ip_address: '203.0.113.10' });
    await real('blocked_ips').insert({ ip_address: '203.0.113.12', reason: 'x', blocked_at: clock / 1000 });
    fs.writeFileSync(`${process.env.AIWAF_IP_EXEMPTIONS_CSV_PATH}.pending.999999999-00000000-0000-4000-8000-000000000001.jsonl`,
      JSON.stringify({ key: 'ip_exemptions:203.0.113.11', table: 'ip_exemptions', value: '203.0.113.11', reason: 'cli', at: clock }));
    clock += 60000;
    await recover(() => Promise.all([seen(), manager.isBlocked('x')]));
    expect(await real('ip_exemptions').where('ip_address', '203.0.113.11')).toHaveLength(1);
    state.locked = true;
    expect([await exemptions.isIpExempt('203.0.113.10'), await manager.isBlocked('203.0.113.12')]).toEqual([true, true]);
    await real.destroy();
  });

  test('older blocks, conversions and exemptions in the CSV file are kept', async () => {
    const { state, real } = load();
    let manager = require('../lib/blocklistManager');
    await manager.initialize();
    const row = { reason: 'x', reputation_reason: 'x', blocked_at: clock / 1000, expires_at: clock / 1000 - 1, permanent: false };
    for (let i = 0; i < 10000; i += 100) await real('blocked_ips').insert(Array.from({ length: 100 }, (_, n) => ({ ...row, ip_address: `x${i + n}` })));
    await real('blocked_ips').insert({ ip_address: '203.0.113.1', reason: 'old', blocked_at: 1700000000 });
    await real('blocked_ips').insert({ ip_address: '203.0.113.2', reason: 'old', blocked_at: 1700000000 });
    ({ state: state.other } = restart(real, false));
    manager = require('../lib/blocklistManager');
    const exemptions = require('../lib/exemptionStore');
    await manager.initialize(); await exemptions.initialize();
    fs.writeFileSync(process.env.AIWAF_IP_EXEMPTIONS_CSV_PATH, 'id,ip_address,reason,created_at\n1,203.0.113.9,manual,2026-01-01T00:00:00Z\n');
    state.other.locked = true;
    expect(await manager.isBlocked('203.0.113.1')).toBe(true);
    await exemptions.addIp('203.0.113.9');
    expect(await manager.migrateLegacy({ duration: 3600, now: clock / 1000 })).toMatchObject({ changed: 2 });
    await manager.block('203.0.113.2', 'again', { checkExemptions: false });
    expect(await manager.importRecords([{ ip: '203.0.113.3', reason: 'imported' }])).toBe(1);
    state.other.locked = false;
    await recover(() => Promise.all([manager.isBlocked('x'), exemptions.isIpExempt('x')]));
    expect(await exemptions.isIpExempt('203.0.113.9')).toBe(true);
    expect(await Promise.all([1, 2, 3].map(async n => (await manager.getBlockInfo(`203.0.113.${n}`)).permanent))).toEqual([false, false, true]);
    await real.destroy();
  });

  test('changes are kept after an error without a code', async () => {
    const { link } = require('../lib/dbTables');
    let error = new Error('Knex: Timeout acquiring a connection');
    const applied = [];
    const store = link(async () => {}, { csvPath: path.join(dir, 'x.csv'), apply: async () => { if (error) throw error; },
      applied: changes => applied.push(...changes.map(change => change.key)) });
    store.later({ key: 'a' });
    expect([await store.ready(), applied, pendingFiles().length]).toEqual([false, [], 1]);
    error = null;
    await recover(() => store.ready());
    expect([applied, pendingFiles()]).toEqual([['a'], []]);
  });

  const pendingFiles = () => fs.readdirSync(dir).filter(name => name.includes('.pending.'));
  // Starts again as a new process does: nothing in memory, the same files and database.
  const restart = (real, locked) => { jest.resetModules(); return load(locked, real); };

  test('changes made during it outlive a restart', async () => {
    let { state, real } = load();
    let manager = require('../lib/blocklistManager');
    let exemptions = require('../lib/exemptionStore');
    let geo = require('../lib/geoStore');
    const quick = { checkExemptions: false };
    for (const n of [1, 2, 4]) await manager.block(`203.0.113.${n}`, 'before', quick);
    await exemptions.addIp('198.51.100.1');
    await geo.addBlockedCountry('AA');
    state.locked = true;
    clock += 1000;
    await manager.block('203.0.113.3', 'during', quick);
    await manager.unblock('203.0.113.1');
    await manager.unblock('203.0.113.2');
    await manager.unblock('203.0.113.4');
    await manager.block('203.0.113.4', 'again', quick);
    await exemptions.addPath('/open'); await exemptions.removeIp('198.51.100.1');
    await geo.addBlockedCountry('BB'); await geo.removeBlockedCountry('AA');
    // Another process blocks an unblocked address again, later.
    clock += 1000;
    await real('blocked_ips').where('ip_address', '203.0.113.2').update({ blocked_at: clock / 1000, reason: 'theirs' });
    expect(pendingFiles().length).toBe(3);
    // Restarted while still locked, then again once it's free.
    ({ state } = restart(real, true));
    manager = require('../lib/blocklistManager');
    expect(await manager.isBlocked('203.0.113.3')).toBe(true);
    ({ state } = restart(real, false));
    manager = require('../lib/blocklistManager');
    exemptions = require('../lib/exemptionStore');
    geo = require('../lib/geoStore');
    expect(await manager.isBlocked('203.0.113.3')).toBe(true);
    expect((await real('blocked_ips').pluck('ip_address')).sort()).toEqual(['203.0.113.2', '203.0.113.3', '203.0.113.4']);
    expect((await manager.getBlockInfo('203.0.113.4')).reason).toBe('again');
    expect([await exemptions.isPathExempt('/open/x'), await exemptions.isIpExempt('198.51.100.1')]).toEqual([true, false]);
    expect((await geo.listBlockedCountries()).map(row => row.country_code)).toEqual(['BB']);
    expect(pendingFiles()).toEqual([]);
    await new Promise(resolve => setTimeout(resolve, 30));
    expect(fs.readFileSync(process.env.AIWAF_BLOCKED_IPS_CSV_PATH, 'utf8')).not.toContain('203.0.113.3');
    await real.destroy();
  });

  test('a clear made during it is stored after a restart, and spares later blocks', async () => {
    const { state, real } = load();
    const quick = { checkExemptions: false };
    const manager = require('../lib/blocklistManager');
    await manager.block('203.0.113.1', 'before', quick); await manager.block('203.0.113.2', 'before', quick);
    state.locked = true;
    clock += 1000;
    await manager.clear();
    clock += 1000;
    await manager.block('203.0.113.3', 'after', quick);
    await real('blocked_ips').where('ip_address', '203.0.113.2').update({ blocked_at: clock / 1000 });
    restart(real, false);
    await require('../lib/blocklistManager').initialize();
    expect((await real('blocked_ips').pluck('ip_address')).sort()).toEqual(['203.0.113.2', '203.0.113.3']);
    await real.destroy();
  });

  test('a replay the database interrupts starts over, and files of running processes are left alone', async () => {
    const { pendingChanges } = require('../lib/pendingChanges');
    Date.now.mockRestore();
    const prefix = path.join(dir, 'x.csv.pending.');
    const uuid = '00000000-0000-4000-8000-00000000000';
    const line = (key, at) => `\n${JSON.stringify({ key, at })}`;
    // From a process that ended, one that runs, and one that ran long ago; with a line cut short.
    fs.writeFileSync(`${prefix}999999999-${uuid}1.jsonl`, `${line('b', 2)}${line('a', 1)}\n{"key":"c`);
    fs.writeFileSync(`${prefix}${process.ppid}-${uuid}2.jsonl`, line('live', 3));
    fs.writeFileSync(`${prefix}${process.ppid}-${uuid}3.jsonl`, line('old', 4));
    fs.utimesSync(`${prefix}${process.ppid}-${uuid}3.jsonl`, 1, 1);
    const queue = pendingChanges(prefix);
    queue.adopt();
    await expect(queue.drain(async () => { throw new Error('locked'); })).rejects.toThrow('locked');
    expect(queue.waiting()).toBe(true);
    queue.add({ key: 'a', again: true });
    let stored;
    await queue.drain(async changes => { stored = changes.map(change => change.key); });
    expect([stored, queue.waiting(), pendingFiles().length]).toEqual([['b', 'old', 'a'], false, 1]);
  });

  test('changes are kept in memory when the disk refuses them, and a long file is shortened', async () => {
    const { pendingChanges, MAX_BYTES } = require('../lib/pendingChanges');
    const queue = pendingChanges(path.join(dir, 'y.csv.pending.'));
    const append = jest.spyOn(fs, 'appendFileSync').mockImplementation(() => { throw new Error('ENOSPC'); });
    queue.add({ key: 'gone' }); queue.add({ key: '*' }); queue.add({ key: 'kept' });
    append.mockRestore();
    const pad = 'x'.repeat(MAX_BYTES / 16);
    queue.add({ key: '*' });
    for (let i = 0; i < 20; i += 1) { clock += 1; queue.add({ key: `k${i}`, pad }); }
    const [file] = pendingFiles();
    expect(fs.statSync(path.join(dir, file)).size).toBeLessThan(MAX_BYTES + 1000);
    let keys;
    await queue.drain(async changes => { keys = changes.map(change => change.key); });
    expect([keys[0], keys.at(-1), keys.includes('kept')]).toEqual(['*', 'k19', false]);
    expect(pendingFiles()).toEqual([]);
  });
});
