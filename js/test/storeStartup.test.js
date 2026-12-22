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
  const { ensureTable, once } = require('../lib/dbTables');
  const schema = (...exists) => ({ schema: { hasTable: async () => exists.shift(), createTable: async () => { throw new Error('create failed'); } } });
  await expect(ensureTable(schema(false, true), 't', () => {})).resolves.toBe(true);
  await expect(ensureTable(schema(false, false), 't', () => {})).rejects.toThrow('create failed');
  await expect(ensureTable(schema(true), 't', () => {})).resolves.toBe(false);
  let runs = 0;
  const start = once(async () => { runs += 1; if (runs === 1) throw new Error('first'); return runs; });
  await expect(start()).rejects.toThrow('first');
  expect(await Promise.all([start(), start()])).toEqual([2, 2]);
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
