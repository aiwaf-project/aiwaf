// A store's tables, and its link to a database that can fail for a while.
const fs = require('fs');
const os = require('os');
const path = require('path');
const { dropRows, ensureTable, link, madeAfter, remember, removals, withKnown, RETRY_MS } = require('../lib/dbTables');

let dir;
let csvPath;
let now;
beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-tables-'));
  csvPath = path.join(dir, 'rows.csv');
  now = Date.now();
  jest.spyOn(Date, 'now').mockImplementation(() => (now += 1));
});
afterEach(() => {
  jest.restoreAllMocks();
  fs.rmSync(dir, { recursive: true, force: true });
});
const settle = () => new Promise(resolve => setTimeout(resolve, 50));
const failure = code => Object.assign(new Error(code), { code });

test('ensureTable reports a real failure, and not a table another process made first', async () => {
  const schema = (...exists) => ({ schema: { hasTable: async () => exists.shift(), createTable: async () => { throw new Error('create failed'); } } });
  await expect(ensureTable(schema(true), 't', () => {})).resolves.toBe(false);
  await expect(ensureTable(schema(false, true), 't', () => {})).resolves.toBe(true);
  await expect(ensureTable(schema(false, false), 't', () => {})).rejects.toThrow('create failed');
});

test('removals tell whether a key, or all of them, went after a time', async () => {
  const db = require('../utils/db');
  try {
    const log = removals(db, 'layout_test');
    expect((await log.since(['a']))('a', 0)).toBe(false);
    await log.record(['a'], 100);
    // An older time never replaces a newer one.
    await log.record(['a'], 50);
    let removed = await log.since(['a', 'b']);
    expect([removed('a', 99), removed('a', 100), removed('b', 0)]).toEqual([true, false, false]);
    expect((await removals(db, 'other_table').since(['a']))('a', 0)).toBe(false);
    await log.record(['*'], 200);
    removed = await log.since(['a', 'b']);
    expect([removed('a', 150), removed('b', 199), removed('b', 200)]).toEqual([true, true, false]);
  } finally {
    await db.destroy();
  }
});

test('a failed store tries the database again after a while, then stores what waited', async () => {
  let down = true;
  const stored = [];
  const applied = jest.fn();
  const forget = jest.fn();
  const open = jest.fn(async () => { if (down) throw failure('SQLITE_BUSY'); });
  const store = link(open, { csvPath, apply: async changes => { stored.push(...changes.map(change => change.key)); }, applied, forget });
  expect(await store.ready()).toBe(false);
  store.later({ key: 'a' });
  expect(await store.ready()).toBe(false);
  expect(open).toHaveBeenCalledTimes(1);
  down = false;
  now += RETRY_MS;
  // The try runs alongside, so this call still uses the CSV file.
  expect(await store.ready()).toBe(false);
  await settle();
  expect(await store.ready()).toBe(true);
  expect(stored).toEqual(['a']);
  expect(applied.mock.calls[0][0]).toHaveLength(1);
  expect(forget).toHaveBeenCalledTimes(1);
  store.failed();
  expect(await store.ready()).toBe(false);
});

test('one change the database refuses holds up no other', async () => {
  const stored = [];
  const store = link(async () => {}, { csvPath, apply: async changes => {
    if (changes.some(change => change.key === 'bad')) throw failure('SQLITE_CONSTRAINT');
    stored.push(...changes.map(change => change.key));
  } });
  for (const key of ['a', 'bad', 'b']) store.later({ key });
  expect(await store.ready()).toBe(true);
  expect(stored).toEqual(['a', 'b']);
  expect(fs.readdirSync(dir)).toEqual([]);
});

test('any other error keeps every change, and a missing sqlite3 is not tried again', async () => {
  const store = link(async () => {}, { csvPath, apply: async () => { throw failure('SQLITE_FULL'); } });
  store.later({ key: 'a' });
  expect(await store.ready()).toBe(false);
  expect(fs.readdirSync(dir)).toHaveLength(1);

  const open = jest.fn(async () => { throw failure('AIWAF_SQLITE_UNAVAILABLE'); });
  const missing = link(open, { csvPath: path.join(dir, 'none.csv') });
  await missing.ready();
  now += RETRY_MS;
  await missing.ready();
  missing.later({ key: 'a' });
  expect(open).toHaveBeenCalledTimes(1);
  expect(fs.readdirSync(dir).filter(name => name.startsWith('none'))).toEqual([]);
});

test('the rows of a CSV file come before those last seen in the database', () => {
  const known = new Map([['old', {}]]);
  remember(known, [{ ip: 'a', from: 'db' }, { ip: 'b', from: 'db' }], 'ip');
  expect(withKnown([{ ip: 'a', from: 'csv' }], known, 'ip')).toEqual([{ ip: 'a', from: 'csv' }, { ip: 'b', from: 'db' }]);
  remember(known, null, 'ip');
  expect(known.size).toBe(0);
});

test('madeAfter reads SQLite times as UTC', () => {
  const at = Date.UTC(2026, 0, 2, 3, 4, 5);
  for (const made of ['2026-01-02 03:04:05', '2026-01-02T03:04:05Z', String(at), at]) {
    expect([made, madeAfter({ created_at: made }, at - 1), madeAfter({ created_at: made }, at)]).toEqual([made, true, false]);
  }
  expect(madeAfter({}, 0)).toBe(false);
});

test('a CSV update that fails only counts when the database did not take the removal', async () => {
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  const fail = async () => { throw failure('EACCES'); };
  expect(await dropRows(true, csvPath, async () => 2)).toBe(2);
  expect(await dropRows(true, csvPath, fail)).toBe(0);
  expect(warn).toHaveBeenCalledTimes(1);
  await expect(dropRows(false, csvPath, fail)).rejects.toThrow('EACCES');
});
