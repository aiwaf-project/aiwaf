// Changes that wait in files while the database is down.
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawnSync } = require('child_process');
const { pendingChanges } = require('../lib/pendingChanges');

let dir;
let prefix;
let clock;
beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-pending-'));
  prefix = path.join(dir, 'blocked.csv.pending.');
  clock = Date.now();
  // Each change gets its own time, so their order is certain.
  jest.spyOn(Date, 'now').mockImplementation(() => (clock += 1));
});
afterEach(() => {
  jest.restoreAllMocks();
  fs.rmSync(dir, { recursive: true, force: true });
});

const keys = pending => pending.changes().map(change => change.key);
const uuid = '00000000-0000-4000-8000-000000000000';
const left = (pid, ...lines) => {
  const file = `${prefix}${pid}-${uuid}.jsonl`;
  fs.writeFileSync(file, lines.map(line => `\n${typeof line === 'string' ? line : JSON.stringify(line)}`).join(''));
  return file;
};

test('the last change to a key wins, and a clear replaces what came before it', () => {
  const pending = pendingChanges(prefix);
  expect(pending.waiting()).toBe(false);
  pending.add({ key: 'a', row: { n: 1 } });
  pending.add({ key: 'b', row: { n: 1 } });
  pending.add({ key: 'a', row: { n: 2 } });
  expect(pending.waiting()).toBe(true);
  expect(pending.changes().map(({ key, row }) => [key, row.n])).toEqual([['b', 1], ['a', 2]]);
  pending.add({ key: '*' });
  pending.add({ key: 'c', row: { n: 3 } });
  expect(keys(pending)).toEqual(['*', 'c']);
});

test('a row added after its removal replaces the stored one', () => {
  const pending = pendingChanges(prefix);
  pending.add({ key: 'a' });
  pending.add({ key: 'a', row: { n: 1 } });
  expect(pending.changes()).toEqual([expect.objectContaining({ key: 'a', replace: true })]);
});

test('drain keeps every change when storing fails, and forgets them once stored', async () => {
  const pending = pendingChanges(prefix);
  pending.add({ key: 'a' });
  await expect(pending.drain(async () => { throw new Error('locked'); })).rejects.toThrow('locked');
  pending.add({ key: 'b' });
  expect(keys(pending)).toEqual(['a', 'b']);
  // One added while the others are stored waits for the next drain.
  await pending.drain(async changes => {
    expect(changes.map(change => change.key)).toEqual(['a', 'b']);
    pending.add({ key: 'c' });
  });
  expect(keys(pending)).toEqual(['c']);
  await pending.drain(async () => {});
  expect(pending.waiting()).toBe(false);
  expect(fs.readdirSync(dir)).toEqual([]);
});

test('files of ended processes are taken over, and those of running ones left', () => {
  const ended = spawnSync(process.execPath, ['-e', '']).pid;
  // A line cut short by a crash is skipped.
  const old = left(ended, { key: 'a', at: 1 }, '{"key":"cut');
  const other = left(process.ppid, { key: 'b', at: 2 });
  fs.writeFileSync(`${prefix}notes.txt`, 'not a change file');
  const pending = pendingChanges(prefix);
  pending.adopt();
  expect(keys(pending)).toEqual(['a']);
  expect(fs.existsSync(old)).toBe(false);
  expect(fs.existsSync(other)).toBe(true);
  // One untouched for long is taken even so.
  fs.utimesSync(other, 1, 1);
  pending.adopt();
  expect(keys(pending)).toEqual(['a', 'b']);
  expect(fs.existsSync(`${prefix}notes.txt`)).toBe(true);
});

test('a file that cannot be read is left in place and reported once', () => {
  const file = left(process.pid, { key: 'a', at: 1 });
  jest.spyOn(fs, 'accessSync').mockImplementation(() => { throw Object.assign(new Error('denied'), { code: 'EACCES' }); });
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  const pending = pendingChanges(prefix);
  pending.adopt();
  pending.adopt();
  expect(warn).toHaveBeenCalledTimes(1);
  expect(warn.mock.calls[0][0]).toContain('EACCES');
  expect(pending.waiting()).toBe(false);
  expect(fs.existsSync(file)).toBe(true);
});

test('changes stay in memory when the disk takes none', async () => {
  jest.spyOn(fs, 'appendFileSync').mockImplementation(() => { throw Object.assign(new Error('full'), { code: 'ENOSPC' }); });
  const pending = pendingChanges(prefix);
  pending.add({ key: 'a' });
  pending.add({ key: '*' });
  pending.add({ key: 'b' });
  expect(keys(pending)).toEqual(['*', 'b']);
  await pending.drain(async changes => expect(changes).toHaveLength(2));
  expect(pending.waiting()).toBe(false);
});

test('a file past its size limit keeps its newest changes and the clear', () => {
  const pending = pendingChanges(prefix);
  const text = 'x'.repeat(1024 * 1024);
  pending.add({ key: '*' });
  for (let i = 0; i < 8; i += 1) pending.add({ key: `k${i}`, row: { text } });
  const kept = keys(pending);
  expect(kept[0]).toBe('*');
  expect(kept[kept.length - 1]).toBe('k7');
  expect(kept).not.toContain('k0');
});
