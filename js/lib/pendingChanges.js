'use strict';

const fs = require('fs');
const path = require('path');
const { randomUUID } = require('crypto');

// A process's file is shortened to its newest changes past this size.
const MAX_BYTES = 8 * 1024 * 1024;
// Changes kept in memory when they can't be written to disk either.
const MAX_MEMORY = 10000;
// A file untouched for this long is taken over even if its process seems to run: the process is
// idle, or another program now has its number.
const STALE_MS = 10 * 60 * 1000;

function running(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return error.code === 'EPERM';
  }
}

/** The last change to each key, oldest first. A change to '*' replaces every one before it. */
function latest(changes) {
  const last = new Map();
  for (const change of changes.sort((a, b) => a.at - b.at)) {
    if (change.key === '*') last.clear();
    // A block made after an unblock or a conversion replaces the stored one too.
    const before = last.get(change.key);
    if (before && change.row && (before.replace || !before.row)) change.replace = true;
    last.delete(change.key);
    last.set(change.key, change);
  }
  return [...last.values()];
}

function read(file) {
  const changes = [];
  for (const line of fs.readFileSync(file, 'utf8').split('\n')) {
    // A line cut off by a crash or a full disk is skipped.
    try {
      const change = JSON.parse(line);
      if (change && typeof change.key === 'string' && Number.isFinite(change.at)) changes.push(change);
    } catch (_) { /* not a whole line */ }
  }
  return changes;
}

/**
 * Changes waiting for the database, one JSON line each, so they outlive a restart. Every process
 * writes files of its own, named by its number after the given prefix, and takes over those whose
 * process has ended. Taking one is a rename, so each file has one taker.
 */
function pendingChanges(prefix) {
  prefix = path.normalize(prefix);
  const dir = path.dirname(prefix);
  const base = path.basename(prefix);
  const memory = new Map();
  // Files taken but not yet stored, and the one being written.
  const taken = new Set();
  let current = null;
  let size = 0;

  // Files already reported as unusable.
  const warned = new Set();

  const fresh = () => `${prefix}${process.pid}-${randomUUID()}.jsonl`;

  function shorten() {
    let bytes = 0;
    const lines = [];
    const changes = latest(read(current));
    // The oldest go first, but never a clear: without it, what it removed would come back.
    const clear = changes[0]?.key === '*' ? changes.shift() : null;
    for (const change of changes.reverse()) {
      const line = `\n${JSON.stringify(change)}`;
      bytes += Buffer.byteLength(line);
      if (bytes > MAX_BYTES / 2) break;
      lines.unshift(line);
    }
    if (clear) lines.unshift(`\n${JSON.stringify(clear)}`);
    const temp = `${current}.tmp`;
    fs.writeFileSync(temp, lines.join(''));
    fs.renameSync(temp, current);
    size = fs.statSync(current).size;
  }

  function take(file) {
    const mine = fresh();
    try {
      // One that can't be read stays: once taken, it would hold up every other change.
      fs.accessSync(file, fs.constants.R_OK);
      fs.renameSync(file, mine);
    } catch (error) {
      if (error.code === 'ENOENT') return;
      throw error;
    }
    taken.add(mine);
    // Only its owner may set the times, which another user's process, such as root's, made it.
    try { const now = new Date(); fs.utimesSync(mine, now, now); } catch (_) { /* read all the same */ }
  }

  function readAll(files) {
    const changes = [...memory.values()];
    for (const file of files) {
      try { changes.push(...read(file)); } catch (error) { if (error.code !== 'ENOENT') throw error; }
    }
    return latest(changes);
  }

  return {
    add(change) {
      const entry = { ...change, at: Date.now() };
      try {
        if (!current) { fs.mkdirSync(dir, { recursive: true }); current = fresh(); size = 0; }
        // The line break comes first, so a line cut short doesn't spoil the next.
        const line = `\n${JSON.stringify(entry)}`;
        fs.appendFileSync(current, line);
        size += Buffer.byteLength(line);
        if (size > MAX_BYTES) shorten();
      } catch (_) {
        if (entry.key === '*') memory.clear();
        memory.delete(entry.key);
        if (memory.size >= MAX_MEMORY) memory.delete([...memory.keys()].find(key => key !== '*'));
        memory.set(entry.key, entry);
      }
    },

    /** Takes over the files left by processes that ended. */
    adopt() {
      let names = [];
      try { names = fs.readdirSync(dir); } catch (_) { return; }
      for (const name of names) {
        const file = path.join(dir, name);
        const owner = name.startsWith(base) && /^(\d+)-[0-9a-f-]{36}\.jsonl$/.exec(name.slice(base.length));
        if (!owner || taken.has(file) || file === current) continue;
        try {
          const pid = Number(owner[1]);
          // This process's own number on a file it didn't write is left from before a restart.
          if (pid !== process.pid && running(pid) && Date.now() - fs.statSync(file).mtimeMs < STALE_MS) continue;
          take(file);
        } catch (error) {
          // Left where it is. ENOENT is another process taking it.
          if (error.code === 'ENOENT' || warned.has(file)) continue;
          warned.add(file);
          console.warn(`[aiwaf] Changes waiting in ${file} can't be stored (${error.code}). Give the app's user access to the file and its folder.`);
        }
      }
    },

    waiting() { return !!current || taken.size > 0 || memory.size > 0; },

    /** The waiting changes, oldest first. */
    changes() { return readAll(current ? [...taken, current] : taken); },

    /** Hands every waiting change to store, then forgets them. If it throws they are all kept. */
    async drain(store) {
      if (current) {
        if (fs.existsSync(current)) taken.add(current);
        current = null;
      }
      const files = [...taken];
      const held = [...memory.values()];
      await store(readAll(files));
      for (const file of files) {
        fs.rmSync(file, { force: true });
        taken.delete(file);
      }
      for (const change of held) if (memory.get(change.key) === change) memory.delete(change.key);
    }
  };
}

module.exports = { pendingChanges, MAX_BYTES };
