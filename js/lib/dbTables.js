'use strict';

const { pendingChanges } = require('./pendingChanges');

/**
 * Creates a table unless it exists. Requests, or processes, that arrive together can all find it
 * missing, and only one can create it, so an error counts only while the table is still missing.
 */
async function ensureTable(db, name, build) {
  if (await db.schema.hasTable(name)) return false;
  try {
    await db.schema.createTable(name, build);
  } catch (error) {
    if (!await db.schema.hasTable(name)) throw error;
  }
  return true;
}

/**
 * When entries of a table were removed. A change made during an outage can be stored long after
 * another process removed the same entry, and the entry's own table no longer shows that.
 */
function removals(db, table) {
  const log = 'aiwaf_removals';
  return {
    /** Records that keys were removed at a time in ms; '*' stands for all of them. */
    async record(keys, at = Date.now()) {
      await ensureTable(db, log, build => {
        build.string('entry').primary();
        build.bigInteger('removed_at').notNullable();
      });
      for (let i = 0; i < keys.length; i += 200) {
        await db(log).insert(keys.slice(i, i + 200).map(key => ({ entry: `${table}:${key}`, removed_at: at })))
          .onConflict('entry').merge({ removed_at: db.raw(`max(${log}.removed_at, excluded.removed_at)`) });
      }
    },
    /** A test of whether a key, of those given, was removed after a time in ms. */
    async since(keys) {
      if (!await db.schema.hasTable(log)) return () => false;
      const rows = await db(log).whereIn('entry', [...keys, '*'].map(key => `${table}:${key}`));
      const times = new Map(rows.map(row => [row.entry, Number(row.removed_at)]));
      return (key, at) => [key, '*'].some(name => times.get(`${table}:${name}`) > at);
    }
  };
}

// How long a store uses its CSV file after a database error before it tries the database again.
const RETRY_MS = 5000;
// How often a working store looks for changes left by other processes, and reads its table again.
const CHECK_MS = 60000;
const BATCH = 200;
// Errors that say one change can't be stored. After any other, every change is kept.
const REFUSED = /^SQLITE_(?:CONSTRAINT|MISMATCH|TOOBIG|RANGE)/;

/**
 * A store's link to its database. A locked file or a full disk is often over in seconds, so a
 * failure moves the store to its CSV file only until the database works again. open() makes and
 * loads the tables; it runs before the first use, again after a failure, and every minute while the
 * database works, when it's passed true. Changes made in
 * between wait in files beside csvPath; apply(changes) stores up to BATCH of them, oldest first, and
 * applied(changes) runs after all, with those stored. forget(change) takes what a waiting removal
 * or clear covers out of the rows open() loaded, as storing it can fail.
 */
function link(open, { csvPath, apply, applied = () => {}, forget = () => {} } = {}) {
  let tried = false;
  let available = false;
  let missing = false;
  let failedAt = 0;
  let checkedAt = 0;
  let running = null;
  const pending = csvPath ? pendingChanges(`${csvPath}.pending.`) : null;

  const store = async changes => {
    const stored = [];
    for (let i = 0; i < changes.length; i += BATCH) {
      const batch = changes.slice(i, i + BATCH);
      try {
        await apply(batch);
        stored.push(...batch);
      } catch (error) {
        if (!REFUSED.test(String(error?.code))) throw error;
        // One change can't be stored: the others still are.
        for (const change of batch) {
          try {
            await apply([change]);
            stored.push(change);
          } catch (single) { if (!REFUSED.test(String(single?.code))) throw single; }
        }
      }
    }
    applied(stored);
  };

  const attempt = () => (running ||= (async () => {
    try {
      await open(available);
      // Changes made meanwhile, or before a restart, are stored before the database is read.
      pending?.adopt();
      if (pending?.waiting()) pending.changes().forEach(forget);
      while (pending?.waiting()) await pending.drain(store);
      available = true;
      checkedAt = Date.now();
    } catch (error) {
      available = false;
      failedAt = Date.now();
      // sqlite3 that can't load stays that way until the process restarts.
      missing = error?.code === 'AIWAF_SQLITE_UNAVAILABLE';
    }
    tried = true;
    running = null;
  })());

  return {
    /** Whether to use the database. Only the first call waits for it; later tries run alongside. */
    async ready() {
      if (!tried) await attempt();
      else if (!available && !missing && Date.now() - failedAt >= RETRY_MS) attempt();
      else if (available && pending && Date.now() - checkedAt >= CHECK_MS) attempt();
      return available;
    },
    failed() {
      available = false;
      failedAt = Date.now();
    },
    /** Keeps a change for the database. A later change with the same key, or to '*', replaces it. */
    later(change) {
      if (missing) return;
      pending.add(change);
      if (available) attempt();
    }
  };
}

/** A CSV file's rows, and those last seen in the database that it doesn't have. */
function withKnown(rows, known, field) {
  const listed = new Set(rows.map(row => String(row[field])));
  return [...rows, ...[...known.values()].filter(row => !listed.has(String(row[field])))];
}

/** Whether a row was made after a time in ms. SQLite writes created_at in UTC, without saying so. */
function madeAfter(row, at) {
  const text = String(row.created_at ?? '');
  const made = /^\d+$/.test(text) ? Number(text) : Date.parse(/^[\d-]+ [\d:.]+$/.test(text) ? `${text.replace(' ', 'T')}Z` : text);
  return made > at;
}

/** Replaces what a store knows of its table with the rows just read from it. */
function remember(known, rows, field) {
  known.clear();
  for (const row of rows || []) known.set(String(row[field]), row);
}

/**
 * Runs a removal's update of its CSV file. When the database took the removal, it has been made, so
 * an update that fails is only reported.
 */
async function dropRows(stored, csvPath, update) {
  try {
    return await update();
  } catch (error) {
    if (!stored) throw error;
    console.warn(`[aiwaf] Removed from the database, but not from ${csvPath} (${error.code || error.message}). What is left there applies again if the database fails.`);
    return 0;
  }
}

module.exports = { dropRows, ensureTable, link, removals, madeAfter, withKnown, remember, RETRY_MS };
