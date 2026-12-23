const path = require('path');
const db = require('../utils/db');
const csvStore = require('./csvStore');
const { dropRows, ensureTable, link, removals, madeAfter, withKnown, remember } = require('./dbTables');

// A path is under an exempt prefix when it is that path or below it: /health covers /health and
// /health/live, not /healthcare. A prefix ending in / is matched the same way, and / alone is
// only the home page.
function underPrefix(pathValue, prefix) {
  const base = String(prefix || '').replace(/\/+$/, '');
  return base === '' ? String(prefix || '') !== '' && pathValue === '/' : pathValue === base || pathValue.startsWith(`${base}/`);
}

const ipHeaders = ['id', 'ip_address', 'reason', 'created_at'];
const pathHeaders = ['id', 'path_prefix', 'reason', 'created_at'];

const ipCsvPath = process.env.AIWAF_IP_EXEMPTIONS_CSV_PATH || path.join('logs', 'storage', 'ip_exemptions.csv');
const pathCsvPath = process.env.AIWAF_PATH_EXEMPTIONS_CSV_PATH || path.join('logs', 'storage', 'path_exemptions.csv');

const database = link(async () => {
  await ensureTable(db, 'ip_exemptions', table => {
    table.increments('id').primary();
    table.string('ip_address').notNullable().unique();
    table.string('reason').defaultTo('manual');
    table.timestamp('created_at').defaultTo(db.fn.now());
  });

  await ensureTable(db, 'path_exemptions', table => {
    table.increments('id').primary();
    table.string('path_prefix').notNullable().unique();
    table.string('reason').defaultTo('manual');
    table.timestamp('created_at').defaultTo(db.fn.now());
  });
  await ips.load();
  await paths.load();
}, {
  csvPath: ipCsvPath,
  // Changes made during an outage, each to the list its table names, or to both.
  async apply(changes) {
    for (const change of changes) {
      const list = { ip_exemptions: ips, path_exemptions: paths }[change.table];
      if (change.key === '*') { await ips.clearTable(change.at); await paths.clearTable(change.at); }
      else if (list && typeof change.value === 'string') await list.apply(change);
    }
  },
  forget(change) { ips.forget(change); paths.forget(change); }
});

async function initialize() {
  return database.ready();
}

// One exemption table and its CSV file, which are read and written the same way for both.
function exemptionList(table, field, csvPath, headers) {
  // The table as last read, used while the database can't be.
  const known = new Map();
  const removed = removals(db, table);
  const csvRows = () => csvStore.readRows(csvPath, headers);
  const insert = async (value, reason) => {
    await db(table).insert({ [field]: value, reason }).onConflict(field).ignore();
    known.set(value, { [field]: value, reason });
  };
  // Processes share the file, so it's changed under its lock: a row one of them dropped can't be
  // written back by another.
  const dropCsv = async value => {
    if (!csvRows().some(row => String(row[field]) === value)) return 0;
    return csvStore.updateRows(csvPath, headers, rows => {
      const kept = rows.filter(row => String(row[field]) !== value);
      return { rows: kept, result: rows.length - kept.length };
    });
  };
  return {
    async load() { remember(known, await db(table).select('*'), field); },

    async add(value, reason) {
      if (await initialize()) {
        try {
          if (await db(table).where(field, value).first()) return;
          await insert(value, reason);
          require('./telemetryHook').addRuntimeExemption();
          return;
        } catch (err) {
          database.failed();
        }
      }

      database.later({ key: `${table}:${value}`, table, value, reason: String(reason) });
      if (known.has(value)) return;
      const added = await csvStore.updateRows(csvPath, headers, rows => {
        if (rows.some(row => String(row[field]) === value)) return { rows, result: false };
        rows.push({ id: csvStore.nextId(rows), [field]: value, reason, created_at: new Date().toISOString() });
        return { rows, result: true };
      });
      if (added) require('./telemetryHook').addRuntimeExemption();
    },

    async remove(value) {
      let deleted = null;
      if (await initialize()) {
        try {
          await removed.record([value]);
          deleted = await db(table).where(field, value).del();
        } catch (err) {
          database.failed();
        }
      }

      const seen = known.delete(value);
      if (deleted === null) database.later({ key: `${table}:${value}`, table, value });
      // Also when the database has it: a row left in the file would apply in the next outage.
      const dropped = await dropRows(deleted !== null, csvPath, () => dropCsv(value));
      return deleted ?? (dropped || Number(seen));
    },

    async list() {
      if (await initialize()) {
        try {
          const rows = await db(table).select('*').orderBy('created_at', 'desc');
          remember(known, rows, field);
          return rows;
        } catch (err) {
          database.failed();
        }
      }

      return withKnown(csvRows(), known, field).sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)));
    },

    /** Whether the database has a value, remembered for when it can't be read. */
    async lookUp(value) {
      const row = await db(table).where(field, value).first();
      if (row) known.set(value, row); else known.delete(value);
      return !!row;
    },

    has: value => known.has(value) || csvRows().some(row => String(row[field]) === value),

    async apply({ value, reason, at }) {
      if (reason !== undefined) {
        if (!(await removed.since([value]))(value, at)) await insert(value, reason);
        // Stored: a row that can't be dropped now goes when the exemption is removed.
        dropCsv(value).catch(() => {});
        return;
      }
      await removed.record([value], at);
      const found = await db(table).where(field, value).first();
      if (found && madeAfter(found, at)) return;
      await db(table).where(field, value).del();
      known.delete(value);
    },

    forget({ key, table: changed, value, reason, at }) {
      if (reason !== undefined || (key !== '*' && changed !== table)) return;
      for (const name of key === '*' ? [...known.keys()] : [value]) if (known.has(name) && !madeAfter(known.get(name), at)) known.delete(name);
    },

    /** Removes the table's rows, or with a time in ms, those made up to then. */
    async clearTable(at = Infinity) {
      await removed.record(['*'], at === Infinity ? Date.now() : at);
      const values = (await db(table).select('*')).filter(row => !madeAfter(row, at)).map(row => row[field]);
      let deleted = 0;
      for (let i = 0; i < values.length; i += 500) deleted += await db(table).whereIn(field, values.slice(i, i + 500)).del();
      values.forEach(value => known.delete(String(value)));
      return deleted;
    },

    async clearCsv(stored) {
      if (!stored) known.clear();
      await dropRows(stored, csvPath, () => (stored && !csvRows().length ? 0 : csvStore.updateRows(csvPath, headers, () => ({ rows: [] }))));
    }
  };
}

const ips = exemptionList('ip_exemptions', 'ip_address', ipCsvPath, ipHeaders);
const paths = exemptionList('path_exemptions', 'path_prefix', pathCsvPath, pathHeaders);

module.exports = {
  underPrefix,
  async initialize() {
    await initialize();
  },

  async addIp(ip, reason = 'manual') {
    const normalized = String(ip || '').trim();
    if (normalized) await ips.add(normalized, reason);
  },

  async removeIp(ip) {
    return ips.remove(String(ip || '').trim());
  },

  async listIps() {
    return ips.list();
  },

  async isIpExempt(ip) {
    const normalized = String(ip || '').trim();
    if (await initialize()) {
      try {
        return await ips.lookUp(normalized);
      } catch (err) {
        database.failed();
      }
    }

    return ips.has(normalized);
  },

  async addPath(pathPrefix, reason = 'manual') {
    const normalized = String(pathPrefix || '').trim();
    if (normalized) await paths.add(normalized, reason);
  },

  async removePath(pathPrefix) {
    return paths.remove(String(pathPrefix || '').trim());
  },

  async listPaths() {
    return paths.list();
  },

  async isPathExempt(pathValue) {
    const normalizedPath = String(pathValue || '').toLowerCase();
    const rows = await paths.list();
    return rows.some(row => underPrefix(normalizedPath, String(row.path_prefix || '').toLowerCase()));
  },

  async clear() {
    let deleted = null;
    if (await initialize()) {
      try {
        deleted = await ips.clearTable() + await paths.clearTable();
      } catch (err) {
        database.failed();
      }
    }
    if (deleted === null) database.later({ key: '*' });
    for (const list of [ips, paths]) await list.clearCsv(deleted !== null);
    return deleted ?? -1; // Unknown count for CSV
  }
};
