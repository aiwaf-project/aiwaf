const path = require('path');
const db = require('../utils/db');
const csvStore = require('./csvStore');
const { dropRows, ensureTable, link, removals, madeAfter, withKnown, remember } = require('./dbTables');

const headers = ['id', 'country_code', 'reason', 'created_at'];
const csvPath = process.env.AIWAF_GEO_BLOCKED_COUNTRIES_CSV_PATH || path.join('logs', 'storage', 'geo_blocked_countries.csv');

function normalizeCountry(value) {
  return String(value || '').trim().toUpperCase();
}

// The table as last read, used while the database can't be.
const known = new Map();
const removed = removals(db, 'geo_blocked_countries');

const database = link(async () => {
  await ensureTable(db, 'geo_blocked_countries', table => {
    table.increments('id').primary();
    table.string('country_code', 2).notNullable().unique();
    table.string('reason').defaultTo('manual');
    table.timestamp('created_at').defaultTo(db.fn.now());
  });
  remember(known, await db('geo_blocked_countries').select('*'), 'country_code');
}, {
  csvPath,
  // Changes made during an outage: a country added with a reason, or removed.
  async apply(changes) { for (const change of changes) await applyChange(change); },
  forget({ key, reason, at }) {
    if (reason === undefined && known.has(key) && !madeAfter(known.get(key), at)) known.delete(key);
  }
});

async function applyChange({ key, reason, at }) {
  if (reason !== undefined) {
    if (!(await removed.since([key]))(key, at)) await insertCountry(key, reason);
    // Stored: a row that can't be dropped now goes when the country is removed.
    dropCsv(key).catch(() => {});
    return;
  }
  await removed.record([key], at);
  const found = await db('geo_blocked_countries').where('country_code', key).first();
  if (found && madeAfter(found, at)) return;
  await db('geo_blocked_countries').where('country_code', key).del();
  known.delete(key);
}

async function initialize() {
  return database.ready();
}

function rows() {
  return csvStore.readRows(csvPath, headers);
}

async function insertCountry(country_code, reason) {
  await db('geo_blocked_countries').insert({ country_code, reason }).onConflict('country_code').ignore();
  known.set(country_code, { country_code, reason });
}

// Processes share the file, so it's changed under its lock: a row one of them dropped can't be
// written back by another.
async function dropCsv(code) {
  if (!rows().some(row => String(row.country_code) === code)) return 0;
  return csvStore.updateRows(csvPath, headers, current => {
    const kept = current.filter(row => String(row.country_code) !== code);
    return { rows: kept, result: current.length - kept.length };
  });
}

module.exports = {
  async initialize() {
    await initialize();
  },

  async addBlockedCountry(countryCode, reason = 'manual') {
    const normalized = normalizeCountry(countryCode);
    if (!normalized) return;

    if (await initialize()) {
      try {
        await insertCountry(normalized, reason);
        return;
      } catch (err) {
        database.failed();
      }
    }

    database.later({ key: normalized, reason: String(reason) });
    await csvStore.updateRows(csvPath, headers, current => {
      if (!current.some(row => String(row.country_code) === normalized)) {
        current.push({ id: csvStore.nextId(current), country_code: normalized, reason, created_at: new Date().toISOString() });
      }
      return { rows: current };
    });
  },

  async removeBlockedCountry(countryCode) {
    const normalized = normalizeCountry(countryCode);

    let deleted = null;
    if (await initialize()) {
      try {
        await removed.record([normalized]);
        deleted = await db('geo_blocked_countries').where('country_code', normalized).del();
      } catch (err) {
        database.failed();
      }
    }

    const seen = known.delete(normalized);
    if (deleted === null) database.later({ key: normalized });
    // Also when the database has it: a row left in the file would apply in the next outage.
    const dropped = await dropRows(deleted !== null, csvPath, () => dropCsv(normalized));
    return deleted ?? (dropped || Number(seen));
  },

  async listBlockedCountries() {
    if (await initialize()) {
      try {
        const listed = await db('geo_blocked_countries').select('*').orderBy('country_code', 'asc');
        remember(known, listed, 'country_code');
        return listed;
      } catch (err) {
        database.failed();
      }
    }

    return withKnown(rows(), known, 'country_code').sort((a, b) => String(a.country_code).localeCompare(String(b.country_code)));
  },

  async isBlockedCountry(countryCode) {
    const normalized = normalizeCountry(countryCode);
    if (await initialize()) {
      try {
        const row = await db('geo_blocked_countries').where('country_code', normalized).first();
        if (row) known.set(normalized, row); else known.delete(normalized);
        return !!row;
      } catch (err) {
        database.failed();
      }
    }

    return known.has(normalized) || rows().some(row => String(row.country_code) === normalized);
  }
};
