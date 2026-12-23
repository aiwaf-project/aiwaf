const path = require('path');
const db = require('../utils/db');
const csvStore = require('./csvStore');
const { ensureTable, link, withKnown, remember } = require('./dbTables');

const headers = ['id', 'keyword', 'count', 'updated_at'];
const csvPath = process.env.AIWAF_DYNAMIC_KEYWORDS_CSV_PATH || path.join('logs', 'storage', 'dynamic_keywords.csv');

// The keywords as last listed, used while the database can't be read.
const known = new Map();

const database = link(async () => {
  await ensureTable(db, 'dynamic_keywords', table => {
    table.increments('id').primary();
    table.string('keyword').notNullable().unique();
    table.integer('count').notNullable().defaultTo(0);
    table.timestamp('updated_at').defaultTo(db.fn.now());
  });
});

async function initialize() {
  return database.ready();
}

function rows() {
  return csvStore.readRows(csvPath, headers);
}

module.exports = {
  async initialize() {
    await initialize();
  },

  async list(limit = 1000) {
    const normalizedLimit = Number(limit) > 0 ? Number(limit) : 1000;
    if (await initialize()) {
      try {
        const listed = await db('dynamic_keywords')
          .select('*')
          .orderBy('count', 'desc')
          .limit(normalizedLimit);
        remember(known, listed, 'keyword');
        return listed;
      } catch (err) {
        database.failed();
      }
    }

    return withKnown(rows(), known, 'keyword')
      .map(row => ({ ...row, count: Number(row.count || 0) }))
      .sort((a, b) => b.count - a.count)
      .slice(0, normalizedLimit);
  },

  async increment(keyword) {
    const normalized = String(keyword || '').toLowerCase();
    if (!normalized) return;

    if (await initialize()) {
      try {
        const existing = await db('dynamic_keywords').where('keyword', normalized).first();
        if (existing) {
          await db('dynamic_keywords')
            .where('keyword', normalized)
            .update({ count: existing.count + 1, updated_at: db.fn.now() });
        } else {
          await db('dynamic_keywords').insert({ keyword: normalized, count: 1 });
        }
        return;
      } catch (err) {
        database.failed();
      }
    }

    const current = rows();
    const match = current.find(row => String(row.keyword) === normalized);
    if (match) {
      match.count = Number(match.count || 0) + 1;
      match.updated_at = new Date().toISOString();
    } else {
      current.push({
        id: csvStore.nextId(current),
        keyword: normalized,
        count: 1,
        updated_at: new Date().toISOString()
      });
    }
    csvStore.writeRows(csvPath, headers, current);
  },

  async add(keyword, count = 1) {
    const normalized = String(keyword || '').toLowerCase();
    if (!normalized) return;

    const normalizedCount = Number(count) > 0 ? Number(count) : 1;

    if (await initialize()) {
      try {
        const existing = await db('dynamic_keywords').where('keyword', normalized).first();
        if (existing) {
          await db('dynamic_keywords')
            .where('keyword', normalized)
            .update({ count: normalizedCount, updated_at: db.fn.now() });
        } else {
          await db('dynamic_keywords').insert({ keyword: normalized, count: normalizedCount });
        }
        return;
      } catch (err) {
        database.failed();
      }
    }

    const current = rows();
    const match = current.find(row => String(row.keyword) === normalized);
    if (match) {
      match.count = normalizedCount;
      match.updated_at = new Date().toISOString();
    } else {
      current.push({
        id: csvStore.nextId(current),
        keyword: normalized,
        count: normalizedCount,
        updated_at: new Date().toISOString()
      });
    }
    csvStore.writeRows(csvPath, headers, current);
  },

  async remove(keyword) {
    const normalized = String(keyword || '').toLowerCase();
    if (!normalized) return;

    known.delete(normalized);
    if (await initialize()) {
      try {
        await db('dynamic_keywords').where('keyword', normalized).del();
        return;
      } catch (err) {
        database.failed();
      }
    }

    const current = rows().filter(row => String(row.keyword) !== normalized);
    csvStore.writeRows(csvPath, headers, current);
  },

  async clear() {
    known.clear();
    if (await initialize()) {
      try {
        return await db('dynamic_keywords').del();
      } catch (err) {
        database.failed();
      }
    }

    const current = rows();
    csvStore.writeRows(csvPath, headers, []);
    return current.length;
  }
};
