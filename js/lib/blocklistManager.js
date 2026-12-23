const path = require('path');
const db = require('../utils/db');
const csvStore = require('./csvStore');
const { dropRows, ensureTable, link, removals, withKnown } = require('./dbTables');
const {
  FIRST_BLOCK_SECONDS,
  evaluateReputation,
  formatBlockReason,
  normalizeReason
} = require('./reputation');

const headers = [
  'id', 'ip_address', 'reason', 'reputation_reason', 'reasons', 'score', 'offenses',
  'blocked_at', 'expires_at', 'duration', 'permanent', 'extended_request_info'
];
const csvPath = process.env.AIWAF_BLOCKED_IPS_CSV_PATH || path.join('logs', 'storage', 'blocked_ips.csv');

const schemaColumns = {
  reputation_reason: table => table.string('reputation_reason').defaultTo(''),
  reasons: table => table.text('reasons').defaultTo('[]'),
  score: table => table.integer('score').defaultTo(0),
  offenses: table => table.integer('offenses').defaultTo(0),
  expires_at: table => table.float('expires_at').nullable(),
  duration: table => table.integer('duration').nullable(),
  permanent: table => table.boolean('permanent').defaultTo(false),
  extended_request_info: table => table.text('extended_request_info').defaultTo('{}')
};

function parseJson(value, fallback) {
  if (value && typeof value === 'object') return value;
  try { return value ? JSON.parse(value) : fallback; } catch (err) { return fallback; }
}

function toTimestamp(value) {
  if (value === null || value === undefined || value === '') return null;
  const numeric = Number(value);
  if (Number.isFinite(numeric)) return numeric;
  const parsed = new Date(value).getTime();
  return Number.isFinite(parsed) ? parsed / 1000 : null;
}

// Imported from the earlier list format; "legacy_blacklist" is what versions before 1.3.4 wrote.
const LEGACY_REASONS = new Set(['legacy_blocklist', 'legacy_blacklist']);

function normalizeRow(row = {}) {
  const reason = normalizeReason(row.reason || 'legacy block');
  const legacy = !row.reputation_reason;
  return {
    ...row,
    ip_address: String(row.ip_address || row.ip || '').trim(),
    reason,
    reputation_reason: row.reputation_reason || (legacy ? 'legacy_blocklist' : ''),
    reasons: parseJson(row.reasons, legacy ? ['legacy_blocklist', reason] : [reason]),
    score: Number(row.score || (legacy ? 100 : 0)),
    offenses: Number(row.offenses || (legacy ? 1 : 0)),
    blocked_at: toTimestamp(row.blocked_at) || Date.now() / 1000,
    expires_at: toTimestamp(row.expires_at),
    duration: row.duration === '' || row.duration === null || row.duration === undefined ? null : Number(row.duration),
    permanent: row.permanent === true || row.permanent === 1 || String(row.permanent) === '1' || String(row.permanent).toLowerCase() === 'true' || legacy,
    extended_request_info: parseJson(row.extended_request_info, {})
  };
}

function serializeRow(row) {
  return {
    ...row,
    reasons: JSON.stringify(row.reasons || []),
    extended_request_info: JSON.stringify(row.extended_request_info || {}),
    permanent: row.permanent ? 1 : 0
  };
}

function isActive(row, now = Date.now() / 1000) {
  return !!row && (row.permanent || !row.expires_at || Number(row.expires_at) > now);
}

async function ensureDbColumns() {
  if (typeof db.schema.hasColumn !== 'function' || typeof db.schema.table !== 'function') return;
  for (const [name, addColumn] of Object.entries(schemaColumns)) {
    if (!await db.schema.hasColumn('blocked_ips', name)) {
      await db.schema.table('blocked_ips', addColumn);
    }
  }
}

// The database's active blocks as this process last saw them, so a database that can't be read for a
// while doesn't let them through. Bounded: past MAX_KNOWN the oldest are dropped.
const MAX_KNOWN = 10000;
const known = new Map();
const removed = removals(db, 'blocked_ips');

function know(row) {
  known.delete(row.ip_address);
  if (!isActive(row)) return;
  if (known.size >= MAX_KNOWN) known.delete(known.keys().next().value);
  known.set(row.ip_address, row);
}

let loadedAt = 0;

const database = link(async working => {
  const created = await ensureTable(db, 'blocked_ips', table => {
    table.increments('id').primary();
    table.string('ip_address').unique().notNullable();
    table.string('reason').defaultTo('WAF blocked');
    table.timestamp('blocked_at').defaultTo(db.fn.now());
    Object.values(schemaColumns).forEach(addColumn => addColumn(table));
  });
  if (!created) await ensureDbColumns();
  const since = loadedAt;
  loadedAt = Date.now() / 1000;
  if (working) {
    // Every row would hold up requests for a moment on a long blocklist; those looked up are current.
    (await db('blocked_ips').where('blocked_at', '>=', since - 60).limit(MAX_KNOWN)).forEach(row => know(normalizeRow(row)));
    return;
  }
  // Expired rows are left out, or they could take the place of older blocks that still hold. Rows
  // without a reputation_reason are from the earlier format, and permanent.
  const rows = created ? [] : await db('blocked_ips').select('*').where(query => query
    .where('permanent', true).orWhereNull('expires_at').orWhere('expires_at', 0)
    .orWhere('expires_at', '>', Date.now() / 1000).orWhereNull('reputation_reason').orWhere('reputation_reason', ''))
    .orderBy('blocked_at', 'desc').limit(MAX_KNOWN);
  known.clear();
  rows.reverse().forEach(row => know(normalizeRow(row)));
}, { csvPath, apply: applyChanges, applied: leaveCsv, forget });

async function initialize() {
  return database.ready();
}

function csvRows() {
  return csvStore.readRows(csvPath, headers).map(normalizeRow);
}

let table = { stamp: null, rows: new Map() };

// The row of one address, unparsed. The file is read again only when it has changed, so a lookup
// doesn't slow down as the blocklist grows.
function csvRow(ip) {
  const stamp = csvStore.fileStamp(csvPath);
  if (stamp === null) return null;
  if (stamp !== table.stamp) {
    const rows = new Map();
    for (const row of csvStore.readRows(csvPath, headers)) {
      const key = String(row.ip_address || '').trim();
      if (!rows.has(key)) rows.set(key, row);
    }
    table = { stamp, rows };
  }
  const row = table.rows.get(ip);
  return row ? normalizeRow(row) : null;
}

async function rawRow(ip) {
  const normalizedIp = String(ip || '').trim();
  if (await initialize()) {
    try {
      const found = await db('blocked_ips').where('ip_address', normalizedIp).first();
      const row = found ? normalizeRow(found) : null;
      if (row) know(row); else known.delete(normalizedIp);
      return row;
    } catch (err) {
      database.failed();
    }
  }
  const saved = csvRow(normalizedIp);
  const seen = known.get(normalizedIp);
  return seen && (!saved || seen.blocked_at > saved.blocked_at) ? seen : saved;
}

async function insertRows(rows) {
  const payloads = rows.map(row => {
    // Only the table's columns: an imported row can have others.
    const stored = serializeRow(row);
    return Object.fromEntries(headers.filter(name => name !== 'id' && stored[name] !== undefined).map(name => [name, stored[name]]));
  });
  await db('blocked_ips').insert(payloads).onConflict('ip_address').merge();
  rows.forEach(know);
}

async function without(ip) {
  if (!csvRow(ip)) return false;
  return csvStore.updateRows(csvPath, headers, current => {
    const rows = current.map(normalizeRow);
    const filtered = rows.filter(row => row.ip_address !== ip);
    return { rows: filtered.map(serializeRow), result: filtered.length !== rows.length };
  });
}

const older = (row, at) => !(toTimestamp(row.blocked_at) > at / 1000);

function forget({ key, row, at }) {
  if (row) return;
  for (const ip of key === '*' ? [...known.keys()] : [key]) if (known.has(ip) && older(known.get(ip), at)) known.delete(ip);
}

// Stores changes made during an outage: { ip, row } for a block, { ip } for an unblock, and
// { key: '*' } for a clear, which comes first. replace marks a block meant to replace a permanent
// one. What another process did there later stays, as does a
// permanent block. Read and written in batches: until it's done, other workers miss these blocks.
async function applyChanges(changes) {
  const remove = async ips => {
    for (let i = 0; i < ips.length; i += 500) await db('blocked_ips').whereIn('ip_address', ips.slice(i, i + 500)).del();
    ips.forEach(ip => known.delete(ip));
  };
  const clear = changes.find(change => change.key === '*');
  if (clear) {
    await removed.record(['*'], clear.at);
    const rows = await db('blocked_ips').select('ip_address', 'blocked_at');
    await remove(rows.filter(found => older(found, clear.at)).map(found => found.ip_address));
  }
  const found = new Map((await db('blocked_ips').whereIn('ip_address', changes.map(change => change.ip || '')))
    .map(row => [row.ip_address, row]));
  const removedSince = await removed.since(changes.map(change => change.key));
  const gone = [];
  const saved = [];
  for (const { ip, row, at, replace } of changes.filter(change => change.ip)) {
    const stored = found.get(ip) && normalizeRow(found.get(ip));
    if (!row) {
      await removed.record([ip], at);
      if (!stored || older(found.get(ip), at)) gone.push(ip);
      continue;
    }
    if (removedSince(ip, at)) continue;
    const block = normalizeRow({ ...row, ip_address: ip });
    const keep = stored && (stored.blocked_at > block.blocked_at || (!replace && stored.permanent && isActive(stored) && !block.permanent));
    if (keep) know(stored); else saved.push(block);
  }
  await remove(gone);
  if (saved.length) await insertRows(saved);
}

// Blocks now in the database leave the CSV file. Nothing waits for it: the file may be locked.
function leaveCsv(changes) {
  const moved = new Map(changes.filter(change => change.row).map(change => [change.ip, change.at / 1000]));
  if (!moved.size) return;
  csvStore.updateRows(csvPath, headers, current => ({
    rows: current.filter(row => !(normalizeRow(row).blocked_at <= moved.get(String(row.ip_address).trim())))
  })).catch(() => {});
}

async function saveRow(row, replace = false) {
  if (await initialize()) {
    try {
      await insertRows([row]);
      return;
    } catch (err) {
      database.failed();
    }
  }
  database.later({ key: row.ip_address, ip: row.ip_address, row, replace });
  await csvStore.updateRows(csvPath, headers, current => {
    const rows = current.map(normalizeRow);
    const index = rows.findIndex(item => item.ip_address === row.ip_address);
    const stored = { ...row, id: index >= 0 ? rows[index].id : csvStore.nextId(rows) };
    if (index >= 0) rows[index] = stored;
    else rows.push(stored);
    return { rows: rows.map(serializeRow) };
  });
}

module.exports = {
  async isBlocked(ip) {
    const row = await rawRow(ip);
    // An expired snapshot is not authority to delete a concurrent refresh.
    return isActive(row);
  },

  async block(ip, reason = 'WAF blocked', options = {}) {
    const normalizedIp = String(ip || '').trim();
    if (!normalizedIp) return false;
    if (require('./profiles').skipBlocklist(normalizedIp, reason)) return false;
    if (options.checkExemptions !== false) {
      try {
        const exemptionStore = require('./exemptionStore');
        if (await exemptionStore.isIpExempt(normalizedIp)) return false;
      } catch (err) {
        // Storage failures must not disable blocking.
      }
    }
    const now = Number(options.now ?? Date.now() / 1000);
    const existing = await rawRow(normalizedIp);
    const decision = evaluateReputation({ existing: existing || {}, reason, now });
    const explicitDuration = options.duration === undefined ? null : Number(options.duration);
    // An active permanent block stays permanent: a later automatic block only adds to its record.
    const permanent = options.permanent === true || explicitDuration === 0
      || (!!existing?.permanent && isActive(existing));
    const duration = permanent ? null : (explicitDuration || decision.duration || FIRST_BLOCK_SECONDS);
    await saveRow({
      ...(existing || {}),
      ip_address: normalizedIp,
      reason: normalizeReason(reason),
      reputation_reason: formatBlockReason(decision),
      reasons: decision.reasons,
      score: decision.score,
      offenses: decision.offenses,
      blocked_at: now,
      expires_at: permanent ? null : now + duration,
      duration,
      permanent,
      extended_request_info: options.extendedRequestInfo || existing?.extended_request_info || {}
    });
    return true;
  },

  blockTemporary(ip, reason, minutes = 60, extendedRequestInfo = {}) {
    return this.block(ip, reason, { duration: Number(minutes) * 60, extendedRequestInfo });
  },

  blockPermanent(ip, reason, extendedRequestInfo = {}) {
    return this.block(ip, reason, { permanent: true, extendedRequestInfo });
  },

  async unblock(ip) {
    const normalizedIp = String(ip || '').trim();
    let deleted = null;
    if (await initialize()) {
      try {
        await removed.record([normalizedIp]);
        deleted = await db('blocked_ips').where('ip_address', normalizedIp).del();
      } catch (err) {
        database.failed();
      }
    }

    const seen = known.delete(normalizedIp);
    if (deleted === null) database.later({ key: normalizedIp, ip: normalizedIp });
    // Also when the database has it: a row left in the file would apply in the next outage.
    const dropped = await dropRows(deleted !== null, csvPath, () => without(normalizedIp));
    return deleted === null ? dropped || seen : deleted > 0;
  },

  async getBlockedIPs({ activeOnly = true } = {}) {
    let rows;
    const useDb = await initialize();
    if (useDb) {
      try {
        rows = (await db('blocked_ips').select('*').orderBy('blocked_at', 'desc')).map(normalizeRow);
      } catch (err) {
        database.failed();
      }
    }
    rows = rows || withKnown(csvRows(), known, 'ip_address').sort((a, b) => b.blocked_at - a.blocked_at);
    return activeOnly ? rows.filter(row => isActive(row)) : rows;
  },

  async getBlockInfo(ip) {
    return rawRow(ip);
  },

  async cleanupExpired(now = Date.now() / 1000) {
    if (await initialize()) {
      try {
        // Evaluate expiry in the DELETE itself, against the current row.
        return await db('blocked_ips').where('permanent', false)
          .whereNotNull('reputation_reason').whereNot('reputation_reason', '')
          .where('expires_at', '>', 0).where('expires_at', '<=', now).del();
      } catch (err) {
        database.failed();
      }
    }
    return csvStore.updateRows(csvPath, headers, current => {
      const rows = current.map(normalizeRow);
      const active = rows.filter(row => isActive(row, now));
      return { rows: active.map(serializeRow), result: rows.length - active.length };
    });
  },

  async getStatistics() {
    const all = await this.getBlockedIPs({ activeOnly: false });
    const active = all.filter(row => isActive(row));
    const reasonCounts = {};
    active.forEach(row => { reasonCounts[row.reason] = (reasonCounts[row.reason] || 0) + 1; });
    return {
      total: all.length,
      active: active.length,
      expired: all.length - active.length,
      permanent: active.filter(row => row.permanent).length,
      temporary: active.filter(row => !row.permanent).length,
      average_score: active.length ? active.reduce((sum, row) => sum + row.score, 0) / active.length : 0,
      reason_counts: reasonCounts
    };
  },

  async getRecentBlocks(hours = 24) {
    const cutoff = Date.now() / 1000 - Number(hours) * 3600;
    return (await this.getBlockedIPs()).filter(row => row.blocked_at >= cutoff);
  },

  async getTopBlockedReasons(limit = 10) {
    const stats = await this.getStatistics();
    return Object.entries(stats.reason_counts)
      .sort((a, b) => b[1] - a[1])
      .slice(0, Number(limit))
      .map(([reason, count]) => ({ reason, count }));
  },

  async bulkBlock(ips, reason, options = {}) {
    const pairs = await Promise.all((ips || []).map(async ip => [ip, await this.block(ip, reason, options)]));
    return Object.fromEntries(pairs);
  },

  async bulkUnblock(ips) {
    const pairs = await Promise.all((ips || []).map(async ip => [ip, await this.unblock(ip)]));
    return Object.fromEntries(pairs);
  },

  async addToAllowlist(ip, reason = 'Manual allowlist') {
    const exemptionStore = require('./exemptionStore');
    await exemptionStore.addIp(ip, reason);
    await this.unblock(ip);
    return true;
  },

  async removeFromAllowlist(ip) {
    return require('./exemptionStore').removeIp(ip);
  },

  async isAllowlisted(ip) {
    return require('./exemptionStore').isIpExempt(ip);
  },

  async getAllowlist() {
    const exemptionStore = require('./exemptionStore');
    return { ips: await exemptionStore.listIps(), paths: await exemptionStore.listPaths() };
  },

  async migrateLegacy({ duration = null, now = Date.now() / 1000 } = {}) {
    const rows = await this.getBlockedIPs({ activeOnly: false });
    let changed = 0;
    for (const original of rows) {
      if (original.reputation_reason && !LEGACY_REASONS.has(original.reputation_reason)) continue;
      const row = normalizeRow(original);
      row.reputation_reason = duration ? 'legacy_blocklist_converted' : 'legacy_blocklist';
      row.permanent = !duration;
      row.duration = duration || null;
      row.expires_at = duration ? Number(now) + Number(duration) : null;
      await saveRow(row, true);
      changed += 1;
    }
    return { total: rows.length, changed };
  },

  async exportRecords() {
    return this.getBlockedIPs({ activeOnly: false });
  },

  async importRecords(rows = []) {
    let imported = 0;
    for (const raw of rows) {
      const row = normalizeRow(raw);
      if (!row.ip_address) continue;
      await saveRow(row);
      imported += 1;
    }
    return imported;
  },

  async clear() {
    let deleted = null;
    if (await initialize()) {
      try {
        await removed.record(['*']);
        deleted = await db('blocked_ips').del();
      } catch (err) {
        database.failed();
      }
    }

    known.clear();
    if (deleted === null) database.later({ key: '*' });
    const dropped = await dropRows(deleted !== null, csvPath, () => (deleted !== null && !csvRows().length ? 0
      : csvStore.updateRows(csvPath, headers, rows => ({ rows: [], result: rows.length }))));
    return deleted ?? dropped;
  },

  async initialize() {
    return initialize();
  }
};

// Compatibility method aliases; new applications should use allowlist names.
module.exports.addToWhitelist = module.exports.addToAllowlist;
module.exports.removeFromWhitelist = module.exports.removeFromAllowlist;
module.exports.isWhitelisted = module.exports.isAllowlisted;
module.exports.getWhitelist = module.exports.getAllowlist;
