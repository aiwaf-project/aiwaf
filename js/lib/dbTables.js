'use strict';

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

/** Runs start once. Callers that arrive while it runs wait for the same run; a failed one is tried again. */
function once(start) {
  let running = null;
  return () => (running ||= start().catch(error => { running = null; throw error; }));
}

module.exports = { ensureTable, once };
