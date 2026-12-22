'use strict';

// SQL injection checks. The check runs in aiwaf-wasm (sql_inspect), which walks the query and
// body, decodes values, parses JSON, applies the size limits and runs the SQL tokenizer.
// Findings never include request values.
const zlib = require('zlib');
const wasmChecks = require('./wasmChecks');
const { peekBody, isMultipart, watchFields, wholeForm, fromBoundary, asText, refuseLate, unreadableCharset, looksStructured } = require('./bodyPeek');

// The start of a body (all of one that fits the budget), read by peekUpload before a body parser has run.
const UPLOAD = Symbol('aiwaf.upload-prefix');

const EMPTY = new Uint8Array(0);
// Set once a multipart body's later parts are watched (see watchFields).
const WATCHED = Symbol('aiwaf.upload-watched');

// Returns body bytes, or null when the body can't be serialized, such as one that contains itself.
function bodyBytes(body) {
  if (body === undefined || body === null) return EMPTY;
  if (Buffer.isBuffer(body) || body instanceof Uint8Array) return body;
  if (typeof body === 'string') return Buffer.from(body);
  // Frameworks may expose an unparsed upload stream; never read or consume it.
  if (typeof body.pipe === 'function') return EMPTY;
  try {
    return Buffer.from(JSON.stringify(body) ?? '');
  } catch (_) {
    return null;
  }
}

// Every header is passed on. aiwaf-wasm decides which to check: cookies, the Referer and any
// other header except those holding credentials, framing or browser-set values.
function headerPairs(headers) {
  if (!headers || typeof headers !== 'object') return [];
  const found = [];
  for (const [name, value] of Object.entries(headers)) {
    if (value === undefined || value === null) continue;
    for (const item of Array.isArray(value) ? value : [value]) {
      found.push([String(name), String(item)]);
      // One past what aiwaf-wasm checks, so it refuses a request with too many, not skips them.
      if (found.length > 256) return found;
    }
  }
  return found;
}

// A raw body in the encoding it was sent in. aiwaf-wasm reads gzip and deflate itself; br is
// decoded here, to at most maxBytes + 1 bytes, so the check refuses a larger one. Null for an
// encoding that can't be read.
function decoded(body, encoding, maxBytes) {
  const name = String(encoding || 'identity').trim().toLowerCase();
  if (['', 'identity', 'gzip', 'x-gzip', 'deflate'].includes(name)) return body;
  if (name !== 'br') return null;
  try {
    return zlib.brotliDecompressSync(body, { maxOutputLength: maxBytes + 1 });
  } catch (_) {
    return null;
  }
}

// The types whose bodies are checked, as in Python and native mode; a POST, PUT, PATCH or DELETE
// body of another or no type is checked too when it starts with {, [ or < (many apps decode JSON
// whatever the header says). Other bodies, such as binary uploads, pass unread.
const SNIFFED_METHODS = new Set(['POST', 'PUT', 'PATCH', 'DELETE']);
function mediaType(req) {
  return String(req.headers?.['content-type'] || '').split(';', 1)[0].trim().toLowerCase();
}
function inspectableType(req) {
  const media = mediaType(req);
  return ['application/json', 'application/x-www-form-urlencoded', 'application/xml', 'text/xml', 'multipart/form-data'].includes(media)
    || media.endsWith('+json') || media.endsWith('+xml');
}
function sniffedType(req) {
  // Other methods, such as GET or OPTIONS, are read when they declare a body.
  return !inspectableType(req) && (SNIFFED_METHODS.has(String(req.method || '').toUpperCase())
    || Number(req.headers?.['content-length'] || 0) > 0 || !!req.headers?.['transfer-encoding']);
}

/**
 * Reads the start of a body no parser has read yet, then puts it back on the stream, so the
 * inspector checks it before the app's body parser (mounted after AIWAF, or on the route) runs:
 * a multipart form's text fields, file names and file headers, and any other inspected body up
 * to one byte past the budget. A body that was already read is left alone.
 */
async function peekUpload(req, maxBytes) {
  if (req.body !== undefined || req[UPLOAD] || !(inspectableType(req) || sniffedType(req)) || typeof req.read !== 'function'
      || typeof req.unshift !== 'function' || req.readableEnded) return;
  const declared = Number(req.headers?.['content-length'] || 0) > 0 || !!req.headers?.['transfer-encoding'];
  if (declared) req[UPLOAD] = await peekBody(req, maxBytes);
}

function createInspector(options = {}) {
  const mode = String(options.AIWAF_SQL_INJECTION_MODE ?? process.env.AIWAF_SQL_INJECTION_MODE ?? 'block').toLowerCase();
  if (!['block', 'monitor', 'off'].includes(mode)) throw new Error('Invalid AIWAF_SQL_INJECTION_MODE');
  const maxBytes = Number(options.AIWAF_PAYLOAD_MAX_BYTES ?? process.env.AIWAF_PAYLOAD_MAX_BYTES ?? 65536);
  if (!Number.isInteger(maxBytes) || maxBytes < 1 || maxBytes > 1048576) throw new Error('AIWAF_PAYLOAD_MAX_BYTES must be 1..1048576');
  /** Checks a request. Await wasmChecks.load(), and inspect.prepare(req), before the call. */
  inspect.prepare = req => (mode === 'off' ? Promise.resolve() : peekUpload(req, maxBytes));
  inspect.maxBytes = maxBytes;
  return inspect;
  function inspect(req) {
    if (mode === 'off') return null;
    const wasm = wasmChecks.get();
    // Raw Node requests have only a URL. Frameworks may also have parsed the query.
    const raw = String(req.originalUrl || req.url || '').split('?').slice(1).join('?');
    const peeked = req.body === undefined ? req[UPLOAD] : undefined;
    const checkPart = part => JSON.parse(wasm.sql_inspect(EMPTY, part, maxBytes));
    let body;
    if ((peeked?.length || (req.body instanceof Uint8Array && req.body.length)) && unreadableCharset(req)) {
      return { rule: 'payload_inspection_limit', status: 413, mode };
    }
    if (!peeked) {
      body = bodyBytes(req.body);
      // A form left raw, as by express.raw().
      if (body?.length && isMultipart(req) && (typeof req.body === 'string' || req.body instanceof Uint8Array)) {
        const malformed = wholeForm(req, Buffer.from(body), maxBytes, checkPart);
        if (malformed) return { ...malformed, mode, source: 'payload' };
        body = fromBoundary(req, Buffer.from(body));
      }
    } else if (isMultipart(req)) {
      // A large upload is checked by its start here; its later text fields as the app reads them.
      body = peeked.subarray(0, Math.max(0, maxBytes - Buffer.byteLength(raw)));
      if (!req[WATCHED]) {
        req[WATCHED] = true;
        const early = peeked.length <= body.length ? wholeForm(req, peeked, maxBytes, checkPart) : watchFields(req, peeked, maxBytes, checkPart, late => {
          if (mode === 'monitor') {
            console.warn({ event: 'aiwaf.payload', rule: late.rule, mode });
            return false;
          }
          refuseLate(req, late);
          return true;
        });
        if (early) return { rule: early.rule, status: early.status, mode, source: 'payload' };
      }
      body = fromBoundary(req, body);
    } else if (sniffedType(req)) {
      body = looksStructured(peeked, maxBytes) ? peeked : EMPTY;
      if (body.length > maxBytes) return { rule: 'payload_inspection_limit', status: 413, mode };
    } else {
      // Past the budget the rest can't be checked, as when a parser ran first.
      if (peeked.length > maxBytes) return { rule: 'payload_inspection_limit', status: 413, mode };
      body = peeked;
    }
    // Only a raw body is still encoded: a parsed one was decoded by its parser.
    const unparsed = !!peeked || Buffer.isBuffer(req.body) || req.body instanceof Uint8Array || typeof req.body === 'string';
    if (body !== null && body.length && unparsed) body = decoded(body, req.headers?.['content-encoding'], maxBytes);
    if (body === null) return { rule: 'payload_inspection_limit', status: 413, mode };
    if (!isMultipart(req)) body = asText(body);
    // Where the finding came from, so the route's saved inputs can review it.
    let source = 'payload';
    let found = JSON.parse(wasm.sql_inspect(Buffer.from(raw), body, maxBytes));
    if (!found && !raw && req.query && typeof req.query === 'object') {
      const query = bodyBytes(req.query);
      found = query === null
        ? { rule: 'payload_inspection_limit', status: 413 }
        : JSON.parse(wasm.sql_inspect(EMPTY, query, maxBytes));
    }
    if (!found) {
      source = 'headers';
      found = JSON.parse(wasm.sql_inspect_headers(JSON.stringify(headerPairs(req.headers)), maxBytes));
    }
    // The URL path, one segment at a time, as in /post/1 OR 1=1.
    const path = String(req.originalUrl || req.url || '').split('?')[0];
    if (!found && path) {
      source = 'path';
      found = JSON.parse(wasm.sql_inspect_path(path, maxBytes));
    }
    return found ? { rule: found.rule, status: found.status, mode, source } : null;
  }
}

module.exports = { createInspector, bodyBytes, peekUpload };
