'use strict';

// SQL injection checks. The check runs in aiwaf-wasm (sql_inspect), which walks the query and
// body, decodes values, parses JSON, applies the size limits and runs the SQL tokenizer.
// Findings never include request values.
const zlib = require('zlib');
const wasmChecks = require('./wasmChecks');
const { jsonRecords, peekBody, isMultipart, watchFields, wholeForm, fromBoundary, asText, refuseLate, unreadableCharset, readBody, looksStructured, encodingOf, inflateStart, INFLATED, isText, zlibHeader } = require('./bodyPeek');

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

// A raw body in the encoding it was sent in, decoded to at most maxBytes + 1 bytes, so the check
// refuses a larger one. Null for one that can't be read. file says that it isn't JSON, a form or XML,
// and that a body parser, which has most likely decoded it, read it first: when it only looks
// compressed, as text that starts with x^ does, it's checked as it is.
function decoded(body, encoding, maxBytes, file) {
  const name = String(encoding || 'identity').trim().toLowerCase();
  if (['', 'identity'].includes(name)) return body;
  const limit = { maxOutputLength: maxBytes + 1 };
  try {
    if (name === 'br') return zlib.brotliDecompressSync(body, limit);
    if (!['gzip', 'x-gzip', 'deflate'].includes(name)) return null;
    // Decoded by Node, as the application does, and faster than in WebAssembly.
    if (body[0] === 0x1f && body[1] === 0x8b) return zlib.gunzipSync(body, limit);
    if (zlibHeader(body)) return zlib.inflateSync(body, limit);
  } catch (error) {
    if (name === 'br' || error.code === 'ERR_BUFFER_TOO_LARGE') return null;
    return file || (isText(body) && holdsNothing(body)) ? body : null;
  }
  return !file && name === 'deflate' && headerless(body, limit) ? null : body;
}

// True when nothing comes out of what looks like zlib data before it fails: it's text, as in hb=1.
function holdsNothing(body) {
  // Deflate's own tables take at most about 300 bytes before the first character.
  for (let end = 3; end <= Math.min(body.length, 600); end += 1) {
    try {
      if (zlib.inflateSync(body.subarray(0, end), { finishFlush: zlib.constants.Z_SYNC_FLUSH }).length) return false;
    } catch (_) {
      return true;
    }
  }
  return body.length <= 600;
}

// True for deflate data without its header, which some applications read, also without its end when
// it holds a form or text. Any other body without a header isn't compressed, whatever the request
// says, and is checked as it is.
function headerless(body, limit) {
  try {
    zlib.inflateRawSync(body, limit);
    return true;
  } catch (error) {
    if (error.code !== 'Z_BUF_ERROR') return error.code === 'ERR_BUFFER_TOO_LARGE';
    return !isText(body) && holdsText(body, limit);
  }
}

// What comes out of ordinary bytes read as deflate data seldom has a field, starts as JSON or XML does,
// or is readable text.
function holdsText(body, limit) {
  try {
    const out = zlib.inflateRawSync(body, { ...limit, finishFlush: zlib.constants.Z_SYNC_FLUSH });
    // eslint-disable-next-line no-control-regex
    return out.includes('=') || looksStructured(out, limit.maxOutputLength) || /^[\s\x00\xef\xbb\xbf\xff\xfe]*"/.test(out.toString('latin1')) || (out.length >= 4 && isText(out) && !/[\x00-\x08\x0b\x0e-\x1f\x7f]/.test(out.toString('latin1')));
  } catch (error) {
    return error.code === 'ERR_BUFFER_TOO_LARGE';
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
    || jsonRecords(media) || media.endsWith('+json') || media.endsWith('+xml');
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
  if (!declared) return;
  const prefix = await peekBody(req, maxBytes);
  req[UPLOAD] = sniffedType(req) && encodingOf(req) !== 'identity' ? await inflateStart(req, prefix, maxBytes) : prefix;
}

function createInspector(options = {}) {
  const mode = String(options.AIWAF_SQL_INJECTION_MODE ?? process.env.AIWAF_SQL_INJECTION_MODE ?? 'block').toLowerCase();
  if (!['block', 'monitor', 'off'].includes(mode)) throw new Error('Invalid AIWAF_SQL_INJECTION_MODE');
  const maxBytes = Number(options.AIWAF_PAYLOAD_MAX_BYTES ?? process.env.AIWAF_PAYLOAD_MAX_BYTES ?? 65536);
  if (!Number.isInteger(maxBytes) || maxBytes < 1 || maxBytes > 1048576) throw new Error('AIWAF_PAYLOAD_MAX_BYTES must be 1..1048576');
  /** Checks a request. Await wasmChecks.load(), and inspect.prepare(req), before the call. */
  // read asks for the body with this check off too, for the route checks, which skip multipart forms.
  inspect.prepare = (req, read = false) => (mode !== 'off' || (read && !isMultipart(req)) ? peekUpload(req, maxBytes) : Promise.resolve());
  /** A body that no parser has read yet, as the application will read it, or undefined. */
  inspect.unparsed = req => {
    const peeked = req.body === undefined ? req[UPLOAD] : undefined;
    if (!peeked?.length || peeked.length > maxBytes || isMultipart(req) || unreadableCharset(req)
      || (sniffedType(req) && !looksStructured(peeked, maxBytes))) return undefined;
    const body = req[INFLATED] ? peeked : decoded(peeked, req.headers?.['content-encoding'], maxBytes);
    const views = body && body.length <= maxBytes ? readBody(req, body) : null;
    return views?.[1] ?? views?.[0];
  };
  inspect.maxBytes = maxBytes;
  return inspect;
  function inspect(req, res = req.res) {
    if (mode === 'off') return null;
    const wasm = wasmChecks.get();
    // Raw Node requests have only a URL. Frameworks may also have parsed the query.
    const raw = String(req.originalUrl || req.url || '').split('?').slice(1).join('?');
    let peeked = req.body === undefined ? req[UPLOAD] : undefined;
    let body;
    if ((peeked?.length || (req.body instanceof Uint8Array && req.body.length)) && unreadableCharset(req)) {
      return { rule: 'payload_inspection_limit', status: 413, mode };
    }
    // A compressed form is checked as the whole form it holds.
    const form = !!peeked?.length && isMultipart(req) && encodingOf(req) !== 'identity';
    if (form) {
      peeked = peeked.length > maxBytes ? null : decoded(peeked, encodingOf(req), maxBytes);
      if (!peeked || peeked.length > maxBytes) return { rule: 'payload_inspection_limit', status: 413, mode };
    }
    if (!peeked) {
      body = bodyBytes(req.body);
      // A form left raw, as by express.raw().
      if (body?.length && isMultipart(req) && (typeof req.body === 'string' || req.body instanceof Uint8Array)) {
        const malformed = wholeForm(req, Buffer.from(body), maxBytes);
        if (malformed) return { ...malformed, mode, source: 'payload' };
        body = fromBoundary(req, Buffer.from(body));
      }
    } else if (isMultipart(req)) {
      // A large upload is checked by its start here; its later text fields as the app reads them.
      body = peeked.subarray(0, Math.max(0, maxBytes - Buffer.byteLength(raw)));
      if (!req[WATCHED]) {
        req[WATCHED] = true;
        const early = form || peeked.length <= body.length ? wholeForm(req, peeked, maxBytes) : watchFields(req, peeked, maxBytes, null, late => {
          if (mode === 'monitor') {
            console.warn({ event: 'aiwaf.payload', rule: late.rule, mode });
            return false;
          }
          refuseLate(res, late);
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
    if (body !== null && body.length && unparsed && !form && !(peeked && req[INFLATED])) body = decoded(body, req.headers?.['content-encoding'], maxBytes, !peeked && !inspectableType(req));
    if (body === null) return { rule: 'payload_inspection_limit', status: 413, mode };
    if (body.length && unparsed && !isMultipart(req) && typeof req.body !== 'string') {
      // Before the engine copies it: WebAssembly memory never shrinks.
      if (body.length > maxBytes) return { rule: 'payload_inspection_limit', status: 413, mode, source: 'payload' };
      const views = readBody(req, body);
      if (!views) return { rule: 'payload_inspection_limit', status: 413, mode };
      body = views[0];
      // Read as UTF-8, one of its bytes takes up to three, and JSON is counted twice. The limit is
      // for the body as sent.
      if (views.length > 1 && body.length <= maxBytes) body = EMPTY;
      for (const view of body.length ? [] : views) {
        const hit = JSON.parse(wasm.sql_inspect(EMPTY, asText(view), maxBytes * 6 + 1));
        if (hit) return { rule: hit.rule, status: hit.status, mode, source: 'payload' };
      }
    }
    if (!isMultipart(req)) body = asText(body);
    // Where the finding came from, so the route's saved inputs can review it.
    let source = 'payload';
    // One byte over the budget is refused as the whole body is, without copying it all to the engine.
    let found = JSON.parse(wasm.sql_inspect(Buffer.from(raw), body.subarray(0, maxBytes + 1), maxBytes));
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
