'use strict';
const zlib = require('zlib');
const wasmChecks = require('./wasmChecks');

// Reading the start of a request body without consuming it, for checks that run before the
// application's body parser.

function isMultipart(req) {
  return String(req.headers?.['content-type'] || '').split(';', 1)[0].trim().toLowerCase() === 'multipart/form-data';
}

// Reads at most limit + 1 bytes of the body, then puts them back on the stream, so body
// parsers after this adapter still read the whole body. Python's adapters do the same.
function peekBody(req, limit) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    const expected = Number(req.headers?.['content-length']) || null;
    const finish = () => {
      req.removeListener('readable', onReadable);
      req.removeListener('error', onError);
      const prefix = Buffer.concat(chunks);
      if (prefix.length) req.unshift(prefix);
      resolve(prefix);
    };
    const onError = error => { req.removeListener('readable', onReadable); reject(error); };
    function onReadable() {
      let chunk;
      // Everything buffered is taken, so what follows arrives through req.push (see watchFields).
      while ((chunk = req.read()) !== null) {
        chunks.push(chunk);
        size += chunk.length;
      }
      // Past the limit, or the whole body is buffered: put it back before the stream emits 'end'.
      if (size > limit || size === expected || req._readableState?.ended) finish();
    }
    req.on('error', onError);
    req.on('readable', onReadable);
  });
}

const MAX_PART_HEADERS = 16384;

// formidable refuses more field data than this by default (maxFieldsSize).
const MAX_UNTYPED = 20 * 1024 * 1024;
// The engine refuses a longer text that starts with <, as many binary pieces do.
const MAX_PIECE = 32000;

const LIMIT = { rule: 'payload_inspection_limit', status: 413 };

// The form's boundary, or null when parsers could disagree on it: more than one, an extended one
// (boundary*=), or one with characters that need quoting but have none.
function boundaryOf(req) {
  const type = String(req.headers?.['content-type'] || '');
  if ((type.match(/boundary[\s*\d]*=/gi) || []).length !== 1) return null;
  const found = /;\s*boundary=(?:"([!#-:<-[\]-~]{1,200})"|([\w!#$%&'*+.^`|~-]{1,200}))\s*(?:;|$)/i.exec(type);
  return found ? Buffer.from(found[1] || found[2], 'latin1') : null;
}

// True when a parameter outside any quoted value names a file. Some parsers read a text field when
// the name is empty, has a space before its =, needs quotes it doesn't have, or is only there in the
// extended form, filename*=.
// escapes reads \" in quotes as a quote character, which only some parsers do.
function namesFile(line, escapes) {
  const files = line.replace(escapes ? /"((?:\\[\s\S]|[^"\\])*)(?:"|$)/g : /"([^"]*)(?:"|$)/g, (_, value) => (value.trim() ? '"' : ''))
    .split(';').slice(1).map(part => /^\s*(filename[^=]*)=(.*)$/is.exec(part)).filter(Boolean);
  return files.some(([, name]) => name.toLowerCase() === 'filename')
    && files.every(([, name, value]) => (name.toLowerCase() === 'filename' ? /^\s*(?:"|[\w!#$%&'*+.^`|~-]+\s*$)/.test(value)
      : name.trim().toLowerCase() === 'filename*' && /^(?:utf-8|iso-8859-1)'[^'"]*'[^'"\s]+$/i.test(value.trim())));
}

// True when every parser takes the part for a file: one Content-Disposition, with a filename.
// aiwaf-rust's is_file does the same.
function isFile(headers) {
  const lines = headers.toString('latin1').split(/[\r\n]/).filter(line => /^\s*content-disposition/i.test(line));
  // Parsers also differ on \\" in quotes, and on a quote that isn't closed.
  return lines.length === 1 && !lines[0].includes('\\\\"') && lines[0].replaceAll('\\"', '').split('"').length % 2 === 1
    && [false, true].every(escapes => namesFile(lines[0], escapes));
}

// True when a part names its type. The last Content-Type wins in formidable, so none may be empty.
function hasType(headers) {
  const lines = headers.toString('latin1').split('\r\n').filter(line => /^\s*content-type/i.test(line));
  return lines.length > 0 && lines.every(line => /^content-type:[ \t]*[^ \t]/i.test(line));
}

/**
 * A multipart form's parts, each checked as a form of its own: its headers, and the value of a
 * part without a filename. Only the start of a body fits the check's budget, and the client
 * chooses the order of the parts, so a text field after a large file is checked here, as the
 * application reads it. Nothing is kept but the part being read.
 *
 * Parsers disagree on a boundary outside its own CRLF-delimited line, on one after the closing
 * boundary, and on bare CR or LF in headers. No ordinary client sends these, so they are refused.
 *
 * formidable gives the app a part with a filename but no Content-Type as a text field, so such a
 * part's content is checked as text too, in overlapping pieces, since other parsers save it as a
 * file of any size. With untypedOnly, for a form the engine checks whole, only these are checked.
 */
function multipartFields(boundary, check, maxBytes, untypedOnly = false) {
  const mark = Buffer.concat([Buffer.from('--'), boundary]);
  let buffer = Buffer.from('\r\n');
  let state = 'body';
  let closed = false;
  let headers = null;
  let text = false;
  let untyped = false;
  let value = [];
  let size = 0;
  let finding = null;
  const before = Buffer.concat([mark, Buffer.from('\r\nContent-Disposition: form-data; name="file"\r\n\r\n')]);
  const after = Buffer.concat([Buffer.from('\r\n'), mark, Buffer.from('--\r\n')]);
  const piece = Math.min(MAX_PIECE, maxBytes - before.length - after.length);
  let untypedBytes = 0;
  // Bytes outside ASCII become spaces, so a binary file is read as the text in it.
  const checkText = data => check(Buffer.concat([before, Buffer.from(data.toString('latin1').replace(/[^\x01-\x7f]/g, ' ')), after]));
  const take = data => {
    if (headers === null || !(text || untyped) || !data.length) return;
    if (untyped && (untypedBytes += data.length) > MAX_UNTYPED) return;
    value.push(Buffer.from(data));
    size += data.length;
    if (text) {
      if (size + headers.length > maxBytes) finding = LIMIT;
    } else if (piece < 2) {
      finding = LIMIT;
    } else if (size > piece) {
      let rest = Buffer.concat(value);
      while (rest.length > piece && !finding) {
        finding = checkText(rest.subarray(0, piece));
        rest = rest.subarray(piece >> 1);
      }
      value = [Buffer.from(rest)];
      size = rest.length;
    }
  };
  const endPart = () => {
    if (headers !== null && !finding && untyped && size) finding = checkText(Buffer.concat(value));
    if (headers !== null && !finding && !untypedOnly) {
      finding = check(Buffer.concat([mark, Buffer.from('\r\n'), headers, Buffer.from('\r\n\r\n'),
        text ? Buffer.concat(value) : Buffer.alloc(0), Buffer.from('\r\n'), mark, Buffer.from('--\r\n')]));
    }
    headers = null;
    value = [];
    size = 0;
  };
  return chunk => {
    if (finding || !chunk?.length) return finding;
    buffer = Buffer.concat([buffer, chunk]);
    while (!finding) {
      if (state === 'body') {
        const at = buffer.indexOf(mark);
        if (at < 0) {
          const keep = mark.length + 1;
          if (buffer.length > keep) {
            take(buffer.subarray(0, buffer.length - keep));
            buffer = Buffer.from(buffer.subarray(buffer.length - keep));
          }
          break;
        }
        if (closed || at < 2 || buffer[at - 2] !== 0x0d || buffer[at - 1] !== 0x0a) { finding = LIMIT; break; }
        take(buffer.subarray(0, at - 2));
        endPart();
        buffer = buffer.subarray(at + mark.length);
        state = 'delimiter';
      } else if (state === 'delimiter') {
        if (buffer.length < 2) break;
        if (buffer[0] === 0x2d && buffer[1] === 0x2d) { buffer = buffer.subarray(2); state = 'body'; closed = true; continue; }
        if (buffer[0] !== 0x0d || buffer[1] !== 0x0a) { finding = LIMIT; break; }
        buffer = buffer.subarray(2);
        state = 'headers';
      } else {
        let end = 0;
        let skip = 2;
        if (!(buffer[0] === 0x0d && buffer[1] === 0x0a)) { end = buffer.indexOf('\r\n\r\n'); skip = 4; }
        if (end < 0) {
          if (buffer.length > MAX_PART_HEADERS) finding = LIMIT;
          break;
        }
        headers = Buffer.from(buffer.subarray(0, end));
        if (/\r(?!\n)|(?<!\r)\n/.test(headers.toString('latin1'))) { finding = LIMIT; break; }
        buffer = buffer.subarray(end + skip);
        text = !untypedOnly && !isFile(headers);
        untyped = isFile(headers) && !hasType(headers);
        state = 'body';
      }
    }
    return finding;
  };
}

// A finding about a multipart body that is all here, for what the engine's own check of it misses:
// its shape, and files without a type.
function wholeForm(req, body, maxBytes, check) {
  if (!body.length) return null;
  const boundary = boundaryOf(req);
  return boundary ? multipartFields(boundary, check, maxBytes, true)(body) : LIMIT;
}

// A multipart body from its first boundary on. The engine takes the boundary from the body's
// first line, so that line must be the header's boundary, not text before the form.
function fromBoundary(req, body) {
  const boundary = boundaryOf(req);
  const at = boundary ? body.indexOf(Buffer.concat([Buffer.from('--'), boundary])) : -1;
  return at > 0 ? body.subarray(at) : body;
}

// Types of JSON records, as in NDJSON. The first can be a number or a string, so a body's start
// doesn't show that it's JSON.
const jsonRecords = media => /^(?:application|text)\/(?:(?:x-)?(?:ndjson|jsonl|jsonlines|json-lines|json-seq)|[^/]+\+json-seq)$/.test(media);

const contentType = req => String(req.headers?.['content-type'] || '');
const recordType = req => jsonRecords(contentType(req).split(';', 1)[0].trim().toLowerCase());

// True when the Content-Type names a character set in which ASCII isn't itself, as in UTF-7 or
// EBCDIC: a body parser decodes it, and an attack looks like ordinary text here. An engine older than
// 0.2.19 can't tell, so any but the usual ones is refused.
function unreadableCharset(req) {
  const engine = wasmChecks.loadedModule() || {};
  if (engine.unreadable_content_type) return engine.unreadable_content_type(contentType(req));
  return /[;\s]charset(?!\s*=\s*"?(?:utf-?8|us-ascii|iso-8859-\d+|windows-125\d)?"?\s*(?:;|$))/i.test(contentType(req));
}

// The ways an application may read a body in an East Asian character set, the one sent first. Null
// when it can't be read, as when it's still compressed.
function readBody(req, body) {
  const engine = wasmChecks.loadedModule() || {};
  if (!engine.body_readings) return [body];
  const encoding = req[INFLATED] ? 'identity' : encodingOf(req);
  return engine.body_readings(contentType(req), body, ['gzip', 'x-gzip', 'deflate'].includes(encoding))?.map(view => Buffer.from(view)) ?? null;
}

const encodingOf = req => String(req.headers?.['content-encoding'] || 'identity').trim().toLowerCase();
// Set once a request's peeked body has been decompressed.
const INFLATED = Symbol('aiwaf.inflated');

/**
 * The start of a compressed body, up to limit + 1 bytes of it, from the bytes peekBody read. For a
 * body whose type isn't one that is checked: only its first character tells whether it is JSON or
 * XML. Empty when it isn't, or can't be decompressed, but JSON records are given whatever they start with. Longer than limit when it is, and is too large,
 * or when the bytes read don't reach that character. aiwaf-rust's body_start does the same,
 * and refuses gzip parts that Node joins and other libraries don't.
 */
async function inflateStart(req, prefix, limit, encoding = encodingOf(req)) {
  req[INFLATED] = true;
  const names = encoding.split(',').map(name => name.trim().toLowerCase()).filter(name => name && name !== 'identity');
  // Compressed more than once.
  if (names.length > 1 && ((prefix[0] === 0x1f && prefix[1] === 0x8b) || (zlibHeader(prefix) && !isText(prefix)))) return Buffer.alloc(limit + 1, ' ');
  // Without its end, a body still gives what came before.
  const deflate = { finishFlush: zlib.constants.Z_SYNC_FLUSH };
  const br = { finishFlush: zlib.constants.BROTLI_OPERATION_FLUSH };
  const gunzip = () => zlib.createGunzip(deflate);
  // By its first bytes: zlib.unzip and others read gzip and zlib data whichever of them the header names.
  let format = names.join();
  if (['gzip', 'x-gzip', 'deflate'].includes(format)) {
    if (prefix[0] === 0x1f && prefix[1] === 0x8b) format = 'gzip';
    else if (format !== 'deflate' && zlibHeader(prefix)) format = 'zlib';
  }
  const streams = {
    gzip: [gunzip], 'x-gzip': [gunzip], zlib: [() => zlib.createInflate(deflate)], br: [() => zlib.createBrotliDecompress(br)],
    // Sent with or without its header.
    deflate: [() => zlib.createInflate(deflate), () => zlib.createInflateRaw(deflate)]
  }[format] || [];
  const chunks = [];
  let size = 0;
  let read = false;
  for (const create of prefix.length ? streams : []) {
    const stream = create();
    stream.end(prefix);
    try {
      for await (const chunk of stream) {
        chunks.push(chunk);
        size += chunk.length;
        if (size > limit) break;
      }
      read = true;
    } catch (_) { /* not compressed this way, or damaged: the application can't read it either */ }
    if (size) break;
  }
  const start = Buffer.concat(chunks).subarray(0, limit + 1);
  const unclear = read && prefix.length > limit && start.length <= limit && blankLength(start, true) === start.length;
  if (unclear) return Buffer.alloc(limit + 1, ' ');
  // An application may ignore the header, and read the body as it was sent. Compressed data can start
  // with a [ or < too, but it isn't text.
  const plain = looksStructured(prefix, limit) && (!names.length || (streams.length && !read) || isText(prefix));
  const structured = looksStructured(start, limit);
  if (!structured && (plain || !recordType(req))) return plain ? prefix : Buffer.alloc(0);
  if (plain) return Buffer.alloc(limit + 1, ' ');
  // Records that aren't compressed after all, or are damaged.
  if (!structured && !read) return !size && isText(prefix) ? prefix : Buffer.alloc(limit + 1, ' ');
  // The rest of the compressed body wasn't read, so it's too large, whatever this much holds.
  return prefix.length > limit && start.length <= limit ? Buffer.alloc(limit + 1, start) : start;
}

// Deflate's zlib header, which text can start like too, as in hb=1.
const zlibHeader = bytes => (bytes[0] & 0x8f) === 8 && (bytes[0] * 256 + bytes[1]) % 31 === 0;

// True for UTF-8, whose last character may be cut off.
function isText(bytes) {
  try {
    new TextDecoder('utf-8', { fatal: true }).decode(bytes, { stream: true });
    return true;
  } catch (_) {
    return false;
  }
}

// With the 0x1E that starts each record of a JSON text sequence.
const BLANK = new Set([0x20, 0x09, 0x0a, 0x0d, 0x0b, 0x0c, 0x00, 0x1e, 0xef, 0xbb, 0xbf, 0xff, 0xfe]);

// Other spaces and line ends, which some applications strip, in UTF-8.
const SPACES = ['\x85', '\xa0', '\u1680', ...Array.from({ length: 11 }, (_, n) => String.fromCharCode(0x2000 + n)), '\u2028', '\u2029', '\u202f', '\u205f', '\u3000'].map(space => Buffer.from(space));

// The length of what a body starts with that is blank. With more, its last character may be cut off.
function blankLength(body, more) {
  let at = 0;
  while (at < body.length) {
    const byte = body[at];
    const starts = space => space.every((value, n) => value === body[at + n]);
    const space = byte >= 0xc2 && byte <= 0xe3 ? SPACES.find(starts) : null;
    if (space) at += space.length;
    else if (BLANK.has(byte) || (byte >= 0x1c && byte <= 0x1f)) at += 1;
    else if (more && body.length - at < 3 && SPACES.some(known => known.length > body.length - at && body.subarray(at).every((value, n) => value === known[n]))) return body.length;
    else break;
  }
  return at;
}

// True when a body starts as JSON or XML does, past any amount of whitespace, a byte-order mark and
// the zero bytes of UTF-16 or UTF-32. Also when whitespace fills it past the budget, since what
// follows can't be told, and when JSON numbers, strings or words come before one.
function looksStructured(body, maxBytes) {
  const at = blankLength(body, body.length > maxBytes);
  if (at === body.length) return at > maxBytes && body.some(byte => ![0x00, 0xef, 0xbb, 0xbf, 0xff, 0xfe].includes(byte));
  return body[at] === 0x7b || body[at] === 0x5b || body[at] === 0x3c
    || (/["\-\dtfnNI]/.test(String.fromCharCode(body[at])) && holdsRecords(Buffer.from(body).toString('latin1').replace(/\0/g, '')));
}

// True when JSON numbers, strings or words lead to an object, an array or a string with a \u escape, as
// records can. Text, lists and one-column CSV files don't. aiwaf-rust's holds_records does the same.
function holdsRecords(text) {
  /* eslint-disable no-control-regex */
  const between = /(?:[ \t\n\r\x0b\x0c\x1c-\x1f,\xef\xbb\xbf\xff\xfe]|\xc2[\x85\xa0]|\xe1\x9a\x80|\xe2\x80[\x80-\x8a\xa8\xa9\xaf]|\xe2\x81\x9f|\xe3\x80\x80)?/y;
  /* eslint-enable no-control-regex */
  const value = /"[^"\\\r\n]*(?:\\[^\r\n][^"\\\r\n]*)*"|\[?[ \t]*(?:-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null|NaN|-?Infinity)[ \t]*\]?|\[[ \t]*\]/y;
  const record = /\{[ \t\n\r\x0b\f]*["}]|\[[ \t\n\r\x0b\f]*(?:["{[]|[-\d.+a-zA-Z]+[ \t\n\r\x0b\f]*,[ \t\n\r\x0b\f]*["{[\-\dtfnNI])/y;
  const skip = at => {
    for (;;) {
      between.lastIndex = at;
      between.test(text);
      if (between.lastIndex === at) return at;
      at = between.lastIndex;
    }
  };
  for (let at = skip(0); ;) {
    record.lastIndex = value.lastIndex = at;
    if (record.test(text)) return true;
    const found = value.exec(text)?.[0];
    if (!found) return false;
    if (found[0] === '"' && /\\u[\da-f]{4}/i.test(found)) return true;
    const end = at + found.length;
    at = skip(end);
    // A date such as 2024-01-01 isn't a number.
    if (at === end && !(at < text.length && '{["'.includes(text[at]))) return false;
  }
}

// A body or message that isn't a multipart form, so the engine doesn't read it as one. It tells a
// form by its first line, and checks a file's content only for code and objects, so text made to
// look like a file would otherwise hide an attack.
function asText(body) {
  let at = 0;
  while (body[at] === 0x0d || body[at] === 0x0a) at += 1;
  return body[at] === 0x2d && body[at + 1] === 0x2d ? Buffer.concat([Buffer.from('&'), body]) : body;
}

/**
 * Checks the parts of a multipart body that run past its peeked start as the application reads
 * them. Returns a finding in the peeked bytes at once. A finding later calls onFinding, then cuts
 * the body off there, so the field never reaches the application, unless onFinding returns false
 * (monitor mode). check(part) returns a finding or null for one part, as a form of its own. source
 * has the headers, when req is a stream without them.
 */
function watchFields(req, prefix, maxBytes, check, onFinding, source = req) {
  const boundary = boundaryOf(source);
  if (!boundary) return LIMIT;
  if (typeof req.push !== 'function') return null;
  const feed = multipartFields(boundary, check, maxBytes);
  const early = feed(prefix);
  if (early || req._readableState?.ended) return early;
  const push = req.push;
  let stopped = false;
  req.push = function watched(chunk, encoding) {
    if (stopped) return true;
    if (chunk !== null && chunk !== undefined) {
      const finding = feed(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, encoding));
      if (finding) {
        req.push = push;
        if (onFinding(finding) !== false) {
          stopped = true;
          req.push = watched;
          cutShort(req);
          return true;
        }
      }
    }
    return push.call(req, chunk, encoding);
  };
  return null;
}

// Ends a request as Node does when the client goes away: 'aborted', an ECONNRESET error if anything
// listens for one, and 'close', but never 'end', so an application can't take the part it has for a
// whole upload. The socket stays open for the answer.
function cutShort(req) {
  req._destroy = (_error, callback) => {
    // Defined, not set: an HTTP/2 request's own is read-only, and setting it throws.
    Object.defineProperty(req, 'aborted', { value: true, configurable: true, enumerable: true, writable: true });
    req.emit('aborted');
    callback(req.listenerCount('error') ? Object.assign(new Error('aborted'), { code: 'ECONNRESET' }) : null);
  };
  req.destroy();
}

// Answers a finding made while the application reads the body, if it hasn't answered yet. The
// connection closes after it, so the rest of the upload isn't read. An answer already on its way is
// cut off, as its handler may wait for an 'end' that never comes. response is Node's own, or an
// adapter's stand-in that has it as raw.
function refuseLate(response, finding) {
  const res = response?.raw || response;
  if (typeof res?.setHeader !== 'function' || res.writableEnded) return;
  if (res.headersSent) { res.destroy(); return; }
  res.statusCode = finding.status;
  res.setHeader('Content-Type', 'application/json');
  res.setHeader('Connection', 'close');
  res.end(JSON.stringify({ error: finding.rule }));
  sealResponse(res);
}

// The application's handler is still running and answers too, as for any form cut short. Node throws
// when headers are set after they are sent, and in a parser's callback nothing catches that, so the
// process would exit. What the handler sends now is dropped instead.
function sealResponse(res) {
  // Middleware such as express-session sends the answer later, and still needs these to. Until then
  // the handler can't change the status, or what describes the body.
  const status = res.statusCode;
  Object.defineProperty(res, 'statusCode', { configurable: true, enumerable: true, get: () => status, set() {} });
  for (const name of ['setHeader', 'setHeaders', 'appendHeader', 'removeHeader', 'writeHead']) {
    const original = res[name];
    if (typeof original !== 'function') continue;
    res[name] = (...args) => {
      if (res.headersSent || (/^(?:set|append)Header$/.test(name) && /^content-(?:type|length)$/i.test(args[0]))) return res;
      return original.apply(res, name === 'writeHead' ? [status] : args);
    };
  }
  const done = args => {
    const callback = args.find(arg => typeof arg === 'function');
    if (callback) process.nextTick(callback);
  };
  res.write = (...args) => { done(args); return true; };
  res.end = (...args) => { done(args); return res; };
}

module.exports = { jsonRecords, recordType, peekBody, isMultipart, watchFields, wholeForm, fromBoundary, asText, refuseLate, unreadableCharset, readBody, looksStructured, encodingOf, inflateStart, INFLATED, isText, zlibHeader };
