'use strict';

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

// The parameter names outside any quoted value. escapes reads \" in quotes as a quote character,
// which only some parsers do.
function paramNames(line, escapes) {
  return line.replace(escapes ? /"(?:\\[\s\S]|[^"\\])*(?:"|$)/g : /"[^"]*(?:"|$)/g, '').split(';').slice(1)
    .filter(part => part.includes('=')).map(part => part.split('=', 1)[0].trim().toLowerCase());
}

// True when every parser takes the part for a file: one Content-Disposition, with a filename.
function isFile(headers) {
  const lines = headers.toString('latin1').split(/[\r\n]/).filter(line => /^\s*content-disposition/i.test(line));
  return lines.length === 1
    && [false, true].every(escapes => paramNames(lines[0], escapes).some(name => name === 'filename' || name === 'filename*'));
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

// True when the Content-Type names a character set in which ASCII isn't itself, as in UTF-7 or
// EBCDIC: a body parser decodes it, and an attack looks like ordinary text here. The engine reads
// UTF-16 and UTF-32 itself, but not inside a form.
function unreadableCharset(req) {
  const type = String(req.headers?.['content-type'] || '');
  const form = /^\s*(?:multipart\/form-data|application\/x-www-form-urlencoded)\s*(?:;|$)/i.test(type);
  for (const [, extended, quoted, plain] of type.matchAll(/[;\s]charset(\*[^=;]*)?\s*=\s*(?:"([^"]*)"?|([^;]*))/gi)) {
    const name = (quoted ?? plain).trim();
    if (extended !== undefined || !(/^(?:utf[-_]?8|(?:us-)?ascii|iso[-_]?8859[-_]\d{1,2}|latin[-_]?1|(?:windows-|cp)125\d|koi8-[ru])?$/i.test(name)
      || (!form && /^utf-(?:16|32)(?:le|be)?$/i.test(name)))) return true;
  }
  return false;
}

const BLANK = new Set([0x20, 0x09, 0x0a, 0x0d, 0x0b, 0x0c, 0x00, 0xef, 0xbb, 0xbf, 0xff, 0xfe]);

// True when a body starts as JSON or XML does, past any amount of whitespace, a byte-order mark and
// the zero bytes of UTF-16 or UTF-32. Also when whitespace fills it past the budget, since what
// follows can't be told.
function looksStructured(body, maxBytes) {
  let at = 0;
  while (at < body.length && BLANK.has(body[at])) at += 1;
  if (at === body.length) return at > maxBytes && [0x20, 0x09, 0x0a, 0x0d].some(space => body.includes(space));
  return body[at] === 0x7b || body[at] === 0x5b || body[at] === 0x3c;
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
 * them. Returns a finding in the peeked bytes at once. A finding later calls onFinding, then ends
 * the body there, so the field never reaches the application, unless onFinding returns false
 * (monitor mode). check(part) returns a finding or null for one part, as a form of its own.
 */
function watchFields(req, prefix, maxBytes, check, onFinding) {
  const boundary = boundaryOf(req);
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
          return push.call(req, null);
        }
      }
    }
    return push.call(req, chunk, encoding);
  };
  return null;
}

// Answers a finding made while the application reads the body, if it hasn't answered yet. The
// connection closes after it, so the rest of the upload isn't read.
function refuseLate(req, finding) {
  const res = req.res;
  if (!res || res.headersSent || res.writableEnded) return;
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
  for (const name of ['setHeader', 'setHeaders', 'appendHeader', 'removeHeader', 'writeHead']) {
    const original = res[name];
    // Middleware such as express-session sends the answer later, and still needs these to.
    if (typeof original === 'function') res[name] = (...args) => (res.headersSent ? res : original.apply(res, args));
  }
  const done = args => {
    const callback = args.find(arg => typeof arg === 'function');
    if (callback) process.nextTick(callback);
  };
  res.write = (...args) => { done(args); return true; };
  res.end = (...args) => { done(args); return res; };
}

module.exports = { peekBody, isMultipart, watchFields, wholeForm, fromBoundary, asText, refuseLate, unreadableCharset, looksStructured };
