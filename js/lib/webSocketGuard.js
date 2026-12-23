'use strict';

// WebSocket messages, checked like request bodies. HTTP checks never see what a WebSocket
// carries after its handshake, so this checks each message a client sends with the payload
// check in aiwaf-wasm: SQL injection, remote code execution and their disguises, and JSON
// messages by their values. The handshake is checked too (see handshakeGate), and each
// connection's message rate (see messageRate). AIWAF_PAYLOAD_MAX_BYTES caps per-message
// inspection size (closing with 1009). A message with
// a finding closes the socket with 1008 (or 1009 when too large) and never reaches handlers.
// When AIWAF_SQL_INJECTION_MODE is unset, it inherits AIWAF_PROFILE (monitor logs without
// closing). Log events carry the rule and path only, never message content.
const profiles = require('./profiles');
const wasmChecks = require('./wasmChecks');
const { bodyBytes } = require('./sqlInjection');
const { asText } = require('./bodyPeek');
const { getRequestIp } = require('./runtimeUtils');

const EMPTY = new Uint8Array(0);

/**
 * Whether a handshake's Origin is one the app allows: exact (https://app.example.com), any
 * subdomain (https://*.example.com), or * for any. Every origin passes when none are listed, and
 * a handshake with no Origin passes too: browsers always send it, other clients send anything.
 */
function originAllowed(origin, allowed) {
  if (!allowed.length || !origin) return true;
  const sent = String(origin).trim().toLowerCase().replace(/\/+$/, '');
  return allowed.some(pattern => pattern === '*' || pattern === sent || (pattern.includes('*')
    && new RegExp(`^${pattern.replace(/[.+?^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '[a-z0-9-]+(?:\\.[a-z0-9-]+)*')}$`).test(sent)));
}

/**
 * Checks a WebSocket handshake before the app sees the connection: its Origin
 * (allowedOrigins, or AIWAF_WEBSOCKET_ALLOWED_ORIGINS), the app's authorize(req) hook (true, or a
 * promise of true, to let it in), and how many connections the client's address holds open
 * (maxConnectionsPerIp, or AIWAF_WEBSOCKET_MAX_CONNECTIONS_PER_IP). Each is off until set.
 */
function handshakeGate(options = {}) {
  const listed = options.allowedOrigins ?? process.env.AIWAF_WEBSOCKET_ALLOWED_ORIGINS ?? [];
  const allowed = (Array.isArray(listed) ? listed : String(listed).split(','))
    .map(item => String(item).trim().toLowerCase().replace(/\/+$/, '')).filter(Boolean);
  const limit = Number(options.maxConnectionsPerIp ?? process.env.AIWAF_WEBSOCKET_MAX_CONNECTIONS_PER_IP ?? 0) || 0;
  if (!Number.isInteger(limit) || limit < 0) throw new Error('AIWAF_WEBSOCKET_MAX_CONNECTIONS_PER_IP must be 0 (no limit) or more');
  const authorize = typeof options.authorize === 'function' ? options.authorize : null;
  const open = new Map();
  return {
    active: Boolean(allowed.length || limit || authorize),
    ip: req => getRequestIp(req || {}, options.AIWAF_TRUSTED_PROXIES, options.AIWAF_PROXY_HEADER ?? options.proxyHeader),
    /** The rule a handshake breaks, before counting it, or null. */
    async refusal(req, ip) {
      if (!originAllowed(req?.headers?.origin, allowed)) return 'websocket_origin';
      if (authorize && !(await authorize(req))) return 'websocket_unauthorized';
      if (limit && (open.get(ip) || 0) >= limit) return 'websocket_connection_limit';
      return null;
    },
    /** Counts a connection for ip; false, counting nothing, when ip is at the limit. */
    acquire(ip) {
      const held = open.get(ip) || 0;
      if (limit && held >= limit) return false;
      open.set(ip, held + 1);
      return true;
    },
    release(ip) {
      const held = (open.get(ip) || 0) - 1;
      if (held > 0) open.set(ip, held);
      else open.delete(ip);
    }
  };
}

/**
 * How many messages one connection may send in any window of seconds: maxMessages (or
 * AIWAF_WEBSOCKET_MAX_MESSAGES) in messageWindowSeconds (or AIWAF_WEBSOCKET_MESSAGE_WINDOW_SECONDS,
 * default 10). Off until set. counter() gives one connection's count: call it for each message,
 * false once the client is past the limit.
 */
function messageRate(options = {}, clock = () => performance.now() / 1000) {
  const limit = Number(options.maxMessages ?? process.env.AIWAF_WEBSOCKET_MAX_MESSAGES ?? 0) || 0;
  if (!Number.isInteger(limit) || limit < 0) throw new Error('AIWAF_WEBSOCKET_MAX_MESSAGES must be 0 (no limit) or more');
  const rawWindow = options.messageWindowSeconds ?? process.env.AIWAF_WEBSOCKET_MESSAGE_WINDOW_SECONDS;
  const window = rawWindow === undefined || String(rawWindow).trim() === '' ? 10 : Number(rawWindow);
  if (!(window > 0)) throw new Error('AIWAF_WEBSOCKET_MESSAGE_WINDOW_SECONDS must be more than 0');
  return {
    active: limit > 0,
    limit,
    window,
    counter() {
      const sent = [];
      return () => {
        const now = clock();
        while (sent.length && now - sent[0] >= window) sent.shift();
        if (sent.length >= limit) return false;
        sent.push(now);
        return true;
      };
    }
  };
}

/** Runs the gate's checks; true to let the handshake through (always, in monitor mode). */
async function admitted(gate, config, options, req, ip) {
  let rule;
  try {
    rule = await gate.refusal(req, ip);
  } catch (_) {
    rule = 'websocket_unauthorized'; // A failing authorize hook lets no one in.
  }
  if (!rule) return true;
  const mode = config.pinned ? config.mode : settings(options).mode;
  report(config.logger, mode, String(req?.url || '').split('?')[0], { rule });
  return mode === 'monitor';
}

function settings(options = {}) {
  const explicitSql = options.AIWAF_SQL_INJECTION_MODE ?? options.sqlInjectionMode ?? process.env.AIWAF_SQL_INJECTION_MODE;
  const hasExplicitSql = explicitSql !== undefined && explicitSql !== null && String(explicitSql).trim() !== '';
  const rawProfile = options.AIWAF_PROFILE ?? options.profile;
  const hasExplicitProfile = rawProfile !== undefined && rawProfile !== null && rawProfile !== '';
  const mode = hasExplicitSql
    ? String(explicitSql).trim().toLowerCase()
    : ((hasExplicitProfile ? profiles.resolve(rawProfile) === 'monitor' : profiles.monitoring()) ? 'monitor' : 'block');
  if (!['block', 'monitor', 'off'].includes(mode)) throw new Error('Invalid AIWAF_SQL_INJECTION_MODE');
  const maxBytes = Number(options.AIWAF_PAYLOAD_MAX_BYTES ?? process.env.AIWAF_PAYLOAD_MAX_BYTES ?? 65536);
  if (!Number.isInteger(maxBytes) || maxBytes < 1 || maxBytes > 1048576) throw new Error('AIWAF_PAYLOAD_MAX_BYTES must be 1..1048576');
  return { mode, maxBytes, logger: options.logger || console, pinned: hasExplicitSql || hasExplicitProfile };
}

// A message as bytes: ws gives a Buffer, an array of Buffers or an ArrayBuffer; socket.io gives
// event arguments, which are checked as JSON.
function messageBytes(data) {
  if (Buffer.isBuffer(data) || data instanceof Uint8Array) return data;
  if (Array.isArray(data) && data.every(item => Buffer.isBuffer(item))) return Buffer.concat(data);
  if (data instanceof ArrayBuffer) return Buffer.from(data);
  return bodyBytes(data);
}

/** The finding for one message, or null. Await wasmChecks.load() first. Ignores the mode. */
function inspectMessage(data, options = {}) {
  const { maxBytes } = settings(options);
  const bytes = messageBytes(data);
  if (bytes === null) return { rule: 'payload_inspection_limit', status: 413 };
  // One byte over the budget is refused as the whole message is, without copying it all to the engine.
  return JSON.parse(wasmChecks.get().sql_inspect(EMPTY, asText(bytes).subarray(0, maxBytes + 1), maxBytes));
}

function report(logger, mode, path, finding) {
  try {
    logger.warn?.({ event: 'aiwaf.websocket', mode, path: String(path || ''), rule: finding.rule });
  } catch (_) { /* Logging must not decide the outcome. */ }
}

/**
 * Checks every message clients send to a `ws` WebSocketServer. Resolves once the checks are
 * loaded; messages are checked from then on.
 */
async function guardWebSocketServer(wss, options = {}) {
  const config = settings(options);
  const gate = handshakeGate(options);
  if (gate.active) {
    // ws reads verifyClient on each upgrade: a refused handshake gets 403, and the app never sees it.
    const own = wss.options && wss.options.verifyClient;
    wss.options.verifyClient = function aiwafVerifyClient(info, done) {
      admitted(gate, config, options, info.req, gate.ip(info.req)).then(allowed => {
        if (!allowed) return done(false, 403, 'Forbidden');
        if (!own) return done(true);
        if (own.length === 2) return own(info, done);
        return done(Boolean(own(info)), 401);
      }, () => done(false, 403, 'Forbidden'));
    };
    wss.on('connection', (socket, req) => {
      const ip = gate.ip(req);
      // Another connection from ip may have opened since its handshake was checked.
      if (!gate.acquire(ip)) {
        const mode = config.pinned ? config.mode : settings(options).mode;
        if (mode !== 'monitor') return socket.close(1008, 'aiwaf');
        return undefined;
      }
      socket.once('close', () => gate.release(ip));
      return undefined;
    });
  }
  const rate = messageRate(options);
  if (config.pinned && config.mode === 'off' && !rate.active) return wss;
  await wasmChecks.load();
  wss.on('connection', (socket, req) => {
    const path = String(req?.url || '').split('?')[0];
    const allow = rate.active ? rate.counter() : null;
    let closed = false;
    const emit = socket.emit;
    socket.emit = function emitChecked(event, ...args) {
      if (event === 'message') {
        if (closed) return false;
        const mode = config.pinned ? config.mode : settings(options).mode;
        if (allow && !allow()) {
          report(config.logger, mode, path, { rule: 'websocket_message_rate' });
          if (mode !== 'monitor') {
            closed = true;
            socket.close(1008, 'aiwaf');
            return false;
          }
        }
        if (mode !== 'off') {
          const finding = inspectMessage(args[0], options);
          if (finding) {
            report(config.logger, mode, path, finding);
            if (mode === 'block') {
              closed = true;
              socket.close(finding.status === 413 ? 1009 : 1008, 'aiwaf');
              return false;
            }
          }
        }
      }
      return emit.call(this, event, ...args);
    };
  });
  return wss;
}

/** Checks every event clients send to a socket.io server, with per-socket packet middleware. */
async function guardSocketIo(io, options = {}) {
  const config = settings(options);
  const gate = handshakeGate(options);
  if (gate.active && io.engine) {
    // Engine.IO checks allowRequest before any namespace: a refused handshake gets 403.
    const own = io.engine.opts.allowRequest;
    io.engine.opts.allowRequest = (req, done) => {
      admitted(gate, config, options, req, gate.ip(req)).then(allowed => {
        if (!allowed) return done('Forbidden', false);
        return own ? own(req, done) : done(null, true);
      }, () => done('Forbidden', false));
    };
    io.engine.on('connection', raw => {
      const ip = gate.ip(raw.request);
      if (!gate.acquire(ip)) {
        const mode = config.pinned ? config.mode : settings(options).mode;
        if (mode !== 'monitor') return raw.close();
        return undefined;
      }
      raw.once('close', () => gate.release(ip));
      return undefined;
    });
  }
  const rate = messageRate(options);
  if (config.pinned && config.mode === 'off' && !rate.active) return io;
  await wasmChecks.load();
  io.on('connection', socket => {
    const path = String(socket.handshake?.url || '').split('?')[0];
    const allow = rate.active ? rate.counter() : null;
    socket.use(([event, ...args], next) => {
      const mode = config.pinned ? config.mode : settings(options).mode;
      if (allow && !allow()) {
        report(config.logger, mode, path, { rule: 'websocket_message_rate' });
        if (mode !== 'monitor') {
          next(new Error('websocket_message_rate'));
          socket.disconnect(true);
          return undefined;
        }
      }
      if (mode === 'off') return next();
      // The event name and its arguments, except an acknowledgement callback.
      const finding = inspectMessage([event, ...args.filter(item => typeof item !== 'function')], options);
      if (!finding) return next();
      report(config.logger, mode, path, finding);
      if (mode !== 'block') return next();
      next(new Error(finding.rule));
      socket.disconnect(true);
    });
  });
  return io;
}

module.exports = { guardSocketIo, guardWebSocketServer, handshakeGate, inspectMessage, messageRate, originAllowed };
