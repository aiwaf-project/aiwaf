const UUID_FORMAT = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

function isUuid(value) {
  return UUID_FORMAT.test(String(value || ''));
}

let config = {
  prefix: '/user',
  uuidResolver: null,
  explicit: false
};

// Whether the UUID check applies to this request. A uuidRoutePrefix or uuidResolver set by the app
// applies it to every path under the prefix. The built-in /user prefix applies only where routes
// say so: routes is whether the route this path matches takes a uuid parameter (matching none,
// whether the app has UUID routes), or null when the app's routes can't be listed, which doesn't
// apply it. A route matched with parameters but no uuid one (Fastify's /user/:name) never does.
function applies(req, routes, explicit = config.explicit) {
  if (explicit) return true;
  const params = req?.params;
  if (params && typeof params === 'object' && Object.keys(params).length && !('uuid' in params)) return false;
  if (routes === null || routes === undefined) return !!explicit;
  return !!routes;
}

// The prefix is literal text: escaped, and compiled once per prefix.
let prefixPattern = { prefix: null, regex: null };
function extractUuid(req) {
  if (req?.params?.uuid) return String(req.params.uuid);
  const path = String(req.path || req.url || '');
  if (prefixPattern.prefix !== config.prefix) {
    const escaped = String(config.prefix).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    prefixPattern = { prefix: config.prefix, regex: new RegExp(`^${escaped}/([^/]+)$`) };
  }
  const regex = prefixPattern.regex;
  const match = path.match(regex);
  return match ? match[1] : null;
}

module.exports = {
  init(opts = {}) {
    config = {
      prefix: opts.uuidRoutePrefix || '/user',
      uuidResolver: typeof opts.uuidResolver === 'function'
        ? opts.uuidResolver
        : null,
      explicit: !!opts.uuidRoutePrefix || typeof opts.uuidResolver === 'function'
    };
  },

  applies,

  async isSuspicious(req) {
    const uid = extractUuid(req);
    if (!uid) return false;
    if (!isUuid(uid)) return true;

    if (config.uuidResolver) {
      try {
        const exists = await config.uuidResolver(uid, req);
        return !exists;
      } catch (err) {
        return false;
      }
    }

    return false;
  }
};
