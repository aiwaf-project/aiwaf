const { loginPathPrefixes } = require('./honeypotDefaults');

let config = {
  field: undefined,
  minFormTimeMs: 0,
  maxPageTimeMs: 3600 * 1000,
  loginPathPrefixes: [...loginPathPrefixes],
  postOnlySuffixes: [
    '/create/',
    '/submit/',
    '/upload/',
    '/delete/',
    '/process/'
  ],
  allowedMethods: ['GET', 'POST', 'HEAD', 'OPTIONS'],
  methodPolicyEnabled: false
};

const lastGetByKey = new Map();
// Page loads remembered at once; past this, the oldest are forgotten (that page goes untimed).
const MAX_TRACKED_PAGES = 100000;

// Keyed by address and page: a page load says nothing about how fast a form on another page was
// filled in, so an API call after it isn't a form submitted too quickly.
function getKey(ip, path) {
  const page = String(path || '').split(/[?#]/, 1)[0].replace(/\/+$/, '').toLowerCase() || '/';
  return `${ip || 'unknown'}|${page}`;
}

// Only an HTML form post is timed, as PHP and Python time it: a JSON or other API call isn't a
// form someone fills in. It's timed against the page it came from: its Referer, else its path.
function isFormPost(req) {
  const media = String(req.headers?.['content-type'] || '').split(';', 1)[0].trim().toLowerCase();
  return media === 'application/x-www-form-urlencoded' || media === 'multipart/form-data';
}
function formPage(req, path) {
  const referer = String(req.headers?.referer || '');
  if (!referer) return path;
  try { return new URL(referer, 'http://referer.invalid').pathname || path; } catch (_) { return path; }
}

function isLoginPath(path) {
  const pathLower = String(path || '').toLowerCase();
  return config.loginPathPrefixes.some(prefix => pathLower.startsWith(prefix));
}

function isObviousPostOnly(path) {
  const pathLower = String(path || '').toLowerCase();
  return config.postOnlySuffixes.some(suffix => pathLower.endsWith(suffix));
}

module.exports = {
  init(opts = {}) {
    config = {
      field: opts.HONEYPOT_FIELD,
      minFormTimeMs: Math.max(0, Number(opts.AIWAF_MIN_FORM_TIME || 0) * 1000),
      maxPageTimeMs: Math.max(0, Number(opts.AIWAF_MAX_PAGE_TIME || 3600) * 1000),
      loginPathPrefixes: (opts.AIWAF_LOGIN_PATH_PREFIXES || loginPathPrefixes).map(p => String(p)),
      postOnlySuffixes: (opts.AIWAF_POST_ONLY_SUFFIXES || config.postOnlySuffixes).map(p => String(p)),
      allowedMethods: (opts.AIWAF_ALLOWED_METHODS || config.allowedMethods).map(m => String(m).toUpperCase()),
      methodPolicyEnabled: opts.AIWAF_METHOD_POLICY_ENABLED === true
    };
  },

  evaluate(req, ip, path) {
    const method = String(req.method || 'GET').toUpperCase();
    let key = getKey(ip, path);

    if (config.methodPolicyEnabled && !config.allowedMethods.includes(method)) {
      return { triggered: true, reason: `method_not_allowed:${method}`, statusCode: 405, errorCode: 'blocked' };
    }

    if (method === 'GET') {
      if (config.methodPolicyEnabled && isObviousPostOnly(path)) {
        return { triggered: true, reason: `get_post_only:${path}`, statusCode: 405, errorCode: 'blocked' };
      }
      // Moved to the end, so the map stays in load order and the oldest page goes first.
      lastGetByKey.delete(key);
      lastGetByKey.set(key, Date.now());
      while (lastGetByKey.size > MAX_TRACKED_PAGES) lastGetByKey.delete(lastGetByKey.keys().next().value);
      return { triggered: false };
    }

    if (config.field && req.body && req.body[config.field]) {
      return { triggered: true, reason: 'honeypot_field' };
    }

    if (method === 'POST' && isFormPost(req) && (config.minFormTimeMs > 0 || config.maxPageTimeMs > 0)) {
      key = getKey(ip, formPage(req, path));
      const lastGet = lastGetByKey.get(key);
      if (lastGet) {
        const elapsed = Date.now() - lastGet;
        const minTime = isLoginPath(path) ? Math.min(config.minFormTimeMs, 100) : config.minFormTimeMs;

        if (minTime > 0 && elapsed < minTime) {
          return { triggered: true, reason: 'honeypot_too_fast' };
        }

        if (config.maxPageTimeMs > 0 && elapsed > config.maxPageTimeMs) {
          lastGetByKey.delete(key);
          return { triggered: true, reason: 'honeypot_too_slow', statusCode: 409, errorCode: 'page_expired' };
        }
      }
    }

    return { triggered: false };
  }
};
