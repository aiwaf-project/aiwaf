const createExpressMiddleware = require('./wafMiddleware');
const { decodedPath } = require('./routeRisks');

function createExpressLikeResponse(reply) {
  const raw = reply.raw;
  const res = {
    raw,
    locals: {},
    on: (...args) => raw.on(...args),
    get statusCode() {
      return raw.statusCode;
    },
    set statusCode(code) {
      raw.statusCode = code;
    },
    status(code) {
      res.statusCode = code;
      reply.code(code);
      return res;
    },
    json(payload) {
      reply.type('application/json').send(payload);
      return res;
    },
    send(payload) {
      reply.send(payload);
      return res;
    }
  };
  return res;
}

function fastifyPlugin(fastify, opts = {}, done) {
  require('./telemetryHook').runtimeClient('fastify');
  const middleware = createExpressMiddleware(opts);

  // Routes registered after aiwaf, with their schemas, for generateFrameworkManifest('fastify', app).
  if (!fastify.hasDecorator || !fastify.hasDecorator('aiwafRoutes')) {
    if (fastify.decorate) fastify.decorate('aiwafRoutes', []);
  }
  // The route paths, for the words keyword learning leaves alone; rebuilt when routes are added.
  let routePathCache = { count: -1, paths: [] };
  const routePaths = () => {
    const list = Array.isArray(fastify.aiwafRoutes) ? fastify.aiwafRoutes : [];
    if (list.length !== routePathCache.count) {
      routePathCache = { count: list.length, paths: list.map(route => route.url || route.path).filter(Boolean) };
    }
    return routePathCache.paths;
  };
  // The path as Fastify's router reads it, for the route checks.
  const servedPath = url => {
    const router = { ...fastify.initialConfig, ...fastify.initialConfig?.routerOptions };
    const sent = String(url || '/').replace(/^[a-z][a-z\d+.-]*:\/\/[^/?#]*/i, '') || '/';
    const path = decodedPath(sent.split(router.useSemicolonDelimiter ? /[?#;]/ : /[?#]/)[0]);
    return router.ignoreDuplicateSlashes ? path.replace(/\/{2,}/g, '/') : path;
  };
  // With the plugin scope each route is registered in, whose schemas its $refs name.
  fastify.addHook('onRoute', function recordRoute(route) {
    if (Array.isArray(fastify.aiwafRoutes)) fastify.aiwafRoutes.push({ ...route, [Symbol.for('aiwaf.fastify.routeOwner')]: this });
  });

  if (middleware.ready) {
    // Parsed bodies are available here; do not reject/inspect an unparsed stream onRequest.
    fastify.addHook('preValidation', async (request, reply) => {
      const native = await middleware.ready;
      const req = request.raw;
      req.ip = request.ip; req.body = request.body; req.query = request.query;
      req.path = String(req.url || '/').split('?')[0]; req.params = request.params; req.aiwafRoutePaths = routePaths();
      req.aiwafServedPath = servedPath(req.url);
      await native(req, createExpressLikeResponse(reply), error => { if (error) throw error; });
      if (reply.sent) return reply;
    });
    fastify.addHook('onClose', async () => (await middleware.ready).close());
    middleware.ready.then(() => done(), done);
    return;
  }

  fastify.addHook('onRequest', async (request, reply) => {
    const res = createExpressLikeResponse(reply);
    request.raw.params = request.params;
    request.raw.aiwafRoutePaths = routePaths();
    await middleware(request.raw, res, () => {});

    if (reply.sent) {
      return reply;
    }
  });

  fastify.addHook('preValidation', async (request, reply) => {
    const finding = await middleware.inspectPayload({
      headers: request.headers, ip: request.ip, url: request.raw.url, aiwafServedPath: servedPath(request.raw.url),
      body: request.body, query: request.query, aiwafRoute: request.raw.aiwafRoute
    });
    if (finding) return reply.code(finding.status).send({ error: finding.rule });
  });

  done();
}

fastifyPlugin[Symbol.for('skip-override')] = true;

module.exports = fastifyPlugin;
