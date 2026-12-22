if (process.env.AIWAF_NATIVE_TEST_MODULE) {
  // Jest can't import the bundler build's WASM assets: load the generated CommonJS bindings.
  jest.doMock(require.resolve('aiwaf-wasm'), () => require(process.env.AIWAF_NATIVE_TEST_MODULE));
}
const fastifyFactory = require('fastify');
const aiwafFastify = require('../lib/fastifyPlugin');

process.env.NODE_ENV = 'test';

const testCache = (() => {
  const store = new Map();
  return {
    async get(key) {
      return store.has(key) ? store.get(key) : null;
    },
    async set(key, val) {
      store.set(key, val);
    }
  };
})();

async function buildServer(opts = {}) {
  const fastify = fastifyFactory();
  fastify.register(aiwafFastify, {
    cache: testCache,
    WINDOW_SEC: 60,
    MAX_REQ: 1000,
    FLOOD_REQ: 2000,
    ...opts
  });

  fastify.get('/safe', async () => ({ ok: true }));
  fastify.post('/safe', async () => ({ ok: true }));
  return fastify;
}

describe('AIWAF Fastify plugin', () => {
  it('blocks SQL login payloads after Fastify parses the body', async () => {
    const fastify = await buildServer({ AIWAF_WASM_VALIDATION: false, AIWAF_MIDDLEWARES: ['ip_keyword_block'] });
    const result = await fastify.inject({ method: 'POST', url: '/safe',
      headers: { 'x-forwarded-for': '93.184.217.10' }, payload: { email: "admin'--", password: 'x' } });
    expect(result.statusCode).toBe(403);
    expect(result.json().error).toBe('sql_breakout_single_quote');
    await fastify.close();
  });
  it('implements the response send contract', async () => {
    jest.resetModules();
    jest.doMock('../lib/wafMiddleware', () => () => (_req, res, next) => {
      res.send('adapter-send');
      next();
    });
    const plugin = require('../lib/fastifyPlugin');
    let hook;
    plugin({ addHook: (name, fn) => { if (name === 'onRequest') hook = fn; } }, {}, jest.fn());
    const reply = { raw: { on: jest.fn(), statusCode: 200 }, send: jest.fn(), sent: false };
    await hook({ raw: {} }, reply);
    expect(reply.send).toHaveBeenCalledWith('adapter-send');
    jest.dontMock('../lib/wafMiddleware');
  });

  it('leaves /user/:name routes alone by default, and checks the prefix the app sets', async () => {
    for (const [native, ip] of [[false, '198.51.100.31'], [undefined, '198.51.100.32']]) {
      const fastify = await buildServer(native === false ? { AIWAF_NATIVE_PIPELINE: false } : {});
      fastify.get('/user/:name', async request => ({ name: request.params.name }));
      const res = await fastify.inject({ method: 'GET', url: '/user/alice', headers: { 'x-forwarded-for': ip } });
      expect(res.statusCode).toBe(200);
      await fastify.close();
    }
    const fastify = await buildServer({ uuidRoutePrefix: '/account', AIWAF_NATIVE_PIPELINE: false });
    fastify.get('/account/:uuid', async () => ({ ok: true }));
    const res = await fastify.inject({ method: 'GET', url: '/account/not-a-uuid', headers: { 'x-forwarded-for': '198.51.100.33' } });
    expect(res.statusCode).toBe(403);
    await fastify.close();
  });

  it('never lets learned keywords block a route named after one', async () => {
    const fastify = await buildServer({ AIWAF_NATIVE_PIPELINE: false, dynamicTopN: 2 });
    fastify.get('/backup/:id', async () => ({ ok: true }));
    for (let i = 0; i < 5; i++) {
      await fastify.inject({ method: 'GET', url: `/backup/x/${i}`, headers: { 'x-forwarded-for': `198.51.100.${40 + i}` } });
    }
    await new Promise(resolve => setTimeout(resolve, 100));
    const res = await fastify.inject({ method: 'GET', url: '/backup/42', headers: { 'x-forwarded-for': '198.51.100.49' } });
    expect(res.statusCode).toBe(200);
    await fastify.close();
  });

  it('allows safe requests', async () => {
    const fastify = await buildServer();
    const res = await fastify.inject({
      method: 'GET',
      url: '/safe',
      headers: { 'x-forwarded-for': '198.51.100.10' }
    });
    expect(res.statusCode).toBe(200);
    await fastify.close();
  });

  it('blocks static keyword paths', async () => {
    const fastify = await buildServer({ staticKeywords: ['.php'] });
    const res = await fastify.inject({
      method: 'GET',
      url: '/wp-config.php',
      headers: { 'x-forwarded-for': '198.51.100.11' }
    });
    expect(res.statusCode).toBe(403);
    expect(res.json()).toEqual({ error: 'blocked' });
    await fastify.close();
  });

  it('enforces method policy when enabled', async () => {
    const fastify = await buildServer({
      AIWAF_METHOD_POLICY_ENABLED: true,
      AIWAF_ALLOWED_METHODS: ['GET']
    });
    const res = await fastify.inject({
      method: 'POST',
      url: '/safe',
      headers: { 'x-forwarded-for': '198.51.100.12' }
    });
    expect(res.statusCode).toBe(405);
    expect(res.json()).toEqual({ error: 'blocked' });
    await fastify.close();
  });

  it('enforces header validation requirements', async () => {
    const fastify = await buildServer({
      AIWAF_HEADER_VALIDATION: true,
      AIWAF_REQUIRED_HEADERS: ['x-required-security-header']
    });
    const res = await fastify.inject({
      method: 'GET',
      url: '/safe',
      headers: { 'x-forwarded-for': '198.51.100.13' }
    });
    expect(res.statusCode).toBe(403);
    expect(res.json()).toEqual({ error: 'blocked' });
    await fastify.close();
  });

  it('rate limits repeated requests', async () => {
    const fastify = await buildServer({
      WINDOW_SEC: 60,
      MAX_REQ: 1,
      FLOOD_REQ: 2
    });
    const headers = {
      'x-forwarded-for': '198.51.100.14',
      accept: 'application/json'
    };

    const first = await fastify.inject({ method: 'GET', url: '/safe', headers });
    expect(first.statusCode).toBe(200);

    const second = await fastify.inject({ method: 'GET', url: '/safe', headers });
    expect(second.statusCode).toBe(429);
    expect(second.json()).toEqual({ error: 'too_many_requests' });
    await fastify.close();
  });
});
