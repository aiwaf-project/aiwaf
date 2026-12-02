// Exports nothing: the Fastify instance is found as the one serving the server listen() starts.
const fastify = require('fastify')();

fastify.get('/health', async () => ({ ok: true }));
fastify.post('/orders', async request => ({ sku: request.body.sku }));
fastify.listen({ port: 3000 }).then(() => { global.aiwafFixtureListened = true; });
