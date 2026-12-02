// Exports nothing and never listens: the instance it made is still the app.
const Fastify = require('fastify');

const app = Fastify({ logger: false });
app.get('/later', async () => ({ ok: true }));
