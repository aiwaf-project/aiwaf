// A boolean the query string schema declares, which the handler reads as text: the declared type
// holds at the query for that method, whatever the code's reading says.
const fastify = require('fastify')();

fastify.get('/items', {
  schema: { querystring: { type: 'object', properties: { archived: { type: 'boolean' }, q: { type: 'string' } }, additionalProperties: false } }
}, async request => ({ archived: request.query.archived === 'true', q: request.query.q }));
fastify.post('/items', {
  schema: { body: { type: 'object', properties: { archived: { type: 'string' } }, additionalProperties: false } }
}, async request => ({ archived: request.body.archived }));
fastify.get('/only', {
  schema: { querystring: { type: 'object', properties: { archived: { type: 'boolean' } }, additionalProperties: false } }
}, async request => ({ archived: String(request.query.archived) }));
module.exports = fastify;
