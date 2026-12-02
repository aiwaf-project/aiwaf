// Exports nothing: the Koa app is found through the handler app.listen() serves.
const Koa = require('koa');

const app = new Koa();
const routes = async (_ctx, next) => next();
routes.router = { stack: [
  { path: '/items/:id', methods: ['HEAD', 'GET'], stack: [async ctx => { ctx.body = { id: ctx.params.id }; }] },
  { path: '/items', methods: ['POST'], stack: [async ctx => { ctx.body = { name: ctx.request.body.name }; }] }
] };
app.use(routes);
app.listen(3000);
