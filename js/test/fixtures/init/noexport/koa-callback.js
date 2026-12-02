// Exports nothing: the Koa app serves through http.createServer(app.callback()), beside an
// unrelated app made later that never listens.
const http = require('http');
const Koa = require('koa');

const app = new Koa();
const routes = async (_ctx, next) => next();
routes.router = { stack: [{ path: '/served', methods: ['GET'], stack: [async ctx => { ctx.body = 'ok'; }] }] };
app.use(routes);
http.createServer(app.callback()).listen(3000);
const unused = new Koa();
unused.use(async (_ctx, next) => next());
