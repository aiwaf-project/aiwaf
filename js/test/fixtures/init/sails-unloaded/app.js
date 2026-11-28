// A Sails app exported before it's loaded: init loads it (config and routes) without lifting it.
const http = require('http');
const sails = {
  config: {},
  lift() { throw new Error('init should load, not lift'); },
  lower(done) { if (done) done(); },
  load(_options, done) {
    this.config = { appPath: __dirname, routes: { 'GET /ready': 'UserController.ready' } };
    done();
  }
};
// And a server whose listen callback reads the address it was given.
const server = http.createServer();
server.listen({ port: 4321 }, () => { sails.port = server.address().port; });
module.exports = sails;
