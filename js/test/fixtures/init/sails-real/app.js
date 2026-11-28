// A real Sails app, lifted by an exported async factory: init has to let lift() finish without
// binding a port, then read the routes, the controller actions and the inline handlers.
const sails = require('sails');

module.exports = async () => {
  await new Promise((resolve, reject) => sails.lift({
    appPath: __dirname,
    port: 1337,
    environment: 'development',
    log: { level: 'error' },
    // Routes given to lift() itself, with an inline handler.
    routes: { 'GET /health': (req, res) => res.json({ verbose: req.query.verbose === '1' }) },
    hooks: { grunt: false, views: false, orm: false, sockets: false, pubsub: false, i18n: false, session: false, blueprints: false, security: false }
  }, error => (error ? reject(error) : resolve())));
  return sails;
};
