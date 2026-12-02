// Exports nothing: the Hapi server is found as the one whose listener server.start() starts.
const Hapi = require('@hapi/hapi');

const init = async () => {
  const server = Hapi.server({ port: 3000, host: 'localhost' });
  server.route({ method: 'GET', path: '/items/{id}', handler: request => ({ id: request.params.id }) });
  server.route({ method: 'POST', path: '/items', handler: request => ({ name: request.payload.name }) });
  await server.start();
  global.aiwafFixtureListened = true;
};
init();
