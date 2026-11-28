// Controller actions, an actions2 action, and inline handlers.
module.exports.routes = {
  'GET /users': 'UserController.find',
  'POST /users': { controller: 'UserController', action: 'create' },
  'POST /signup': 'entrance/signup',
  'GET /ping': function (req, res) {
    return res.json({ q: req.query.q, page: parseInt(req.query.page, 10) });
  },
  'POST /notes': async (req, res) => res.json({ title: req.body.title }),
  '/echo': { fn: (req, res) => res.json({ word: req.param('word') }) }
};
