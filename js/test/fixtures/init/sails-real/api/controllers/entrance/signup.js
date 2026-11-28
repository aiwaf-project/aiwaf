module.exports = {
  inputs: { email: { type: 'string', required: true }, age: { type: 'number', isInteger: true } },
  exits: { success: { statusCode: 201 } },
  fn: async function ({ email, age }) {
    return { email, age };
  }
};
