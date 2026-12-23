// The Node.js side of the cases both Rust pipelines run: tests/fixtures/pipeline_cases.json.
if (process.env.AIWAF_NATIVE_TEST_MODULE) {
  jest.doMock(require.resolve('aiwaf-wasm'), () => require(process.env.AIWAF_NATIVE_TEST_MODULE));
}
const shared = require('../../tests/fixtures/pipeline_cases.json');
const START = 1000;
let wasm;
beforeAll(async () => { wasm = await require('../lib/wasmAdapter').loadWasm(); });

function statuses(testCase) {
  const engine = new wasm.NativeRequestPipeline(JSON.stringify({ exempt_paths: [], ...testCase.profile }));
  return testCase.requests.map(given => {
    const request = { ...shared.defaults.request, ...given };
    const now = START + request.at;
    const decision = JSON.parse(engine.begin(JSON.stringify({
      ip: request.ip, path: request.path, method: request.method,
      headers: { ...(request.bare ? {} : shared.defaults.browser), ...request.headers },
      query: request.query, body: request.body, now, country: request.country,
      authenticated: request.authenticated, exists: request.exists, disabled: request.disabled || [],
      payload_exhausted: !!request.exhausted,
      ...(request.rate ? { rate: request.rate } : {}), ...(request.crawler ? { crawler: request.crawler } : {})
    })));
    const sent = decision.status || request.app;
    engine.finish(decision.context, sent, 1, now);
    return sent;
  });
}

test('the pipeline checks bodies as the regular check does', () => {
  const engine = new wasm.NativeRequestPipeline('{}');
  const sql = require('../../tests/fixtures/sql_injection_cases.json');
  const rce = require('../../tests/fixtures/rce_cases.json');
  const values = [...sql.attacks, ...rce.attacks.map(([value]) => value), ...sql.ordinary, ...rce.ordinary,
    ...require('../../tests/fixtures/ordinary_text.json').values];
  for (const value of values) {
    for (const body of [value, { q: value }, [1, [value]], { d: JSON.stringify({ q: value }) }]) {
      const bytes = Buffer.from(typeof body === 'string' ? body : JSON.stringify(body));
      const regular = JSON.parse(wasm.sql_inspect(Buffer.alloc(0), bytes, 65536));
      const native = JSON.parse(engine.inspect_payload(JSON.stringify(['', body, null])));
      // Only native mode refuses a zero byte whatever else is in the text.
      if (native?.rule !== 'content_nul_byte') expect([body, native]).toEqual([body, regular]);
    }
  }
});

test.each(shared.cases.map(testCase => [`${testCase.group}: ${testCase.name}`, testCase]))('%s', (_, testCase) => {
  const expected = testCase.expected || testCase.node;
  if (expected === 'invalid profile') expect(() => statuses(testCase)).toThrow('Invalid native limits');
  else expect(statuses(testCase)).toEqual(expected);
});
