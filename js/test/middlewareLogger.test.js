const middlewareLogger = require('../lib/middlewareLogger');

describe('middlewareLogger module contract', () => {
  test('exports lifecycle, attachment, and block helpers', () => {
    expect(middlewareLogger.init).toEqual(expect.any(Function));
    expect(middlewareLogger.attach).toEqual(expect.any(Function));
    expect(middlewareLogger.markBlocked).toEqual(expect.any(Function));
  });
});

test('client values that a spreadsheet would run are logged as text', () => {
  const fs = require('fs');
  const os = require('os');
  const path = require('path');
  const { EventEmitter } = require('events');
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'aiwaf-log-cells-'));
  const csvPath = path.join(dir, 'requests.csv');
  try {
    middlewareLogger.init({ AIWAF_MIDDLEWARE_LOGGING: true, AIWAF_MIDDLEWARE_LOG_CSV: true,
      AIWAF_MIDDLEWARE_LOG_CSV_PATH: csvPath });
    const res = new EventEmitter();
    res.statusCode = 200;
    middlewareLogger.attach({ method: 'GET', path: '/=1+2', headers: { 'user-agent': '=HYPERLINK("http://example.invalid";"x")' } },
      res, { ip: '-' });
    res.emit('finish');
    const row = fs.readFileSync(csvPath, 'utf8').split('\n')[1];
    expect(row).toContain(`"'=HYPERLINK(""http://example.invalid"";""x"")"`);
    expect(row).toContain(',-,GET,/=1+2,200,');
  } finally {
    middlewareLogger.init({});
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
