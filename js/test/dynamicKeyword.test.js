const mockDynamicKeywordStore = {
  initialize: jest.fn(async () => {}),
  list: jest.fn(async () => [{ keyword: 'admin', count: 5 }]),
  increment: jest.fn(async () => {}),
  clear: jest.fn(async () => 0)
};

jest.mock('../lib/dynamicKeywordStore', () => mockDynamicKeywordStore);

const dynamicKeyword = require('../lib/dynamicKeyword');

describe('dynamicKeyword integration', () => {
  it('hydrates counts from store and increments on learn', async () => {
    dynamicKeyword.init({ dynamicTopN: 3 });

    await new Promise(resolve => setTimeout(resolve, 0));

    const match = dynamicKeyword.check('/admin/settings');
    expect(match).toBe('admin');

    dynamicKeyword.learn('/admin/dashboard');
    expect(mockDynamicKeywordStore.increment).toHaveBeenCalledWith('admin');
  });
});

test('keyword learning takes only scan words, never route or normal words', () => {
  const dynamicKeyword = require('../lib/dynamicKeyword');
  const anomalyDetector = require('../lib/anomalyDetector');
  const spy = jest.spyOn(dynamicKeyword, 'learnSegments').mockImplementation(() => {});
  try {
    const opts = { AIWAF_ENABLE_KEYWORD_LEARNING: true };
    anomalyDetector.maybeLearnKeyword('/invoices/db/backup/admin/mysql', 404, opts, new Set(['invoices', 'mysql']));
    expect(spy).toHaveBeenCalledTimes(1);
    expect(spy).toHaveBeenCalledWith(['backup']);
    spy.mockClear();
    anomalyDetector.maybeLearnKeyword('/invoices/db/0', 404, opts, new Set(['invoices']));
    expect(spy).not.toHaveBeenCalled();
  } finally {
    spy.mockRestore();
  }
});

test('a learned keyword that is a route word is skipped, and others still match', () => {
  const dynamicKeyword = require('../lib/dynamicKeyword');
  dynamicKeyword.init({ dynamicTopN: 0 });
  dynamicKeyword.learnSegments(['invoices', 'backup']);
  expect(dynamicKeyword.check('/invoices/42')).toBe('invoices');
  expect(dynamicKeyword.check('/invoices/42', new Set(['invoices']))).toBe(null);
  expect(dynamicKeyword.check('/invoices/backup', new Set(['invoices']))).toBe('backup');
});
