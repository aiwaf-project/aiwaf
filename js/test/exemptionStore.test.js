const request = require('supertest');
const express = require('express');
const aiwaf = require('../index');
const exemptionStore = require('../lib/exemptionStore');
const db = require('../utils/db');

describe('exemptions DB integration', () => {
  afterAll(async () => {
    try {
      await db('ip_exemptions').del();
      await db('path_exemptions').del();
    } catch (err) {
      // noop
    }
    await db.destroy();
  });

  it('allows requests for DB-exempt IPs and paths', async () => {
    await exemptionStore.addIp('198.51.120.20', 'test');
    await exemptionStore.addPath('/admin', 'test');

    const app = express();
    app.use(express.json());
    app.use(aiwaf({
      staticKeywords: ['.php'],
      AIWAF_EXEMPTIONS_DB: true,
      WINDOW_SEC: 60,
      MAX_REQ: 1000,
      FLOOD_REQ: 2000
    }));
    app.get('/admin/wp-config.php', (req, res) => res.send('ok'));

    await request(app)
      .get('/admin/wp-config.php')
      .set('X-Forwarded-For', '198.51.120.20')
      .expect(200, 'ok');
  });

  it('initializes and clears both exemption tables', async () => {
    await exemptionStore.initialize();
    await exemptionStore.addIp('198.51.120.21', 'clear-test');
    await exemptionStore.addPath('/clear-test', 'clear-test');
    const deleted = await exemptionStore.clear();
    expect(deleted).toBeGreaterThanOrEqual(2);
  });

  it('exempts only the home page for /, configured or stored', async () => {
    const exemptions = require('../lib/exemptions');
    const exempt = path => exemptions.isExemptRequest('198.51.120.22', path);
    exemptions.init({ AIWAF_EXEMPT_PATHS: ['/'], AIWAF_EXEMPTIONS_DB: false });
    expect([await exempt('/'), await exempt('/admin'), await exempt('//')]).toEqual([true, false, false]);
    exemptions.init({ AIWAF_EXEMPT_PATHS: [''], AIWAF_EXEMPTIONS_DB: false });
    expect(await exempt('/')).toBe(false);
    await exemptionStore.initialize();
    await exemptionStore.clear();
    await exemptionStore.addPath('/', 'home');
    expect([await exemptionStore.isPathExempt('/'), await exemptionStore.isPathExempt('/admin')]).toEqual([true, false]);
    await exemptionStore.clear();
  });

  it('stores nested path exemptions independently of parent prefixes', async () => {
    await exemptionStore.initialize();
    await exemptionStore.clear();
    await exemptionStore.addPath('/api', 'parent');
    await exemptionStore.addPath('/api/admin', 'child');
    await exemptionStore.removePath('/api');
    expect(await exemptionStore.isPathExempt('/api')).toBe(false);
    expect(await exemptionStore.isPathExempt('/api/admin/users')).toBe(true);
  });
});
