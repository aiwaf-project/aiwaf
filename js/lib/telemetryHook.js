'use strict';

// Reports each `aiwaf init` / `aiwaf manifest` run to the optional aiwaf-telemetry package.
//
// Nothing happens unless aiwaf-telemetry is installed. When it is, the first run in a terminal
// asks whether to send reports (never in CI, and never again once answered), and every run after
// that sends one report when the operator said yes: the outcome, the step that failed, the number
// of routes, and how many have incomplete inputs with their reason codes. The manifest's paths,
// files and reason details are never sent. A failure here never affects init.

const path = require('path');
const { version } = require('../package.json');
const RUNTIME_RULES = new Set(['blocklist', 'geo_block', 'ip_keyword_block', 'rate_limit',
  'ai_anomaly', 'honeypot', 'uuid_tamper', 'header_validation', 'method_validation',
  'injection_risk', 'sql_injection', 'native_pipeline']);
let runtimeTelemetry;

function runtimeClient(framework = 'express', aiwafMode, storageBackend) {
  if (runtimeTelemetry === undefined) {
    runtimeTelemetry = loadClient();
    try {
      let frameworkVersion;
      const packages = { express: 'express', koa: 'koa', nestjs: '@nestjs/core',
        nextjs: 'next', adonis: '@adonisjs/core', hapi: '@hapi/hapi', fastify: 'fastify' };
      if (packages[framework]) {
        try { frameworkVersion = require(`${packages[framework]}/package.json`).version; } catch (_) { /* optional */ }
      }
      runtimeTelemetry?.configure({ aiwafVersion: version, framework, frameworkVersion, aiwafMode, storageBackend,
        packageRoot: path.join(__dirname, '..') });
    } catch (_) { runtimeTelemetry = null; }
  } else if (runtimeTelemetry && (aiwafMode || storageBackend)) {
    try { runtimeTelemetry.configure({ aiwafMode, storageBackend }); } catch (_) { /* optional */ }
  }
  return runtimeTelemetry;
}

function countRuntimeRule(rule, mode = 'block', framework = 'express') {
  if (!RUNTIME_RULES.has(rule) || !['block', 'monitor'].includes(mode)) return;
  try { runtimeClient(framework)?.countRule(rule, 1, mode); } catch (_) { /* never affects a request */ }
}

function reportRuntimeException(error, framework = 'express') {
  try { runtimeClient(framework)?.reportException(error); } catch (_) { /* never affects a request */ }
}

function addRuntimeExemption(mode = require('./profiles').monitoring() ? 'monitor' : 'block') {
  try { runtimeClient()?.addExemptions(1, mode); } catch (_) { /* never affects storage */ }
}

function loadClient(load = require) {
  try {
    return load('aiwaf-telemetry');
  } catch (_) {
    return null;
  }
}

/** [routes, routes whose inputs list is incomplete, reason code -> routes]. */
function manifestCounts(manifest) {
  const routes = manifest && typeof manifest === 'object' ? manifest.routes : null;
  if (!routes || typeof routes !== 'object' || Array.isArray(routes)) return [0, 0, {}];
  let incomplete = 0;
  const reasons = {};
  for (const entry of Object.values(routes)) {
    if (!entry || typeof entry !== 'object') continue;
    if (entry.inputs_complete === false) incomplete += 1;
    const codes = new Set((Array.isArray(entry.inputs_incomplete) ? entry.inputs_incomplete : [])
      .map(reason => reason && typeof reason === 'object' ? reason.code : null)
      .filter(code => typeof code === 'string'));
    for (const code of codes) reasons[code] = (reasons[code] || 0) + 1;
  }
  return [Object.keys(routes).length, incomplete, reasons];
}

/** Asks for consent if needed, then sends this run's report. Resolves; never rejects. */
async function finishInit(command, run, exitCode, telemetry = loadClient()) {
  if (!telemetry) return;
  try {
    if (!(await telemetry.askConsent())) return;
    telemetry.configure({ aiwafVersion: version, framework: run.framework || undefined, packageRoot: path.join(__dirname, '..') });
    // Errors loading the user's app or reading the arguments aren't AIWAF crashes.
    const aiwafStep = !['usage', 'app_load_failed', 'no_app'].includes(run.stage);
    if (run.error && aiwafStep && !['AuditError', 'EmptyManifestError'].includes(run.error.name)) telemetry.reportException(run.error);
    const [routeCount, incompleteRoutes, incompleteReasons] = manifestCounts(run.manifest);
    const ok = exitCode === 0;
    telemetry.reportInit({ command, outcome: ok ? 'ok' : 'failed', failure: ok ? null : run.stage, routeCount, incompleteRoutes, incompleteReasons });
    await telemetry.flush();
  } catch (_) { /* never affects init */ }
}

module.exports = { loadClient, manifestCounts, finishInit, runtimeClient, countRuntimeRule, reportRuntimeException, addRuntimeExemption, RUNTIME_RULES };
