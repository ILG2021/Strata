// Fork: StrataFork, its engine and Control are one package, installed and updated by hand (the owner distributes the installer). Nothing checks a
// release, nothing downloads an update, and the engine that runs is the one the installer shipped.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { MANUAL_UPDATES } from '../server/manual-updates.mjs';

const read = p => readFileSync(new URL(p, import.meta.url), 'utf8').replace(/\r\n/g, '\n');
const index = read('../server/index.mjs'), native = read('../server/native-control.mjs'), runtime = read('../server/control-runtime.mjs');

test('the update check answers that updates are installed by hand, before any other path can reach a release', () => {
  const check = index.indexOf("if (path === '/api/updates/check' && method === 'GET') return error(res, 410, MANUAL_UPDATES);");
  assert.ok(check > 0);
  assert.ok(check < index.indexOf('checkAppUpdates({'), 'nothing after it asks the app updater');
  assert.ok(check < index.indexOf('checkUpdates({'), 'nothing after it asks the GitHub releases');
  assert.match(MANUAL_UPDATES, /install the new StrataFork version/);
});

test('every component job (engine or Control update, rollback, an engine file) is refused, first thing', () => {
  assert.match(native, /function operation\(kind,args=\{\}\)\{if\(COMPONENT_KINDS\.includes\(kind\)\)throw new Error\(MANUAL_UPDATES\);/);
  assert.match(native, /const COMPONENT_KINDS=\['update-engine','update-strata','rollback','install-engine-file'\];/);
  assert.match(index, /'\/api\/engines\/use' \|\| path === '\/api\/engines\/remove'\) && method === 'POST' && process\.env\.STRATA_PACKAGED === '1'\) return error\(res, 409, MANUAL_UPDATES\)/);
  assert.match(index, /'\/api\/engine\/from-file' && method === 'POST' && process\.env\.STRATA_PACKAGED === '1'\) return error\(res, 409, MANUAL_UPDATES\)/);
});

test('the packaged app runs its own Control, never one a component update left behind', () => {
  assert.match(runtime, /const updated = env\.STRATA_PACKAGED === '1' \? null : updatedControlDirectory\(/);
});

test('the desktop shell has no updater plugin and no update endpoint', () => {
  const main = read('../../desktop/src-tauri/src/main.rs'), conf = JSON.parse(read('../../desktop/src-tauri/tauri.conf.json'));
  assert.doesNotMatch(main, /tauri_plugin_updater::|updater::start|^mod updater;/m);
  assert.equal(conf.plugins?.updater, undefined);
});
