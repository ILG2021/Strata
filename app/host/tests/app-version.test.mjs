import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile, mkdtemp, mkdir, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { appVersionFrom } from '../server/app-version.mjs';

const here = fileURLToPath(new URL('../server', import.meta.url));

test('the shell passes the version; a bad value is ignored', () => {
  assert.equal(appVersionFrom({ env: { STRATA_APP_VERSION: '0.2.0-beta' }, here: '/nowhere/a/b' }), '0.2.0-beta');
  assert.equal(appVersionFrom({ env: { STRATA_APP_VERSION: ' 1.2.3 ' }, here: '/nowhere/a/b' }), '1.2.3');
  assert.equal(appVersionFrom({ env: { STRATA_APP_VERSION: 'latest' }, here: '/nowhere/a/b' }), 'dev');
  assert.equal(appVersionFrom({ env: {}, here: '/nowhere/a/b' }), 'dev');
});

test('in a checkout the same file the shell is built from is read, so there is one source', async () => {
  const toml = await readFile(join(here, '..', '..', 'desktop', 'src-tauri', 'Cargo.toml'), 'utf8');
  const declared = /^version\s*=\s*"([^"]+)"/m.exec(toml)[1];
  assert.equal(appVersionFrom({ env: {}, here }), declared);
  assert.notEqual(declared, '0.1.0', 'the app version is the product version, not the 0.1.0 placeholder');
  const dir = await mkdtemp(join(tmpdir(), 'strata-appver-'));
  try {
    await mkdir(join(dir, 'host', 'server'), { recursive: true });
    await mkdir(join(dir, 'desktop', 'src-tauri'), { recursive: true });
    await writeFile(join(dir, 'desktop', 'src-tauri', 'Cargo.toml'), '[package]\nname = "x"\nversion = "9.8.7-rc.1"\n');
    assert.equal(appVersionFrom({ env: {}, here: join(dir, 'host', 'server') }), '9.8.7-rc.1');
  } finally { await rm(dir, { recursive: true, force: true }); }
});

test('the sidebar and updates view format and display the release version badge (#6602)', async () => {
  const sidebar = await readFile(new URL('../src/app/Sidebar.tsx', import.meta.url), 'utf8');
  const updates = await readFile(new URL('../src/components/SettingsUpdates.tsx', import.meta.url), 'utf8');
  const helper = await readFile(new URL('../src/lib/app-version.ts', import.meta.url), 'utf8');
  assert.match(helper, /export function releaseVersionBadge\(/);
  assert.match(sidebar, /className="nav__version nav__rail-hide"/);
  assert.match(sidebar, /releaseVersionBadge\(/);
  assert.match(updates, /releaseVersionBadge\(/);
});

test('fork: About shows the app version the host passes with the native state, not Control\'s (the engine\'s 0.1.68.1)', async () => {
  const { build } = await import('esbuild');
  const out = await build({ stdin: { contents: "export * from './src/lib/app-version';", resolveDir: process.cwd() }, bundle: true, write: false, platform: 'node', format: 'esm' });
  const { appVersionFirst, appVersionLabel, releaseVersionBadge } = await import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);
  const native = { appVersion: '1.0.11', version: '0.1.68.1' };
  // the packaged app has no setup state: before, the label fell back to Control's version
  assert.equal(releaseVersionBadge(appVersionLabel(appVersionFirst(native, undefined), native.version)), 'v1.0.11');
  assert.equal(appVersionLabel(appVersionFirst({ version: '0.1.68.1' }, '1.0.11'), '0.1.68.1'), '1.0.11');
  assert.equal(appVersionLabel(appVersionFirst({ appVersion: ' ' }, 'dev'), '0.1.68.1'), '0.1.68.1');   // a source checkout: as before
  const host = await readFile(new URL('../server/native-control.mjs', import.meta.url), 'utf8');
  assert.match(host, /appVersion:thisAppVersion\(\),version:packaged\?\(control\.version\?\?null\)/);
  assert.ok((await readFile(new URL('../src/lib/update-check.ts', import.meta.url), 'utf8')).includes('appVersionFirst({ appVersion: ownAppVer || null }, setupAppVersion)'), 'update-check.ts (merged with the memoised hook of 0.2.28)');
  for (const f of ['../src/app/Sidebar.tsx', '../src/components/SettingsUpdates.tsx']) {
    assert.match(await readFile(new URL(f, import.meta.url), 'utf8'), /appVersionFirst\(native, useStore\(s => s\.setup\?\.app\.version\)\)/, f);
  }
});
