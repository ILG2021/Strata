// Fork: the page's content security policy and the retired offline mode (privacy audit 2026-11-24). The guard itself is upstream's (request-guard.test.mjs).
// Privacy audit 2026-11-24: who may talk to the host, the page's policy, and offline mode.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { contentSecurityPolicy } from '../server/request-guard.mjs';
import { readOffline } from '../server/network-mode.mjs';
import { controlEnvironment, runCli } from '../server/control-runtime.mjs';

test('the policy runs only the inline script of the built page and loads from the host alone', () => {
  const csp = contentSecurityPolicy('<script>\r\nlet a = 1;\r\n</script><script type="module" src="/x.js"></script>');
  assert.ok(csp.includes(`'sha256-${createHash('sha256').update('\nlet a = 1;\n').digest('base64')}'`));
  assert.doesNotMatch(csp, /script-src[^;]*unsafe-inline|unsafe-eval'(?<!wasm-unsafe-eval')|https:|\*/);
});

test('offline mode is retired: a file an older version wrote is ignored, and every download step keeps the download allowlist', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-offline-')), components = join(dir, 'components');
  try {
    mkdirSync(components, { recursive: true });
    writeFileSync(join(dir, 'network-mode.json'), JSON.stringify({ offline: true }));
    assert.equal(readOffline(components), false);
    assert.equal(controlEnvironment({}, { env: {}, components, acquire: true }).STRATA_EGRESS, 'allowlist');
    assert.equal(controlEnvironment({}, { env: {}, components }).STRATA_NO_ACQUIRE, '1', 'starting and serving still never download');
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('the installed app ignores variables that name another download place', () => {
  const env = { STRATA_PACKAGED: '1', HF_ENDPOINT: 'https://mirror.example', Strata_Update_Feed: 'https://x.example', HF_TOKEN: 't' };
  const got = controlEnvironment({}, { env, components: join(tmpdir(), 'strata-none', 'c') });
  assert.equal(got.HF_ENDPOINT, undefined); assert.equal(got.Strata_Update_Feed, undefined); assert.equal(got.HF_TOKEN, 't');
});
