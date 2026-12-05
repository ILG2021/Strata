// Fork: the packaged host reaches this computer only (server/egress-guard.mjs). Each case runs in its own node process so the
// guard (it patches net / dgram for the whole process) never touches the rest of the suite. Nothing here reaches the internet:
// a refused connection is refused before any name lookup.
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { join } from 'node:path';
import { isThisComputer, connectTarget, shouldGuard } from '../server/egress-guard.mjs';

const guard = pathToFileURL(join(import.meta.dirname, '..', 'server', 'egress-guard.mjs')).href;
const run = (body, env = {}) => execFileSync(process.execPath, ['--input-type=module', '-e', `import { installEgressGuard } from ${JSON.stringify(guard)}; installEgressGuard({ force: true });\n${body}`],
  { encoding: 'utf8', env: { ...process.env, ...env }, timeout: 30000 }).trim();

test('this computer: loopback names and addresses, nothing else', () => {
  for (const h of [undefined, '', 'localhost', 'LOCALHOST', 'ipc.localhost', '127.0.0.1', '127.8.9.10', '::1', '[::1]', '::ffff:127.0.0.1', '0.0.0.0']) assert.equal(isThisComputer(h), true, String(h));
  for (const h of ['huggingface.co', 'api.github.com', '8.8.8.8', '1.1.1.1', '2606:4700::1111', 'localhost.evil.com', '127.0.0.1.nip.io']) assert.equal(isThisComputer(h), false, h);
});

test('the target of every connect form', () => {
  assert.deepEqual(connectTarget([{ host: 'a.com', port: 443 }]), { host: 'a.com', port: 443 });
  assert.deepEqual(connectTarget([443, 'a.com']), { host: 'a.com', port: 443 });
  assert.deepEqual(connectTarget([8080]), { host: undefined, port: 8080 });
  assert.equal(connectTarget([{ path: '\\\\.\\pipe\\x' }]), null);
  assert.equal(connectTarget(['/tmp/sock']), null);
});

test('on in the packaged app only, and STRATA_HOST_EGRESS=open turns it off', () => {
  assert.equal(shouldGuard({ STRATA_PACKAGED: '1' }), true);
  assert.equal(shouldGuard({}), false);
  assert.equal(shouldGuard({ STRATA_PACKAGED: '1', STRATA_HOST_EGRESS: 'open' }), false);
});

test('fetch, https and a raw socket to the internet are refused; this computer still answers', () => {
  const out = run(`
    import http from 'node:http'; import https from 'node:https'; import net from 'node:net';
    const results = [];
    try { await fetch('https://huggingface.co/'); results.push('fetch:open'); } catch (e) { results.push('fetch:' + (e.cause?.code ?? e.code)); }
    await new Promise(r => { const q = https.get('https://api.github.com/', () => { results.push('https:open'); r(); }); q.on('error', e => { results.push('https:' + e.code); r(); }); });
    await new Promise(r => { const s = net.connect(53, '8.8.8.8'); s.on('connect', () => { results.push('net:open'); s.destroy(); r(); }); s.on('error', e => { results.push('net:' + e.code); r(); }); });
    const srv = http.createServer((q, s) => s.end('ok')); await new Promise(r => srv.listen(0, '127.0.0.1', r));
    const local = await (await fetch('http://127.0.0.1:' + srv.address().port + '/')).text(); results.push('local:' + local); srv.close();
    console.log(results.join(' '));
  `);
  assert.equal(out, 'fetch:STRATA_EGRESS_REFUSED https:STRATA_EGRESS_REFUSED net:STRATA_EGRESS_REFUSED local:ok');
});

test('UDP to the internet is refused', () => {
  const out = run(`
    import dgram from 'node:dgram';
    const s = dgram.createSocket('udp4');
    s.send(Buffer.from('x'), 53, '8.8.8.8', e => { console.log(e?.code ?? 'sent'); s.close(); });
  `);
  assert.equal(out, 'STRATA_EGRESS_REFUSED');
});

test('the host loads the guard before anything else', () => {
  const lines = readFileSync(join(import.meta.dirname, '..', 'server', 'index.mjs'), 'utf8').split(/\r?\n/);
  assert.match(lines[0], /^#!/);
  assert.match(lines[1], /^import '\.\/egress-guard\.mjs';/);
});
