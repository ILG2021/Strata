// Fork (2026-12-05): Qwen3.6's system prompt library. The app adds --prompt-library 2048 beside the --prompt-cache it adds to a
// one-session qwen35moe load; a --prompt-library the run config names (0 = off) stays, and a load without the prompt cache gets none.
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createNativeControl, PROMPT_LIBRARY_MIB, PROMPT_LIBRARY_DISK_MIB } from '../server/native-control.mjs';

test('the library is 2 GiB in RAM and 8 GiB on disk', () => {
  assert.equal(PROMPT_LIBRARY_MIB, 2048);
  assert.equal(PROMPT_LIBRARY_DISK_MIB, 8192);
});

test('a qwen35moe load gets --prompt-library beside --prompt-cache; the run config\'s own word stays; --batch gets neither', async t => {
  const root = mkdtempSync(join(tmpdir(), 'strata-plib-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const dataDir = join(root, 'data');
  const installDir = join(root, 'install');
  mkdirSync(dataDir, { recursive: true });
  mkdirSync(installDir, { recursive: true });
  writeFileSync(join(dataDir, 'native-host.json'), JSON.stringify({ installDir }));
  const cfg = (id, args) => { const p = join(installDir, `strata-${id}.json`); writeFileSync(p, JSON.stringify({ exe: 'component:strata-engine', arch: 'qwen35moe', tokenizer: 't', args })); return p; };
  const plain = cfg('q36', ['--kv', 'q8']);
  const off = cfg('q36off', ['--kv', 'q8', '--prompt-library', '0']);
  const batch = cfg('q36batch', ['--kv', 'q8', '--batch', '4']);

  const launched = [];
  const spawnWorker = () => {
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.exitCode = null;
    child.stdin = {
      write(chunk) {
        for (const line of String(chunk).split('\n').filter(Boolean)) {
          const msg = JSON.parse(line);
          if (!msg.id) continue;
          const payload = msg.params?.name === 'strata_models'
            ? { families: [], contexts: [131072], recommendation: { family: null, model: null } }
            : { summary: 'ok', installed: { models: [] }, hardware: { cpu: { cores: 8 }, ram_gb: 64, gpus: [{ index: 0, name: 'RTX 5060 Ti', vendor: 'nvidia', vram_gb: 16 }] } };
          queueMicrotask(() => child.stdout.emit('data', JSON.stringify({ id: msg.id, result: payload }) + '\n'));
        }
      },
    };
    child.kill = () => { child.exitCode = 0; return true; };
    return child;
  };
  const model = (id, path) => ({ id, name: id, source_config: path, component_status: 'present', context_tokens: 32768, backend: 'cuda' });
  const control = {
    control: { dir: join(root, 'ctrl'), python: process.execPath, cli: join(root, 'ctrl', 'strata.py') },
    version: '0.2.28',
    installedModels: async () => ({ install_dir: installDir, models: [model('q36', plain), model('q36off', off), model('q36batch', batch)] }),
    engine: async () => ({ usable: true, backend: 'cuda', engine: { version: '0.1.75.0', platform: 'win', backend: 'cuda', root: join(root, 'eng') } }),
    saveProfile: async (_name, configPath) => { launched.push(JSON.parse(readFileSync(configPath, 'utf8'))); return { ok: true }; },
    start: async () => ({ ok: true }),
    stop: async () => ({ ok: true }),
    status: async () => ({ ok: true, state: 'ready' }),
    killChildren: async () => 0,
  };
  const fetcher = async () => ({ ok: true, json: async () => ({ ok: true, live: { state: 'idle' } }) });
  const native = createNativeControl({ directory: dataDir, spawnProcess: spawnWorker, control, fetcher });
  t.after(() => native.close());
  await native.refresh(true);
  const finish = async id => {
    for (let i = 0; i < 500; i++) {
      const job = native.state().jobs.find(j => j.id === id);
      if (job.state !== 'running') return job;
      await new Promise(r => setTimeout(r, 10));
    }
    throw new Error('job did not finish');
  };
  const load = async id => { const job = await finish(native.operation('load', { model: id }).id); assert.equal(job.state, 'done', job.error); return launched.at(-1).args.map(String); };
  const after = (args, flag) => { const i = args.indexOf(flag); return i < 0 ? null : args[i + 1]; };

  const a1 = await load('q36');
  assert.equal(after(a1, '--prompt-cache'), '6');
  assert.equal(after(a1, '--prompt-library'), '2048');
  assert.equal(a1.filter(a => a === '--prompt-library').length, 1);
  assert.equal(after(a1, '--prompt-library-disk'), '8192');
  assert.equal(after(a1, '--prompt-library-dir'), join(dataDir, 'prompt-library', 'q36'), 'one folder per model under the host data folder');

  const a2 = await load('q36off');
  assert.equal(after(a2, '--prompt-library'), '0', 'the run config\'s 0 stays');
  assert.equal(a2.filter(a => a === '--prompt-library').length, 1);

  const a3 = await load('q36batch');
  assert.ok(!a3.includes('--prompt-library') && !a3.includes('--prompt-library-dir'), 'several sessions: no prompt cache, no library');
});
