import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, resolve } from 'node:path';
import {
  GLIMMER_ARCH,
  GLIMMER_FAMILY,
  GLIMMER_COMPONENT,
  GLIMMER_GSQ_REPO,
  GLIMMER_GSQ_REVISION,
  GLIMMER_GSQ_BUILDS,
  GLIMMER_GSQ_FILES,
  GLIMMER_UNSLOTH_BUILDS,
  GLIMMER_MODELS,
  GLIMMER_DFLASH_FILE,
  GLIMMER_VISION_FILE,
  GLIMMER_VISION_BF16_FILE,
  GLIMMER_CONTEXTS,
  GLIMMER_DEFAULT_CONTEXT,
  GLIMMER_PARALLEL_MAX,
  GLIMMER_SAMPLING,
  GLIMMER_EFFORTS,
  GLIMMER_DEFAULT_EFFORT,
  GLIMMER_VISION_GPU_MIN_GB,
  glimmerDownloadUrl,
  isGlimmer,
  isGlimmerFamily,
  isGlimmerInstance,
  glimmerVisionDevice,
  glimmerVisionShard,
  withoutGlimmerVision,
  glimmerEffortChoice,
  glimmerEffortPatch,
  glimmerEffortWord,
  applyGlimmerOptions,
} from '../server/glimmer.mjs';
import { isNativeStrata, isNativeStrataFamily, nativeStrataVisionShard, withoutNativeStrataVision } from '../server/native-strata.mjs';
import { checkRunConfig } from '../server/run-config-check.mjs';
import { engineRefusal } from '../server/engine-version.mjs';
import { validateNativeSettings } from '../server/native-settings.mjs';
import { build } from 'esbuild';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { looksLikeStrataModelId, sameModelName } from '../server/model-ids.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = resolve(HERE, '..', '..', '..');

test('Glimmer server constants match Python glimmer_family.py and glimmer_fit.py', () => {
  const pyFam = readFileSync(resolve(REPO, 'terminal/strata_control/glimmer_family.py'), 'utf8');
  const pyFit = readFileSync(resolve(REPO, 'terminal/strata_control/glimmer_fit.py'), 'utf8');
  const tsCat = readFileSync(resolve(REPO, 'app/host/src/lib/glimmer-catalog.ts'), 'utf8');

  assert.equal(GLIMMER_ARCH, 'muse-glimmer');
  assert.equal(GLIMMER_FAMILY, 'glimmer');
  assert.equal(GLIMMER_COMPONENT, 'strata-glimmer');
  assert.equal(GLIMMER_GSQ_REPO, 'ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF');
  assert.equal(GLIMMER_GSQ_REVISION, '50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1');
  assert.deepEqual(GLIMMER_GSQ_BUILDS, ['GSQ-RCO-IQ2_XS', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ3_S']);
  assert.equal(GLIMMER_DFLASH_FILE, 'dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf');
  assert.equal(GLIMMER_VISION_FILE, 'mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf');
  assert.equal(GLIMMER_VISION_BF16_FILE, 'mmproj-Muse-Glimmer-1.5-30B-BF16.gguf');
  assert.equal(Object.keys(GLIMMER_GSQ_FILES).length, 7);
  for (const [fname, pin] of Object.entries(GLIMMER_GSQ_FILES)) {
    assert.ok(pyFam.includes(fname), `missing ${fname} in glimmer_family.py`);
    assert.ok(pyFam.includes(pin.sha256), `missing sha256 for ${fname} in glimmer_family.py`);
    assert.equal(
      glimmerDownloadUrl(fname),
      `https://huggingface.co/${GLIMMER_GSQ_REPO}/resolve/${GLIMMER_GSQ_REVISION}/${fname}`,
    );
  }
  for (const q of ['GSQ-RCO-IQ2_XS', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ3_S']) {
    assert.ok(pyFam.includes(`"${q}"`), `missing ${q} in glimmer_family.py`);
    assert.ok(tsCat.includes(`'${q}'`), `missing ${q} in glimmer-catalog.ts`);
  }
  for (const q of ['UD-Q4_K_XL', 'UD-Q5_K_XL', 'UD-Q6_K_XL', 'Q8_0', 'UD-IQ4_XS', 'NVFP4']) {
    assert.ok(GLIMMER_UNSLOTH_BUILDS.includes(q), `missing base Unsloth quant ${q}`);
    assert.ok(GLIMMER_MODELS.includes(q), `missing ${q} in GLIMMER_MODELS`);
    assert.ok(pyFam.includes(`"${q}"`), `missing ${q} in glimmer_family.py`);
    assert.ok(tsCat.includes(`'${q}'`), `missing ${q} in glimmer-catalog.ts`);
  }
  assert.deepEqual(GLIMMER_SAMPLING, { temperature: 1.0, top_p: 0.95, top_k: 64 });
  assert.deepEqual(GLIMMER_EFFORTS, ['low', 'medium', 'high', 'xhigh']);
  assert.equal(GLIMMER_DEFAULT_EFFORT, 'xhigh');
  assert.equal(GLIMMER_DEFAULT_CONTEXT, 131072);
  assert.equal(GLIMMER_PARALLEL_MAX, 64);
  assert.equal(GLIMMER_CONTEXTS[0], 4096);
  assert.equal(GLIMMER_CONTEXTS[GLIMMER_CONTEXTS.length - 1], 1048576);
  assert.equal(GLIMMER_VISION_GPU_MIN_GB, 23.5);
  assert.equal(pyFam.match(/GSQ_REPO\s*=\s*"([^"]+)"/)?.[1], GLIMMER_GSQ_REPO, 'official ISTA-DASLab GSQ_REPO present');
  assert.equal(pyFam.match(/GSQ_REVISION\s*=\s*"([^"]+)"/)?.[1], GLIMMER_GSQ_REVISION, 'official ISTA-DASLab GSQ_REVISION present');
  assert.ok(pyFit.includes('def fit_row('), 'glimmer_fit.fit_row present');

  // Pin GLIMMER_ROW_KEYS between TS catalog and Python glimmer_fit.fit_row
  const m = /export const GLIMMER_ROW_KEYS = \[([\s\S]*?)\] as const;/.exec(tsCat);
  assert.ok(m, 'GLIMMER_ROW_KEYS found in glimmer-catalog.ts');
  const keys = [...m[1].matchAll(/'([^']+)'/g)].map(x => x[1]);
  assert.ok(keys.length >= 20);
  for (const k of keys) {
    assert.ok(pyFit.includes(`"${k}":`), `glimmer_fit.py fit_row missing key ${k}`);
  }
});

test('Glimmer vision placement defaults CPU on < 22 GB discrete cards and GPU on >= 24 GB / UMA with override', () => {
  assert.equal(glimmerVisionDevice({ vram_gb: 8 }), 'cpu');
  assert.equal(glimmerVisionDevice({ vram_gb: 12 }), 'cpu');
  assert.equal(glimmerVisionDevice({ vram_gb: 16 }), 'cpu');
  assert.equal(glimmerVisionDevice({ vram_gb: 20 }), 'cpu');
  assert.equal(glimmerVisionDevice({ vram_gb: 22 }), 'cpu');
  assert.equal(glimmerVisionDevice({ vram_gb: 24 }), 'gpu');
  assert.equal(glimmerVisionDevice({ vram_gb: 32 }), 'gpu');
  assert.equal(glimmerVisionDevice({ vram_gb: 16, uma: true }), 'gpu');
  assert.equal(glimmerVisionDevice({ unified_gb: 119 }), 'gpu');
  // Explicit overrides always win
  assert.equal(glimmerVisionDevice({ vram_gb: 12 }, 'gpu'), 'gpu');
  assert.equal(glimmerVisionDevice({ vram_gb: 32 }, 'cpu'), 'cpu');
});

test('Glimmer effort mapping, native-strata helpers, model IDs, and run-config validation', () => {
  assert.equal(glimmerEffortWord('low'), 'low');
  assert.equal(glimmerEffortWord('medium'), 'medium');
  assert.equal(glimmerEffortWord('high'), 'high');
  assert.equal(glimmerEffortWord('xhigh'), 'xhigh');
  assert.equal(glimmerEffortWord('max'), 'xhigh');
  assert.equal(glimmerEffortWord(undefined), 'xhigh');
  assert.equal(glimmerEffortChoice({}), 'xhigh');
  assert.equal(glimmerEffortChoice({ reasoning_effort: 'medium' }), 'medium');
  assert.deepEqual(glimmerEffortPatch('xhigh'), { reasoning_effort: null });
  assert.deepEqual(glimmerEffortPatch('medium'), { reasoning_effort: 'medium' });

  const cfg = {
    exe: 'component:strata-glimmer',
    arch: 'muse-glimmer',
    args: ['--model', 'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf', '--ctx', '131072', '--parallel', '16', '--mmproj', GLIMMER_VISION_FILE, '--vision-mode', 'cpu'],
    glimmer_mmproj: GLIMMER_VISION_FILE,
    glimmer_draft: GLIMMER_DFLASH_FILE,
    glimmer_vision_device: 'cpu',
    reasoning_effort: 'xhigh',
    parallel: 64,
    sampling: { temperature: 1.0, top_p: 0.95, top_k: 64 },
  };
  assert.equal(isGlimmer(cfg), true);
  assert.equal(isGlimmerFamily('glimmer'), true);
  assert.equal(isGlimmerInstance({ arch: 'muse-glimmer' }), true);
  assert.equal(isNativeStrata(cfg), true);
  assert.equal(isNativeStrataFamily('glimmer'), true);
  assert.equal(glimmerVisionShard(cfg), GLIMMER_VISION_FILE);
  assert.equal(nativeStrataVisionShard(cfg), GLIMMER_VISION_FILE);
  assert.deepEqual(withoutGlimmerVision(cfg.args), ['--model', 'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf', '--ctx', '131072', '--parallel', '16']);
  assert.deepEqual(withoutNativeStrataVision(cfg, cfg.args), ['--model', 'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf', '--ctx', '131072', '--parallel', '16']);

  const checked = checkRunConfig(JSON.stringify(cfg));
  assert.equal(checked.ok, true, JSON.stringify(checked.issues));
  assert.equal(checked.issues.filter(i => i.level === 'warning').length, 0, JSON.stringify(checked.issues));

  assert.equal(looksLikeStrataModelId('muse-glimmer-1.5-30b'), true);
  assert.equal(looksLikeStrataModelId('glimmer-gsq-rco-iq3_s'), true);
  assert.equal(sameModelName('muse-glimmer-1.5-30b-gsq-rco-iq3_s', 'glimmer-gsq-rco-iq3_s'), true);

  const refused = engineRefusal(
    { families: [{ family: 'glimmer', sizes: [{ id: 'glimmer-gsq-rco-iq2_xs', model: 'GSQ-RCO-IQ2_XS', offered: false, offered_note: 'No Metal engine yet.', glimmer: { shipped: false } }] }] },
    'glimmer-gsq-rco-iq2_xs',
    null,
  );
  assert.equal(refused, 'No Metal engine yet.');
});

test('a start applies the picture, drafter and request choices to the launch copy, as engine arguments', () => {
  const dir = mkdtempSync(join(tmpdir(), 'glimmer-'));
  const model = join(dir, 'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf'), draft = join(dir, GLIMMER_DFLASH_FILE), mmproj = join(dir, GLIMMER_VISION_FILE);
  for (const f of [model, draft, mmproj]) writeFileSync(f, 'x');
  const make = extra => ({ exe: 'component:strata-glimmer', arch: 'muse-glimmer', args: ['--model', model, '--ctx', '32768', '--parallel', '1', '--mmproj', mmproj, '--vision-mode', 'cpu'], ...extra });
  const hw = { gpus: [{ index: 0, vram_gb: 8, usable: true }] };
  const at = (cfg, flag) => cfg.args.includes(flag) ? cfg.args[cfg.args.indexOf(flag) + 1] : null;

  const off = make(); applyGlimmerOptions(off, 'no', hw, dir);
  assert.equal(at(off, '--mmproj'), null); assert.equal(at(off, '--vision-mode'), null);
  const gpu = make(); applyGlimmerOptions(gpu, 'gpu', hw, dir);
  assert.equal(at(gpu, '--vision-mode'), 'gpu'); assert.equal(at(gpu, '--mmproj'), mmproj);
  const auto = make(); applyGlimmerOptions(auto, undefined, hw, dir);
  assert.equal(at(auto, '--draft'), null, 'Auto leaves what setup wrote');
  const on = make({ ling_mtp: 'on', parallel: 16 }); applyGlimmerOptions(on, undefined, hw, dir);
  assert.equal(at(on, '--draft'), draft); assert.equal(at(on, '--parallel'), '16'); assert.equal('ling_mtp' in on, false);
  const none = make({ ling_mtp: 'off', glimmer_draft: draft }); none.args.push('--draft', draft); applyGlimmerOptions(none, undefined, hw, dir);
  assert.equal(at(none, '--draft'), null);
  const other = { exe: 'strata', args: ['--draft', 'x'], ling_mtp: 'off' }; applyGlimmerOptions(other, 'no', hw, dir);
  assert.deepEqual(other, { exe: 'strata', args: ['--draft', 'x'], ling_mtp: 'off' }, 'another engine is left alone');
});

test('up to 64 requests at once for Glimmer only', () => {
  assert.equal(validateNativeSettings({ parallel: 64 }, { arch: 'muse-glimmer' }).parallel, 64);
  assert.throws(() => validateNativeSettings({ parallel: 65 }, { arch: 'muse-glimmer' }));
  assert.throws(() => validateNativeSettings({ parallel: 64 }));
});

const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: resolve(HERE, '..'), loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json', '.svg': 'dataurl' } });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-glimmer-test-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};

test('the model menu offers Glimmer where its engine ships, and every download address is Hugging Face', async () => {
  const { visibleCatalogModels } = await bundle('./src/lib/native-catalog');
  const size = (model, shipped) => ({ id: `glimmer-${model.toLowerCase()}`, model, offered: shipped, glimmer: { shipped } });
  const family = shipped => [{ family: 'glimmer', title: 'Meta Muse-Glimmer 1.5 30B', about: '', images: true, sizes: ['UD-Q4_K_XL', 'GSQ-RCO-IQ3_S', 'GSQ-RCO-IQ2_XS'].map(m => size(m, shipped)) }];
  assert.deepEqual(visibleCatalogModels(family(true)).find(g => g.family === 'glimmer').sizes.map(s => s.model), ['GSQ-RCO-IQ2_XS', 'GSQ-RCO-IQ3_S', 'UD-Q4_K_XL']);
  assert.equal(visibleCatalogModels(family(false)).some(g => g.family === 'glimmer'), false);
  for (const m of GLIMMER_MODELS) assert.ok(glimmerDownloadUrl(m).startsWith('https://huggingface.co/'), m);
});
