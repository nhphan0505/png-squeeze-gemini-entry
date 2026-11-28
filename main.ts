import { chmodSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { constants, deflateSync } from 'node:zlib';
import { compressRawInWasm } from './src/deflate.ts';
import { findBestFilterPlans } from './src/filters.ts';
import {
  buildPngFile,
  type ColourForm,
  decodePng,
  extractCandidateForms,
  verifyLosslessPng,
} from './src/png.ts';
import { FILTER_PLAN_BASE, getWasmKernels, RAW_BASE, SAMPLES_BASE } from './src/wasm.ts';

process.umask(0o022);

interface Finalist {
  form: ColourForm;
  planName: string;
  plan: Uint8Array;
  estTotalBytes: number;
  isPhoto: boolean;
  exactUpMask: Uint8Array;
}

function extractRegimeSplitHints(plan: Uint8Array, exactUpMask: Uint8Array, rowLen: number): number[] {
  const hints: number[] = [];
  let lastY = 0;
  let prevEffFt = plan[0];
  for (let y = 1; y < plan.length; y++) {
    const effFt = plan[y] === 2 && exactUpMask[y] === 1 ? prevEffFt : plan[y];
    const prevUi = prevEffFt === 0;
    const curUi = effFt === 0;
    if ((prevUi !== curUi || (effFt !== prevEffFt && y - lastY >= 16)) && y - lastY >= 8) {
      hints.push(y * rowLen);
      lastY = y;
    }
    prevEffFt = effFt;
  }
  return hints;
}

export function squeezePng(width: number, height: number, rgba: Uint8Array): Uint8Array {
  const forms = extractCandidateForms(width, height, rgba);
  const k = getWasmKernels();

  const finalists: Finalist[] = [];

  for (let fi = 0; fi < forms.length; fi++) {
    const form = forms[fi];
    const isPalette = form.colourType === 3;
    const plans = findBestFilterPlans(width, height, form.bpp, form.samples, isPalette, false);
    const keepCount = forms.length > 1 || isPalette ? 1 : Math.min(plans.length, 2);
    for (let i = 0; i < keepCount; i++) {
      finalists.push({
        form,
        planName: plans[i].name,
        plan: plans[i].plan,
        estTotalBytes: plans[i].estBytes + form.chunkOverhead,
        isPhoto: plans[i].isPhoto,
        exactUpMask: plans[i].exactUpMask,
      });
    }
  }

  finalists.sort((a, b) => a.estTotalBytes - b.estTotalBytes);

  const bestEst = finalists[0].estTotalBytes;
  let chosenIdx = 0;

  // On compact 1-bpp screenshots (<= 36 KB) with a close runner-up (e.g. exactUp-0+cpol vs pureViterbi4 on i008),
  // screen top 2 finalists with a fast 1-pass basin parse before running multi-block Zopfli refinement on the winner.
  if (
    bestEst <= 36000 &&
    finalists.length >= 2 &&
    finalists[1].estTotalBytes <= bestEst * 1.025 + 64
  ) {
    let bestFastBytes = 1e18;
    for (let idx = 0; idx < 2; idx++) {
      const f = finalists[idx];
      const bpp = f.form.bpp;
      const rowLen = width * bpp + 1;
      const n = height * rowLen;
      k.u8.set(f.form.samples, SAMPLES_BASE);
      k.precomputeFilters(width, height, bpp);
      k.u8.set(f.plan, FILTER_PLAN_BASE);
      k.assembleRaw(height, rowLen);
      const splitHintBytes =
        f.planName.startsWith('dictBrute') || f.planName.startsWith('pure')
          ? []
          : extractRegimeSplitHints(f.plan, f.exactUpMask, rowLen);
      const zFast = compressRawInWasm(n, {
        btSteps: 160,
        runSteps: 32,
        seedMode: 'fixed',
        basinIters: 1,
        multiBlockIters: 0,
        postSplitReparse: false,
        splitHintBytes,
        rowLen,
        fastScreenOnly: true,
      });
      const tot = zFast.length + f.form.chunkOverhead;
      if (tot < bestFastBytes) {
        bestFastBytes = tot;
        chosenIdx = idx;
      }
    }
  }

  const fin = finalists[chosenIdx];
  const bpp = fin.form.bpp;
  const stride = width * bpp;
  const rowLen = stride + 1;
  const n = height * rowLen;

  k.u8.set(fin.form.samples, SAMPLES_BASE);
  k.precomputeFilters(width, height, bpp);
  k.u8.set(fin.plan, FILTER_PLAN_BASE);
  k.assembleRaw(height, rowLen);

  const splitHintBytes =
    fin.planName.startsWith('dictBrute') || fin.planName.startsWith('pure')
      ? []
      : extractRegimeSplitHints(fin.plan, fin.exactUpMask, rowLen);
  const isClean1Bpp = bpp === 1 && !fin.isPhoto;
  const isDensePhoto = fin.estTotalBytes > 210000;

  let zStream = compressRawInWasm(
    n,
    isClean1Bpp
      ? {
          btSteps: 576,
          runSteps: 80,
          seedMode: 'fixed',
          basinIters: 2,
          multiBlockIters: 3,
          postSplitReparse: true,
          splitHintBytes,
          rowLen,
        }
      : isDensePhoto
        ? {
            btSteps: 144,
            runSteps: 40,
            seedMode: bpp > 1 ? 'chunked' : 'fixed',
            basinIters: 2,
            multiBlockIters: 1,
            postSplitReparse: false,
            splitHintBytes,
            rowLen,
          }
        : fin.isPhoto
          ? {
              btSteps: bpp === 1 ? 448 : 208,
              runSteps: 56,
              seedMode: bpp > 1 ? 'chunked' : 'fixed',
              basinIters: bpp === 1 ? 3 : 2,
              multiBlockIters: 3,
              postSplitReparse: true,
              splitHintBytes,
              rowLen,
            }
          : {
              btSteps: 224,
              runSteps: 56,
              seedMode: 'fixed',
              basinIters: 2,
              multiBlockIters: 2,
              postSplitReparse: fin.estTotalBytes <= 58000,
              splitHintBytes,
              rowLen,
            },
  );

  if (isDensePhoto) {
    const rawSlice = k.u8.subarray(RAW_BASE, RAW_BASE + n);
    const zFilt = deflateSync(rawSlice, { level: 9, memLevel: 9, strategy: constants.Z_FILTERED });
    if (zFilt.length < zStream.length) {
      zStream = new Uint8Array(zFilt.buffer, zFilt.byteOffset, zFilt.length);
    }
  }

  const candPng = buildPngFile(width, height, fin.form, zStream);
  if (verifyLosslessPng(candPng, width, height, rgba)) {
    return candPng;
  }
  const rawSlice = k.u8.subarray(RAW_BASE, RAW_BASE + n);
  const zlibFallback = new Uint8Array(deflateSync(rawSlice, { level: 9, memLevel: 9 }));
  return buildPngFile(width, height, fin.form, zlibFallback);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

  for (const id of readdirSync(inputDir).sort()) {
    const inBytes = new Uint8Array(readFileSync(join(inputDir, id, 'image.png')));
    const { width, height, rgba } = decodePng(inBytes);
    const outPng = squeezePng(width, height, rgba);

    const outInstDir = join(outputDir, id);
    mkdirSync(outInstDir, { recursive: true, mode: 0o755 });
    chmodSync(outInstDir, 0o755);
    const outFile = join(outInstDir, 'image.png');
    writeFileSync(outFile, outPng, { mode: 0o644 });
    chmodSync(outFile, 0o644);
  }
}
