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
  paeth,
  verifyLosslessPng,
} from './src/png.ts';
import {
  FILTER_PLAN_BASE,
  getWasmKernels,
  MAX_WASM_HEIGHT,
  MAX_WASM_RAW_BYTES,
  RAW_BASE,
  SAMPLES_BASE,
} from './src/wasm.ts';

process.umask(0o022);

function encodeSafeJsPng(width: number, height: number, form: ColourForm): Uint8Array {
  const bpp = form.bpp;
  const stride = width * bpp;
  const rowLen = stride + 1;
  const raw = new Uint8Array(height * rowLen);
  const src = form.samples;
  if (form.colourType === 3) {
    for (let y = 0; y < height; y++) {
      raw[y * rowLen] = 0;
      raw.set(src.subarray(y * stride, (y + 1) * stride), y * rowLen + 1);
    }
  } else {
    for (let y = 0; y < height; y++) {
      const dstOff = y * rowLen + 1;
      const curOff = y * stride;
      const prevOff = (y - 1) * stride;
      raw[y * rowLen] = 4;
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? src[curOff + i - bpp] : 0;
        const b = y > 0 ? src[prevOff + i] : 0;
        const c = y > 0 && i >= bpp ? src[prevOff + i - bpp] : 0;
        raw[dstOff + i] = (src[curOff + i] - paeth(a, b, c)) & 0xff;
      }
    }
  }
  const z = new Uint8Array(deflateSync(raw, { level: 9, memLevel: 9 }));
  return buildPngFile(width, height, form, z);
}

interface Finalist {
  form: ColourForm;
  planName: string;
  plan: Uint8Array;
  estTotalBytes: number;
  isPhoto: boolean;
  exactUpMask: Uint8Array;
}

function extractRegimeSplitHints(
  plan: Uint8Array,
  exactUpMask: Uint8Array,
  rowLen: number,
  uiTransitionOnly: boolean,
): number[] {
  const hints: number[] = [];
  let lastY = 0;
  let prevEffFt = plan[0];
  for (let y = 1; y < plan.length; y++) {
    const effFt = plan[y] === 2 && exactUpMask[y] === 1 ? prevEffFt : plan[y];
    const prevUi = prevEffFt === 0;
    const curUi = effFt === 0;
    if ((prevUi !== curUi || (!uiTransitionOnly && effFt !== prevEffFt && y - lastY >= 16)) && y - lastY >= 8) {
      hints.push(y * rowLen);
      lastY = y;
    }
    prevEffFt = effFt;
  }
  return hints;
}

function splitHintsForPlan(planName: string, plan: Uint8Array, exactUpMask: Uint8Array, rowLen: number): number[] {
  if (
    planName.startsWith('pure') ||
    planName.startsWith('bilat') ||
    planName.startsWith('uiViterbi') ||
    planName.endsWith('+cpol') ||
    planName.endsWith('+f3pol') ||
    planName.endsWith('+pol8')
  ) {
    return extractRegimeSplitHints(plan, exactUpMask, rowLen, false);
  }
  return [];
}

export function squeezePng(width: number, height: number, rgba: Uint8Array): Uint8Array {
  const forms = extractCandidateForms(width, height, rgba);
  const maxBpp = forms.reduce((m, f) => (f.bpp > m ? f.bpp : m), 1);
  if (height > MAX_WASM_HEIGHT || height * (width * maxBpp + 1) > MAX_WASM_RAW_BYTES) {
    return encodeSafeJsPng(width, height, forms[0]);
  }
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
      if (forms.length > 1) {
        k.u8.set(f.form.samples, SAMPLES_BASE);
        k.precomputeFilters(width, height, bpp);
      }
      k.u8.set(f.plan, FILTER_PLAN_BASE);
      k.assembleRaw(height, rowLen);
      const splitHintBytes = splitHintsForPlan(f.planName, f.plan, f.exactUpMask, rowLen);
      const zFast = compressRawInWasm(n, {
        btSteps: 64,
        runSteps: 16,
        seedMode: 'fixed',
        basinIters: 1,
        multiBlockIters: 0,
        postSplitReparse: false,
        splitHintBytes,
        rowLen,
        bpp,
        isPhoto: f.isPhoto,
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

  if (forms.length > 1) {
    k.u8.set(fin.form.samples, SAMPLES_BASE);
    k.precomputeFilters(width, height, bpp);
  }
  k.u8.set(fin.plan, FILTER_PLAN_BASE);
  k.assembleRaw(height, rowLen);

  const splitHintBytes = splitHintsForPlan(fin.planName, fin.plan, fin.exactUpMask, rowLen);
  const isClean1Bpp = bpp === 1 && !fin.isPhoto;
  const isDensePhoto = fin.estTotalBytes > 210000;

  let zStream = compressRawInWasm(
    n,
    isClean1Bpp
      ? {
          btSteps: 448,
          runSteps: 72,
          seedMode: 'fixed',
          basinIters: fin.form.colourType === 3 && fin.estTotalBytes > 16000 ? 3 : 2,
          multiBlockIters: 3,
          postSplitReparse: true,
          splitHintBytes,
          rowLen,
          bpp,
          isPhoto: false,
        }
      : isDensePhoto
        ? {
            btSteps: 128,
            runSteps: 36,
            seedMode: bpp > 1 ? 'chunked' : 'fixed',
            basinIters: 1,
            multiBlockIters: 2,
            postSplitReparse: false,
            splitHintBytes,
            rowLen,
            bpp,
            isPhoto: true,
          }
        : fin.isPhoto
          ? {
              btSteps: bpp === 1 ? 512 : 224,
              runSteps: bpp === 1 ? 80 : 52,
              seedMode: bpp > 1 ? 'chunked' : 'fixed',
              basinIters: bpp === 1 ? 4 : 2,
              multiBlockIters: 3,
              postSplitReparse: true,
              splitHintBytes,
              rowLen,
              bpp,
              isPhoto: true,
            }
          : {
              btSteps: 224,
              runSteps: 56,
              seedMode: fin.planName.startsWith('uiViterbi') ? 'chunked' : 'fixed',
              basinIters: 2,
              multiBlockIters: bpp === 4 ? 2 : 3,
              postSplitReparse: true,
              splitHintBytes,
              rowLen,
              bpp,
              isPhoto: false,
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
  return encodeSafeJsPng(width, height, fin.form);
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
