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
  if (planName.startsWith('uiVit6Dual') || planName.endsWith('+f3pol')) {
    return [];
  }
  if (
    planName.startsWith('pure') ||
    planName.startsWith('bilat') ||
    planName.startsWith('uiViterbi') ||
    planName.endsWith('+cpol') ||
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
    const isPalette = form.colourType === 3 && form.name !== 'ct3-cc-shadow';
    const plans = findBestFilterPlans(width, height, form.bpp, form.samples, isPalette, false);
    const keepCount = forms.length > 1 ? 1 : Math.min(plans.length, 2);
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

  // Screen close finalists on compact 1-bpp screenshots with a fast 2-iter entropy-cost WASM parse!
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
        btSteps: 96,
        runSteps: 24,
        seedMode: 'fixed',
        basinIters: 2,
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

  let activeSamples = fin.form.samples;
  if (fin.form.name === 'ct3-cc-shadow' && fin.form.baseSamples !== undefined) {
    const rev = fin.form.samples.slice();
    const baseS = fin.form.baseSamples;
    for (let y = 0; y < height; y++) {
      const nextUsesAbove = y + 1 < height && fin.plan[y + 1] >= 2;
      if (fin.plan[y] === 0 && !nextUsesAbove) {
        const rOff = y * width;
        rev.set(baseS.subarray(rOff, rOff + width), rOff);
      }
    }
    activeSamples = rev;
  }

  if (forms.length > 1 || activeSamples !== fin.form.samples) {
    k.u8.set(activeSamples, SAMPLES_BASE);
    k.precomputeFilters(width, height, bpp);
  }
  k.u8.set(fin.plan, FILTER_PLAN_BASE);
  k.assembleRaw(height, rowLen);

  const isShadowPlte = fin.form.name === 'ct3-cc-shadow';
  const isClean1Bpp = bpp === 1 && !fin.isPhoto;
  const isSmallPalette = fin.form.colourType === 3 && !isShadowPlte && fin.estTotalBytes <= 28000;
  const splitHintBytes =
    fin.form.colourType === 3 && !isShadowPlte
      ? []
      : splitHintsForPlan(fin.planName, fin.plan, fin.exactUpMask, rowLen);
  const isDensePhoto = fin.estTotalBytes > 210000;
  const isHeavyPhoto = fin.estTotalBytes > 245000;
  const outPlte = fin.form.plte && !isShadowPlte ? fin.form.plte.slice() : fin.form.plte;
  const palettePostOpt =
    fin.form.colourType === 3 && !isShadowPlte && outPlte !== null
      ? {
          plte: outPlte,
          samples: activeSamples,
          trnsLen: fin.form.trns ? fin.form.trns.length : 0,
          plan: fin.plan,
          exactUpMask: fin.exactUpMask,
          width,
          height,
        }
      : undefined;

  let zStream = compressRawInWasm(
    n,
    isClean1Bpp
      ? {
          btSteps: fin.form.colourType === 3 && !isSmallPalette ? 640 : 896,
          runSteps: fin.form.colourType === 3 && !isSmallPalette ? 96 : 112,
          seedMode: fin.form.colourType === 3 && !isSmallPalette ? 'fixed' : 'both',
          basinIters: isSmallPalette ? 5 : fin.form.colourType === 3 ? 3 : 4,
          multiBlockIters: isSmallPalette ? 4 : fin.form.colourType === 3 ? 3 : 4,
          postSplitReparse: true,
          splitHintBytes,
          rowLen,
          bpp,
          isPhoto: false,
          palettePostOpt,
        }
      : isDensePhoto
        ? {
            btSteps: isHeavyPhoto ? 112 : 160,
            runSteps: isHeavyPhoto ? 32 : 40,
            seedMode: bpp > 1 ? 'chunked' : 'fixed',
            basinIters: 2,
            multiBlockIters: isHeavyPhoto ? 1 : 2,
            postSplitReparse: !isHeavyPhoto,
            splitHintBytes,
            rowLen,
            bpp,
            isPhoto: true,
          }
        : fin.isPhoto
          ? {
              btSteps: bpp === 1 ? 512 : 240,
              runSteps: bpp === 1 ? 80 : 56,
              seedMode: bpp > 1 ? 'chunked' : 'fixed',
              basinIters: bpp === 1 ? 4 : 2,
              multiBlockIters: bpp === 1 ? 3 : 3,
              postSplitReparse: true,
              splitHintBytes,
              rowLen,
              bpp,
              isPhoto: true,
            }
          : {
              btSteps: fin.estTotalBytes <= 95000 ? 384 : 240,
              runSteps: fin.estTotalBytes <= 95000 ? 80 : 56,
              seedMode: fin.planName.startsWith('uiViterbi') ? 'chunked' : 'fixed',
              basinIters: fin.estTotalBytes <= 95000 ? 3 : bpp === 3 ? 3 : 2,
              multiBlockIters: fin.estTotalBytes <= 95000 ? 3 : 3,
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

  const outForm: ColourForm = outPlte !== null ? { ...fin.form, plte: outPlte } : fin.form;
  const candPng = buildPngFile(width, height, outForm, zStream);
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
