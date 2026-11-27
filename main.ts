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
    if (fi > 0 && isPalette && forms[0].colourType === 3) {
      const tspPlans = findBestFilterPlans(width, height, form.bpp, form.samples, true, true);
      const bestTsp = tspPlans[0];
      // Compete delta-adapted TSP plan against pal-count's multi-scale bilateral plan
      if (bestTsp.estBytes + form.chunkOverhead < finalists[0].estTotalBytes) {
        finalists.push({
          form,
          planName: bestTsp.name,
          plan: bestTsp.plan,
          estTotalBytes: bestTsp.estBytes + form.chunkOverhead,
          isPhoto: false,
          exactUpMask: bestTsp.exactUpMask,
        });
      } else {
        finalists.push({
          form,
          planName: finalists[0].planName,
          plan: finalists[0].plan,
          estTotalBytes: finalists[0].estTotalBytes,
          isPhoto: false,
          exactUpMask: finalists[0].exactUpMask,
        });
      }
      continue;
    }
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

  let bestPng: Uint8Array | null = null;
  const bestEst = finalists[0].estTotalBytes;

  // On compact high-leverage images (<= 36 KB), evaluate top 2 finalists (e.g. pal-count vs delta-optimized pal-tsp, or top 2 grey plans)
  const maxTrials = bestEst <= 36000 ? Math.min(2, finalists.length) : 1;

  for (let idx = 0; idx < maxTrials; idx++) {
    const fin = finalists[idx];
    if (idx > 0 && fin.estTotalBytes > bestEst * 1.025 + 64) continue;

    const bpp = fin.form.bpp;
    const stride = width * bpp;
    const rowLen = stride + 1;
    const n = height * rowLen;

    k.u8.set(fin.form.samples, SAMPLES_BASE);
    k.precomputeFilters(width, height, bpp);
    k.u8.set(fin.plan, FILTER_PLAN_BASE);
    k.assembleRaw(height, rowLen);

    const splitHintBytes = fin.planName.startsWith('dictBrute')
      ? []
      : extractRegimeSplitHints(fin.plan, fin.exactUpMask, rowLen);
    const isClean1Bpp = bpp === 1 && !fin.isPhoto;
    const isDensePhoto = fin.estTotalBytes > 210000;

    let zStream = compressRawInWasm(
      n,
      isClean1Bpp
        ? {
            btSteps: 640,
            runSteps: 96,
            basins: 2,
            basinIters: 2,
            multiBlockIters: 3,
            splitHintBytes,
          }
        : isDensePhoto
          ? {
              btSteps: 160,
              runSteps: 48,
              basins: 2,
              basinIters: 2,
              multiBlockIters: 1,
              splitHintBytes,
            }
          : fin.isPhoto
            ? {
                btSteps: bpp === 1 ? 512 : 288,
                runSteps: 64,
                basins: 2,
                basinIters: bpp === 1 ? 3 : 2,
                multiBlockIters: 3,
                splitHintBytes,
              }
            : {
                btSteps: 320,
                runSteps: 64,
                basins: 2,
                basinIters: 2,
                multiBlockIters: 2,
                splitHintBytes,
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
    if (bestPng === null || candPng.length < bestPng.length) {
      if (verifyLosslessPng(candPng, width, height, rgba)) {
        bestPng = candPng;
      } else {
        const rawSlice = k.u8.subarray(RAW_BASE, RAW_BASE + n);
        const zlibFallback = new Uint8Array(deflateSync(rawSlice, { level: 9, memLevel: 9 }));
        const safePng = buildPngFile(width, height, fin.form, zlibFallback);
        if (bestPng === null || safePng.length < bestPng.length) {
          bestPng = safePng;
        }
      }
    }
  }

  return bestPng!;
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
