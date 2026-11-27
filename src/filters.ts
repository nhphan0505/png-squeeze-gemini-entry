import { constants, deflateSync } from 'node:zlib';
import {
  FILT_BASE,
  FILTER_PLAN_BASE,
  getWasmKernels,
  RAW_BASE,
  SAMPLES_BASE,
} from './wasm.ts';

function arraysEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function addUniquePlan(list: Array<{ name: string; plan: Uint8Array }>, name: string, plan: Uint8Array): void {
  for (const item of list) {
    if (arraysEqual(item.plan, plan)) return;
  }
  list.push({ name, plan });
}

export function evalPlanFullZlibBytes(
  height: number,
  rowLen: number,
  plan: Uint8Array,
  level = 6,
): { bytes: number; domStrat: number } {
  const k = getWasmKernels();
  const n = height * rowLen;
  k.u8.set(plan, FILTER_PLAN_BASE);
  k.assembleRaw(height, rowLen);
  const raw = k.u8.subarray(RAW_BASE, RAW_BASE + n);

  const b0 = deflateSync(raw, { level, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY }).length;
  const b1 = deflateSync(raw, { level: Math.min(level, 6), memLevel: 8, strategy: constants.Z_FILTERED }).length;
  return b1 < b0
    ? { bytes: b1, domStrat: constants.Z_FILTERED }
    : { bytes: b0, domStrat: constants.Z_DEFAULT_STRATEGY };
}

/**
 * Equal-Band Dual-Strategy Zlib Estimator (fixed 90-row bands with 32 KiB dictionary).
 * Keeping identical band count across every candidate guarantees zero wrapper-overhead bias!
 */
export function evalPlanBandedZlibBytes(
  height: number,
  rowLen: number,
  plan: Uint8Array,
  _exactUpMask?: Uint8Array,
  level = 5,
): { bytes: number; domStrat: number } {
  const k = getWasmKernels();
  k.u8.set(plan, FILTER_PLAN_BASE);
  k.assembleRaw(height, rowLen);

  const bandRows = height <= 120 ? height : 90;
  let total = 0;
  let s1Wins = 0;
  let bands = 0;
  for (let y = 0; y < height; y += bandRows) {
    const yEnd = Math.min(height, y + bandRows);
    const at = y * rowLen;
    const end = yEnd * rowLen;
    const sl = k.u8.subarray(RAW_BASE + at, RAW_BASE + end);
    const dict = y === 0 ? undefined : k.u8.subarray(RAW_BASE + Math.max(0, at - 32768), RAW_BASE + at);

    const b0 = deflateSync(
      sl,
      dict
        ? { level, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY, dictionary: dict }
        : { level, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY },
    ).length;
    const b1 = deflateSync(
      sl,
      dict
        ? { level, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dict }
        : { level, memLevel: 8, strategy: constants.Z_FILTERED },
    ).length;
    if (b1 < b0) {
      total += b1;
      s1Wins++;
    } else {
      total += b0;
    }
    bands++;
  }
  return {
    bytes: total,
    domStrat: s1Wins * 2 >= bands ? constants.Z_FILTERED : constants.Z_DEFAULT_STRATEGY,
  };
}

function buildMarginalZlibPlan(
  height: number,
  rowLen: number,
  stripH: number,
  exactUpZeros: Uint32Array,
  stride: number,
  strategy: number,
  level: number,
  contextBytes: number,
): Uint8Array {
  const k = getWasmKernels();
  const planeSize = height * rowLen;
  const plan = new Uint8Array(height);
  const numOpts = stripH > 1 ? 6 : 5;
  const zOpts = { level, memLevel: 8, strategy };

  for (let y = 0; y < height; y += stripH) {
    const h = Math.min(stripH, height - y);
    const at = y * rowLen;
    const end = (y + h) * rowLen;
    const winStart = Math.max(0, at - contextBytes);

    let bestLen = 1e9;
    let bestOpt = 0;

    for (let opt = 0; opt < numOpts; opt++) {
      if (opt < 5) {
        const srcOff = FILT_BASE + opt * planeSize + at;
        k.u8.copyWithin(RAW_BASE + at, srcOff, srcOff + h * rowLen);
      } else {
        for (let r = 0; r < h; r++) {
          const ry = y + r;
          const ft = ry > 0 && exactUpZeros[ry] === stride ? 2 : 0;
          const srcOff = FILT_BASE + ft * planeSize + ry * rowLen;
          k.u8.copyWithin(RAW_BASE + ry * rowLen, srcOff, srcOff + rowLen);
        }
      }

      const len = deflateSync(k.u8.subarray(RAW_BASE + winStart, RAW_BASE + end), zOpts).length;
      if (len < bestLen) {
        bestLen = len;
        bestOpt = opt;
      }
    }

    if (bestOpt < 5) {
      for (let r = 0; r < h; r++) plan[y + r] = bestOpt;
      const srcOff = FILT_BASE + bestOpt * planeSize + at;
      k.u8.copyWithin(RAW_BASE + at, srcOff, srcOff + h * rowLen);
    } else {
      for (let r = 0; r < h; r++) {
        const ry = y + r;
        const ft = ry > 0 && exactUpZeros[ry] === stride ? 2 : 0;
        plan[ry] = ft;
        const srcOff = FILT_BASE + ft * planeSize + ry * rowLen;
        k.u8.copyWithin(RAW_BASE + ry * rowLen, srcOff, srcOff + rowLen);
      }
    }
  }

  return plan;
}

/**
 * Bilateral +-32KB Full-Window Multi-Scale Strip Optimizer for compact 1-bpp palette screenshots.
 */
function buildBilateralWindowPlan(
  height: number,
  rowLen: number,
  stride: number,
  exactUpZeros: Uint32Array,
  pairsPlan: Uint8Array,
  seedPlan: Uint8Array,
  stripHeights: readonly number[],
  level: number,
): Uint8Array {
  const k = getWasmKernels();
  const n = height * rowLen;
  const plan = seedPlan.slice();
  k.u8.set(plan, FILTER_PLAN_BASE);
  k.assembleRaw(height, rowLen);

  for (const H of stripHeights) {
    const saved = new Uint8Array(H);
    const modes = H > 1 ? [0, 1, 2, 3, 4, 5, 6] : [0, 1, 2, 3, 4];
    for (let y = 0; y < height; y += H) {
      const h = Math.min(H, height - y);
      const at = y * rowLen;
      const end = (y + h) * rowLen;
      const wStart = Math.max(0, at - 32768);
      const wEnd = Math.min(n, end + 32768);
      for (let r = 0; r < h; r++) saved[r] = plan[y + r];

      let best = deflateSync(k.u8.subarray(RAW_BASE + wStart, RAW_BASE + wEnd), { level, memLevel: 8 }).length;
      let bestMode = -1;

      for (const m of modes) {
        let same = true;
        for (let r = 0; r < h; r++) {
          const ry = y + r;
          const ft =
            m < 5
              ? m
              : m === 5
                ? ry > 0 && exactUpZeros[ry] === stride
                  ? 2
                  : 0
                : pairsPlan[ry];
          if (ft !== saved[r]) same = false;
          plan[ry] = ft;
        }
        if (same) continue;

        for (let r = 0; r < h; r++) {
          const ry = y + r;
          const s = FILT_BASE + plan[ry] * n + ry * rowLen;
          k.u8.copyWithin(RAW_BASE + ry * rowLen, s, s + rowLen);
        }

        const b = deflateSync(k.u8.subarray(RAW_BASE + wStart, RAW_BASE + wEnd), { level, memLevel: 8 }).length;
        if (b < best) {
          best = b;
          bestMode = m;
        }
      }

      for (let r = 0; r < h; r++) {
        const ry = y + r;
        const ft =
          bestMode === -1
            ? saved[r]
            : bestMode < 5
              ? bestMode
              : bestMode === 5
                ? ry > 0 && exactUpZeros[ry] === stride
                  ? 2
                  : 0
                : pairsPlan[ry];
        plan[ry] = ft;
        const s = FILT_BASE + ft * n + ry * rowLen;
        k.u8.copyWithin(RAW_BASE + ry * rowLen, s, s + rowLen);
      }
    }
  }

  return plan;
}

function buildDictBruteRowPlan(
  height: number,
  rowLen: number,
  allowedFilters: readonly number[],
  strategy: number,
  dictContextBytes = 32768,
): Uint8Array {
  const k = getWasmKernels();
  const planeSize = height * rowLen;
  const plan = new Uint8Array(height);

  for (let y = 0; y < height; y++) {
    const at = y * rowLen;
    const dict = y === 0 ? undefined : k.u8.subarray(RAW_BASE + Math.max(0, at - dictContextBytes), RAW_BASE + at);
    let best = 1e9;
    let bestFt = allowedFilters[0];

    for (let j = 0; j < allowedFilters.length; j++) {
      const ft = allowedFilters[j];
      const sl = k.u8.subarray(FILT_BASE + ft * planeSize + at, FILT_BASE + ft * planeSize + at + rowLen);
      const len = deflateSync(
        sl,
        dict ? { level: 4, memLevel: 8, strategy, dictionary: dict } : { level: 4, memLevel: 8, strategy },
      ).length;
      if (len < best) {
        best = len;
        bestFt = ft;
      }
    }

    plan[y] = bestFt;
    const winSrc = FILT_BASE + bestFt * planeSize + at;
    k.u8.copyWithin(RAW_BASE + at, winSrc, winSrc + rowLen);
  }

  return plan;
}

/**
 * Pure 4-State Macro-Band Viterbi DP (`[0, 1, 2, 4]`, free of `exactUp0` zero-run dilution) + Exact 1-Row Boundary Snapping!
 * Essential for clean gradient/gallery hybrids like `i008` and `i007` where pure `None(0)` must stay unpolluted on UI bands
 * while `Up(2)` / `Sub(1)` / `Paeth(4)` captures embedded photo galleries or soft-shadow strips.
 */
function buildPure4ViterbiPlan(
  height: number,
  rowLen: number,
  bandH: number,
  uiSwitchPen: number,
): Uint8Array {
  const k = getWasmKernels();
  const planeSize = height * rowLen;
  const fts = [0, 1, 2, 4];
  const M = 4;
  const G = Math.ceil(height / bandH);

  const dp = new Float64Array(G * M).fill(1e18);
  const par = new Int32Array(G * M).fill(0);

  let tails = Array.from({ length: M }, () => new Uint8Array(24576));
  const tailL = new Int32Array(M);
  let nextTails = Array.from({ length: M }, () => new Uint8Array(24576));
  const nextTailL = new Int32Array(M);

  for (let g = 0; g < G; g++) {
    const y = g * bandH;
    const h = Math.min(bandH, height - y);
    const sBytes = h * rowLen;

    for (let m = 0; m < M; m++) {
      const ft = fts[m];
      const sl = k.u8.subarray(FILT_BASE + ft * planeSize + y * rowLen, FILT_BASE + ft * planeSize + (y + h) * rowLen);

      if (g === 0) {
        const b0 = deflateSync(sl, { level: 5, memLevel: 8, strategy: 0 }).length;
        const b1 = m === 0 ? b0 : deflateSync(sl, { level: 5, memLevel: 8, strategy: 1 }).length;
        dp[m] = b1 < b0 ? b1 : b0;
        const keep = Math.min(24576, sBytes);
        nextTails[m].set(sl.subarray(sBytes - keep, sBytes), 0);
        nextTailL[m] = keep;
      } else {
        let bestVal = 1e18;
        let winPm = m;
        for (let pm = 0; pm < M; pm++) {
          const dict = tails[pm].subarray(0, tailL[pm]);
          const b0 = deflateSync(sl, { level: 5, memLevel: 8, strategy: 0, dictionary: dict }).length;
          const b1 = m === 0 ? b0 : deflateSync(sl, { level: 5, memLevel: 8, strategy: 1, dictionary: dict }).length;
          const c = b1 < b0 ? b1 : b0;
          const pen = pm === m ? 0 : pm === 0 || m === 0 ? uiSwitchPen : 12;
          const cand = dp[(g - 1) * M + pm] + c + pen;
          if (cand < bestVal) {
            bestVal = cand;
            winPm = pm;
          }
        }
        dp[g * M + m] = bestVal;
        par[g * M + m] = winPm;

        if (sBytes >= 24576) {
          nextTails[m].set(sl.subarray(sBytes - 24576, sBytes), 0);
          nextTailL[m] = 24576;
        } else {
          const prevLen = tailL[winPm];
          const keepOld = Math.min(prevLen, 24576 - sBytes);
          if (keepOld > 0) nextTails[m].set(tails[winPm].subarray(prevLen - keepOld, prevLen), 0);
          nextTails[m].set(sl, keepOld);
          nextTailL[m] = keepOld + sBytes;
        }
      }
    }

    const tmp = tails;
    tails = nextTails;
    nextTails = tmp;
    tailL.set(nextTailL);
  }

  const bandModes = new Int32Array(G);
  let curM = 0;
  for (let m = 1; m < M; m++) {
    if (dp[(G - 1) * M + m] < dp[(G - 1) * M + curM]) curM = m;
  }
  for (let g = G - 1; g >= 0; g--) {
    bandModes[g] = curM;
    curM = par[g * M + curM];
  }

  const plan = new Uint8Array(height);
  for (let g = 0; g < G; g++) {
    const y0 = g * bandH;
    const y1 = Math.min(height, y0 + bandH);
    const ft = fts[bandModes[g]];
    for (let ry = y0; ry < y1; ry++) plan[ry] = ft;
  }

  // Exact 1-Row Boundary Snapping
  k.u8.set(plan, FILTER_PLAN_BASE);
  k.assembleRaw(height, rowLen);

  for (let g = 1; g < G; g++) {
    if (bandModes[g - 1] === bandModes[g]) continue;
    const ftAbove = fts[bandModes[g - 1]];
    const ftBelow = fts[bandModes[g]];
    const nominalY = g * bandH;
    const rad = Math.min(8, bandH - 1);
    const loY = Math.max((g - 1) * bandH + 1, nominalY - rad);
    const hiY = Math.min(Math.min(height - 1, (g + 1) * bandH - 1), nominalY + rad);
    const winStartOff = Math.max(0, loY - 8) * rowLen;
    const winEndOff = Math.min(height, hiY + 8) * rowLen;
    const dict =
      winStartOff === 0 ? undefined : k.u8.subarray(RAW_BASE + Math.max(0, winStartOff - 24576), RAW_BASE + winStartOff);

    let bestSplitY = nominalY;
    let bestBytes = 1e9;

    for (let splitY = loY; splitY <= hiY; splitY++) {
      for (let ry = loY; ry <= hiY; ry++) {
        const ft = ry < splitY ? ftAbove : ftBelow;
        plan[ry] = ft;
        const src = FILT_BASE + ft * planeSize + ry * rowLen;
        k.u8.copyWithin(RAW_BASE + ry * rowLen, src, src + rowLen);
      }
      const sl = k.u8.subarray(RAW_BASE + winStartOff, RAW_BASE + winEndOff);
      const b0 = deflateSync(sl, dict ? { level: 5, strategy: 0, dictionary: dict } : { level: 5, strategy: 0 }).length;
      const b1 = deflateSync(sl, dict ? { level: 5, strategy: 1, dictionary: dict } : { level: 5, strategy: 1 }).length;
      const b = b0 < b1 ? b0 : b1;
      if (b < bestBytes) {
        bestBytes = b;
        bestSplitY = splitY;
      }
    }

    for (let ry = loY; ry <= hiY; ry++) {
      const ft = ry < bestSplitY ? ftAbove : ftBelow;
      plan[ry] = ft;
      const src = FILT_BASE + ft * planeSize + ry * rowLen;
      k.u8.copyWithin(RAW_BASE + ry * rowLen, src, src + rowLen);
    }
  }

  return plan;
}

/**
 * 6-Mode Macro-Band Viterbi DP + Exact 1-Row Boundary Snapping.
 * Modes: 0=None(Pure), 1=Sub, 2=Up, 3=Paeth, 4=ExactUp(0), 5=PhotoAdaptive({1,2,3,4}).
 */
function buildMacroBandViterbiPlan(
  height: number,
  rowLen: number,
  exactUp0: Uint8Array,
  photoPlan: Uint8Array,
  bandH = 12,
  uiSwitchPen = 52,
): Uint8Array {
  const k = getWasmKernels();
  const planeSize = height * rowLen;
  const H = bandH;
  const G = Math.ceil(height / H);
  const M = 6;

  const dp = new Float64Array(G * M).fill(1e18);
  const par = new Int32Array(G * M).fill(0);

  let tailBufs = Array.from({ length: M }, () => new Uint8Array(32768));
  const tailLens = new Int32Array(M);
  let nextTailBufs = Array.from({ length: M }, () => new Uint8Array(32768));
  const nextTailLens = new Int32Array(M);
  const stripBuf = new Uint8Array(H * rowLen);

  const rowOfMode = (ry: number, mode: number): number =>
    mode === 0
      ? 0
      : mode === 1
        ? 1
        : mode === 2
          ? 2
          : mode === 3
            ? 4
            : mode === 4
              ? exactUp0[ry]
              : photoPlan[ry];

  const fillStrip = (y: number, h: number, mode: number) => {
    for (let r = 0; r < h; r++) {
      const ry = y + r;
      const ft = rowOfMode(ry, mode);
      const src = FILT_BASE + ft * planeSize + ry * rowLen;
      stripBuf.set(k.u8.subarray(src, src + rowLen), r * rowLen);
    }
  };

  for (let g = 0; g < G; g++) {
    const y = g * H;
    const h = Math.min(H, height - y);
    const sBytes = h * rowLen;
    const sl = stripBuf.subarray(0, sBytes);

    let bestPrevMode = 0;
    if (g > 0) {
      for (let pm = 1; pm < M; pm++) {
        if (dp[(g - 1) * M + pm] < dp[(g - 1) * M + bestPrevMode]) bestPrevMode = pm;
      }
    }

    for (let m = 0; m < M; m++) {
      fillStrip(y, h, m);
      const strat = m === 0 || m === 4 ? constants.Z_DEFAULT_STRATEGY : constants.Z_FILTERED;

      if (g === 0) {
        dp[m] = deflateSync(sl, { level: 5, memLevel: 8, strategy: strat }).length;
        const keep = Math.min(32768, sBytes);
        nextTailBufs[m].set(sl.subarray(sBytes - keep, sBytes), 0);
        nextTailLens[m] = keep;
      } else {
        const candParents = m === bestPrevMode ? [m] : [m, bestPrevMode];
        if (m !== 4 && bestPrevMode !== 4) candParents.push(4);
        if (m !== 5 && bestPrevMode !== 5) candParents.push(5);

        let bestVal = 1e18;
        let winPm = m;
        for (const pm of candParents) {
          const dLen = tailLens[pm];
          const dict = tailBufs[pm].subarray(0, dLen);
          const c = deflateSync(sl, { level: 5, memLevel: 8, strategy: strat, dictionary: dict }).length;
          const uiPrev = pm === 0 || pm === 4;
          const uiCur = m === 0 || m === 4;
          const switchPen = pm === m ? 0 : uiPrev !== uiCur ? uiSwitchPen : 16;
          const cand = dp[(g - 1) * M + pm] + c + switchPen;
          if (cand < bestVal) {
            bestVal = cand;
            winPm = pm;
          }
        }
        dp[g * M + m] = bestVal;
        par[g * M + m] = winPm;

        const prevLen = tailLens[winPm];
        if (sBytes >= 32768) {
          nextTailBufs[m].set(sl.subarray(sBytes - 32768, sBytes), 0);
          nextTailLens[m] = 32768;
        } else {
          const keepOld = Math.min(prevLen, 32768 - sBytes);
          const dst = nextTailBufs[m];
          if (keepOld > 0) {
            dst.set(tailBufs[winPm].subarray(prevLen - keepOld, prevLen), 0);
          }
          dst.set(sl, keepOld);
          nextTailLens[m] = keepOld + sBytes;
        }
      }
    }

    const tmpB = tailBufs;
    tailBufs = nextTailBufs;
    nextTailBufs = tmpB;
    tailLens.set(nextTailLens);
  }

  const bandModes = new Int32Array(G);
  let curM = 0;
  for (let m = 1; m < M; m++) {
    if (dp[(G - 1) * M + m] < dp[(G - 1) * M + curM]) curM = m;
  }
  for (let g = G - 1; g >= 0; g--) {
    bandModes[g] = curM;
    curM = par[g * M + curM];
  }

  const plan = new Uint8Array(height);
  for (let g = 0; g < G; g++) {
    const y0 = g * H;
    const y1 = Math.min(height, y0 + H);
    const md = bandModes[g];
    for (let ry = y0; ry < y1; ry++) plan[ry] = rowOfMode(ry, md);
  }

  // Exact Row-Level Boundary Snapping at every band transition
  k.u8.set(plan, FILTER_PLAN_BASE);
  k.assembleRaw(height, rowLen);

  for (let g = 1; g < G; g++) {
    const modeAbove = bandModes[g - 1];
    const modeBelow = bandModes[g];
    if (modeAbove === modeBelow) continue;

    const nominalY = g * H;
    const rad = Math.min(8, H - 1);
    const loY = Math.max((g - 1) * H + 1, nominalY - rad);
    const hiY = Math.min(Math.min(height - 1, (g + 1) * H - 1), nominalY + rad);
    const winStartRow = Math.max(0, loY - 8);
    const winEndRow = Math.min(height, hiY + 8);
    const winStartOff = winStartRow * rowLen;
    const winEndOff = winEndRow * rowLen;
    const dict =
      winStartOff === 0 ? undefined : k.u8.subarray(RAW_BASE + Math.max(0, winStartOff - 32768), RAW_BASE + winStartOff);

    let bestSplitY = nominalY;
    let bestBytes = 1e9;

    for (let splitY = loY; splitY <= hiY; splitY++) {
      for (let ry = loY; ry <= hiY; ry++) {
        const ft = rowOfMode(ry, ry < splitY ? modeAbove : modeBelow);
        plan[ry] = ft;
        const src = FILT_BASE + ft * planeSize + ry * rowLen;
        k.u8.copyWithin(RAW_BASE + ry * rowLen, src, src + rowLen);
      }
      const sl = k.u8.subarray(RAW_BASE + winStartOff, RAW_BASE + winEndOff);
      const b0 = deflateSync(sl, dict ? { level: 5, strategy: 0, dictionary: dict } : { level: 5, strategy: 0 }).length;
      const b1 = deflateSync(sl, dict ? { level: 5, strategy: 1, dictionary: dict } : { level: 5, strategy: 1 }).length;
      const b = b0 < b1 ? b0 : b1;
      if (b < bestBytes) {
        bestBytes = b;
        bestSplitY = splitY;
      }
    }

    for (let ry = loY; ry <= hiY; ry++) {
      const ft = rowOfMode(ry, ry < bestSplitY ? modeAbove : modeBelow);
      plan[ry] = ft;
      const src = FILT_BASE + ft * planeSize + ry * rowLen;
      k.u8.copyWithin(RAW_BASE + ry * rowLen, src, src + rowLen);
    }
  }

  return plan;
}

function polishPlanContinuousZlib(
  height: number,
  rowLen: number,
  stride: number,
  basePlan: Uint8Array,
  pairsPlan: Uint8Array,
  exactUpZeros: Uint32Array,
  stripH: number,
  backRows: number,
  fwdRows: number,
  strategy: number,
): Uint8Array {
  const k = getWasmKernels();
  const planeSize = height * rowLen;
  const plan = basePlan.slice();
  k.u8.set(plan, FILTER_PLAN_BASE);
  k.assembleRaw(height, rowLen);

  const savedRows = new Uint8Array(stripH);
  const zOpts = { level: 5, memLevel: 8, strategy };
  const modes = stripH > 1 ? [0, 1, 2, 4, 5, 6] : [0, 1, 2, 4];

  for (let y = 0; y < height; y += stripH) {
    const h = Math.min(stripH, height - y);
    const winStartOff = Math.max(0, (y - backRows) * rowLen);
    const winEndOff = Math.min(height, y + h + fwdRows) * rowLen;
    const winView = k.u8.subarray(RAW_BASE + winStartOff, RAW_BASE + winEndOff);

    for (let r = 0; r < h; r++) savedRows[r] = plan[y + r];

    let bestBytes = deflateSync(winView, zOpts).length;
    let bestMode = -1;

    for (const mode of modes) {
      let same = true;
      for (let r = 0; r < h; r++) {
        const ry = y + r;
        const ft =
          mode < 5
            ? mode
            : mode === 5
              ? ry > 0 && exactUpZeros[ry] === stride
                ? 2
                : 0
              : pairsPlan[ry];
        if (ft !== savedRows[r]) same = false;
        plan[ry] = ft;
      }
      if (same) continue;

      for (let r = 0; r < h; r++) {
        const ry = y + r;
        const ft = plan[ry];
        const srcOff = FILT_BASE + ft * planeSize + ry * rowLen;
        k.u8.copyWithin(RAW_BASE + ry * rowLen, srcOff, srcOff + rowLen);
      }

      const candBytes = deflateSync(winView, zOpts).length;
      if (candBytes < bestBytes) {
        bestBytes = candBytes;
        bestMode = mode;
      }
    }

    for (let r = 0; r < h; r++) {
      const ry = y + r;
      const ft =
        bestMode === -1
          ? savedRows[r]
          : bestMode < 5
            ? bestMode
            : bestMode === 5
              ? ry > 0 && exactUpZeros[ry] === stride
                ? 2
                : 0
              : pairsPlan[ry];
      plan[ry] = ft;
      const srcOff = FILT_BASE + ft * planeSize + ry * rowLen;
      k.u8.copyWithin(RAW_BASE + ry * rowLen, srcOff, srcOff + rowLen);
    }
  }

  return plan;
}

function polishPlanPhotoDictZlib(
  height: number,
  rowLen: number,
  stride: number,
  basePlan: Uint8Array,
  pairsPlan: Uint8Array,
  exactUpZeros: Uint32Array,
  stripH: number,
  backRows: number,
  fwdRows: number,
): Uint8Array {
  const k = getWasmKernels();
  const planeSize = height * rowLen;
  const plan = basePlan.slice();
  k.u8.set(plan, FILTER_PLAN_BASE);
  k.assembleRaw(height, rowLen);

  const savedRows = new Uint8Array(stripH);
  const modes = [0, 1, 2, 4, 5, 6];

  const needDict = rowLen < 2000 ? 24576 : 0;
  const evalWin = (startOff: number, endOff: number): number => {
    const sl = k.u8.subarray(RAW_BASE + startOff, RAW_BASE + endOff);
    const dict =
      needDict === 0 || startOff === 0
        ? undefined
        : k.u8.subarray(RAW_BASE + Math.max(0, startOff - needDict), RAW_BASE + startOff);
    const b0 = deflateSync(sl, dict ? { level: 4, strategy: 0, dictionary: dict } : { level: 4, strategy: 0 }).length;
    const b1 = deflateSync(sl, dict ? { level: 4, strategy: 1, dictionary: dict } : { level: 4, strategy: 1 }).length;
    return b0 < b1 ? b0 : b1;
  };

  for (let y = 0; y < height; y += stripH) {
    const h = Math.min(stripH, height - y);
    const winStartOff = Math.max(0, (y - backRows) * rowLen);
    const winEndOff = Math.min(height, y + h + fwdRows) * rowLen;

    for (let r = 0; r < h; r++) savedRows[r] = plan[y + r];

    let bestBytes = evalWin(winStartOff, winEndOff);
    let bestMode = -1;

    for (const mode of modes) {
      let same = true;
      for (let r = 0; r < h; r++) {
        const ry = y + r;
        const ft =
          mode < 5
            ? mode
            : mode === 5
              ? ry > 0 && exactUpZeros[ry] === stride
                ? 2
                : 0
              : pairsPlan[ry];
        if (ft !== savedRows[r]) same = false;
        plan[ry] = ft;
      }
      if (same) continue;

      for (let r = 0; r < h; r++) {
        const ry = y + r;
        const ft = plan[ry];
        const srcOff = FILT_BASE + ft * planeSize + ry * rowLen;
        k.u8.copyWithin(RAW_BASE + ry * rowLen, srcOff, srcOff + rowLen);
      }

      const candBytes = evalWin(winStartOff, winEndOff);
      if (candBytes < bestBytes) {
        bestBytes = candBytes;
        bestMode = mode;
      }
    }

    for (let r = 0; r < h; r++) {
      const ry = y + r;
      const ft =
        bestMode === -1
          ? savedRows[r]
          : bestMode < 5
            ? bestMode
            : bestMode === 5
              ? ry > 0 && exactUpZeros[ry] === stride
                ? 2
                : 0
              : pairsPlan[ry];
      plan[ry] = ft;
      const srcOff = FILT_BASE + ft * planeSize + ry * rowLen;
      k.u8.copyWithin(RAW_BASE + ry * rowLen, srcOff, srcOff + rowLen);
    }
  }

  return plan;
}

export interface FilterCandidateResult {
  name: string;
  plan: Uint8Array;
  estBytes: number;
  isPhoto: boolean;
  exactUpMask: Uint8Array;
}

export function findBestFilterPlans(
  width: number,
  height: number,
  bpp: number,
  samples: Uint8Array,
  isPalette: boolean,
  fastSecondaryPalette = false,
): FilterCandidateResult[] {
  const k = getWasmKernels();
  const stride = width * bpp;
  const rowLen = stride + 1;
  const planeSize = height * rowLen;

  k.u8.set(samples, SAMPLES_BASE);
  k.precomputeFilters(width, height, bpp);

  const minsumPlan = new Uint8Array(height);
  const pairsPlan = new Uint8Array(height);
  const exactUpZeros = new Uint32Array(height);
  const exactUpMask = new Uint8Array(height);
  const seenPairs = new Uint32Array(65536);
  let stamp = 1;

  for (let y = 0; y < height; y++) {
    let bestSum = 1e18;
    let bestSumFt = 0;
    let bestPairs = 1e18;
    let bestPairsFt = 0;

    for (let ft = 0; ft < 5; ft++) {
      const rowOff = FILT_BASE + ft * planeSize + y * rowLen + 1;
      let s = 0;
      let zeros = 0;
      for (let i = 0; i < stride; i++) {
        const v = k.u8[rowOff + i];
        if (v === 0) zeros++;
        s += v < 128 ? v : 256 - v;
      }
      if (ft === 2) {
        exactUpZeros[y] = zeros;
        if (y > 0 && zeros === stride) exactUpMask[y] = 1;
      }
      if (s < bestSum) {
        bestSum = s;
        bestSumFt = ft;
      }

      stamp++;
      let pCnt = 0;
      let prevB = k.u8[rowOff];
      for (let i = 1; i < stride; i++) {
        const curB = k.u8[rowOff + i];
        const pair = (prevB << 8) | curB;
        prevB = curB;
        if (seenPairs[pair] !== stamp) {
          seenPairs[pair] = stamp;
          pCnt++;
        }
      }
      if (pCnt < bestPairs) {
        bestPairs = pCnt;
        bestPairsFt = ft;
      }
    }
    minsumPlan[y] = bestSumFt;
    pairsPlan[y] = bestPairsFt;
  }

  const candidates: Array<{ name: string; plan: Uint8Array }> = [];

  const fixedPlans: Uint8Array[] = [];
  for (let ft = 0; ft < 5; ft++) {
    const p = new Uint8Array(height);
    p.fill(ft);
    if (ft === 2 && height > 0) p[0] = 0;
    fixedPlans.push(p);
    if (!isPalette || ft !== 3) addUniquePlan(candidates, `fixed-${ft}`, p);
  }

  addUniquePlan(candidates, 'minsum', minsumPlan);
  addUniquePlan(candidates, 'pairs', pairsPlan);

  const exactUp0 = new Uint8Array(height);
  for (let y = 0; y < height; y++) {
    exactUp0[y] = exactUpMask[y] ? 2 : 0;
  }
  addUniquePlan(candidates, 'exactUp-0', exactUp0);

  for (const baseFt of isPalette ? [0, 1] : [0, 1, 4]) {
    if (baseFt !== 0) {
      const exactUp = new Uint8Array(height);
      for (let y = 0; y < height; y++) {
        exactUp[y] = exactUpMask[y] ? 2 : baseFt;
      }
      addUniquePlan(candidates, `exactUp-${baseFt}`, exactUp);
    }

    const streakUp = new Uint8Array(height);
    for (let y = 0; y < height; y++) {
      const curEq = exactUpMask[y] === 1;
      const adjEq = (y > 1 && exactUpMask[y - 1] === 1) || (y + 1 < height && exactUpMask[y + 1] === 1);
      streakUp[y] = curEq && adjEq ? 2 : baseFt;
    }
    addUniquePlan(candidates, `streak2Up-${baseFt}`, streakUp);
  }

  // Regime A: Compact 1-bpp Palette Screenshot (i001, i005)
  if (isPalette) {
    if (fastSecondaryPalette) {
      const mpTsp = buildMarginalZlibPlan(height, rowLen, 12, exactUpZeros, stride, constants.Z_DEFAULT_STRATEGY, 6, 16384);
      addUniquePlan(candidates, 'margZ-tsp-H12', mpTsp);
    } else {
      const mp12 = buildMarginalZlibPlan(height, rowLen, 12, exactUpZeros, stride, constants.Z_DEFAULT_STRATEGY, 7, 24576);
      addUniquePlan(candidates, 'margZ-H12-L7', mp12);

      const bilat = buildBilateralWindowPlan(height, rowLen, stride, exactUpZeros, pairsPlan, fixedPlans[0], [36, 12, 4], 7);
      addUniquePlan(candidates, 'bilat-36-12-4', bilat);
    }

    const scored = candidates.map((c) => ({
      name: c.name,
      plan: c.plan,
      estBytes: evalPlanBandedZlibBytes(height, rowLen, c.plan, undefined, 5).bytes,
      isPhoto: false,
      exactUpMask,
    }));
    scored.sort((a, b) => a.estBytes - b.estBytes);
    return scored;
  }

  // Detect Photo-Dominant (i003, i004, i006) vs UI/Gradient/Hybrid Screenshot (i002, i007, i008)
  const ev0 = evalPlanFullZlibBytes(height, rowLen, exactUp0, 6);
  const ev4 = evalPlanFullZlibBytes(height, rowLen, fixedPlans[4], 6);
  const isPhotoDominant = ev4.bytes < ev0.bytes;

  // Regime B: Photo-Dominant Screenshot (i003, i004, i006, and full-screen photos)
  if (isPhotoDominant) {
    const photoCandidates: Array<{ name: string; plan: Uint8Array }> = [];
    for (const ft of [1, 2, 3, 4]) addUniquePlan(photoCandidates, `fixed-${ft}`, fixedPlans[ft]);
    addUniquePlan(photoCandidates, 'minsum', minsumPlan);
    addUniquePlan(photoCandidates, 'pairs', pairsPlan);

    if (bpp <= 2) {
      const bruteS0 = buildDictBruteRowPlan(height, rowLen, [0, 1, 2, 3, 4], constants.Z_DEFAULT_STRATEGY, 32768);
      addUniquePlan(photoCandidates, 'dictBrute-s0', bruteS0);
    }

    const photoS1 = buildDictBruteRowPlan(height, rowLen, [1, 2, 3, 4], constants.Z_FILTERED, 32768);
    addUniquePlan(photoCandidates, 'photoBrute-s1', photoS1);

    const macroVit = buildMacroBandViterbiPlan(height, rowLen, exactUp0, photoS1, 12, 52);
    addUniquePlan(photoCandidates, 'macroViterbi6', macroVit);

    const scored = photoCandidates.map((c) => ({
      name: c.name,
      plan: c.plan,
      estBytes: evalPlanBandedZlibBytes(height, rowLen, c.plan, undefined, 5).bytes,
      isPhoto: true,
      exactUpMask,
    }));
    scored.sort((a, b) => a.estBytes - b.estBytes);

    const bestSeed = scored[0];
    // Run strip polish on normal/medium photos; skip on >=210 KB dense noisy photos to keep wall time bounded
    if (bestSeed.estBytes < 210000) {
      const pol = polishPlanPhotoDictZlib(height, rowLen, stride, bestSeed.plan, pairsPlan, exactUpZeros, 8, 5, 5);
      if (!arraysEqual(pol, bestSeed.plan)) {
        const polBytes = evalPlanBandedZlibBytes(height, rowLen, pol, undefined, 5).bytes;
        if (polBytes < bestSeed.estBytes) {
          scored.push({ name: `${bestSeed.name}+pol8`, plan: pol, estBytes: polBytes, isPhoto: true, exactUpMask });
          scored.sort((a, b) => a.estBytes - b.estBytes);
        }
      }
    }
    return scored;
  }

  // Regime C: UI / Gradient / Hybrid-Gallery Screenshot (i002, i007, i008)
  const uiCandidates: Array<{ name: string; plan: Uint8Array }> = [];
  for (const ft of [0, 1, 2, 3, 4]) addUniquePlan(uiCandidates, `fixed-${ft}`, fixedPlans[ft]);
  addUniquePlan(uiCandidates, 'minsum', minsumPlan);
  addUniquePlan(uiCandidates, 'pairs', pairsPlan);
  addUniquePlan(uiCandidates, 'exactUp-0', exactUp0);

  const pairsExactUp = pairsPlan.slice();
  for (let y = 1; y < height; y++) {
    if (exactUpMask[y]) pairsExactUp[y] = 2;
  }
  addUniquePlan(uiCandidates, 'pairs-exactUp', pairsExactUp);

  const evalUiFull = (p: Uint8Array, lv: number): number => {
    k.u8.set(p, FILTER_PLAN_BASE);
    k.assembleRaw(height, rowLen);
    return deflateSync(k.u8.subarray(RAW_BASE, RAW_BASE + planeSize), {
      level: lv,
      memLevel: 9,
      strategy: constants.Z_DEFAULT_STRATEGY,
    }).length;
  };

  const bF0 = evalUiFull(fixedPlans[0], 6);
  const bPairs = evalUiFull(pairsPlan, 6);
  const domStrat = constants.Z_DEFAULT_STRATEGY;
  const hasGradientBands = bPairs < bF0;

  const margScales = hasGradientBands ? [12, 3, 1] : [16, 4];
  for (const sh of margScales) {
    const mp = buildMarginalZlibPlan(height, rowLen, sh, exactUpZeros, stride, domStrat, 3, 16384);
    addUniquePlan(uiCandidates, `margZ-H${sh}`, mp);
  }

  if (bpp === 4 && ev4.bytes <= ev0.bytes * 1.08) {
    const macroVitUi = buildMacroBandViterbiPlan(height, rowLen, exactUp0, pairsPlan, 12, 52);
    addUniquePlan(uiCandidates, 'macroViterbi6-ui', macroVitUi);
  }

  const evalLv = bpp === 1 ? 8 : 6;
  const scored: Array<FilterCandidateResult & { strat: number }> = uiCandidates.map((c) => ({
    name: c.name,
    plan: c.plan,
    estBytes: evalUiFull(c.plan, evalLv),
    strat: domStrat,
    isPhoto: false,
    exactUpMask,
  }));
  scored.sort((a, b) => a.estBytes - b.estBytes);

  // Continuous-Window Causal-Cone Polish on Top Distinct Winners
  const topCount =
    bpp === 1
      ? 1
      : scored.length > 1 && scored[1].estBytes <= scored[0].estBytes * 1.015
        ? 2
        : 1;
  const backHi = bpp === 1 ? 16 : 8;
  const backLo = bpp === 1 ? 10 : 5;
  for (let i = 0; i < topCount; i++) {
    const seed = scored[i];
    let pol = polishPlanContinuousZlib(height, rowLen, stride, seed.plan, pairsPlan, exactUpZeros, 16, backHi, backHi, seed.strat);
    pol = polishPlanContinuousZlib(height, rowLen, stride, pol, pairsPlan, exactUpZeros, 4, backLo, backLo, seed.strat);
    if (!arraysEqual(pol, seed.plan)) {
      const bPol = evalUiFull(pol, evalLv);
      if (bPol < seed.estBytes) {
        scored.push({
          name: `${seed.name}+cpol`,
          plan: pol,
          estBytes: bPol,
          strat: domStrat,
          isPhoto: false,
          exactUpMask,
        });
      }
    }
  }
  scored.sort((a, b) => a.estBytes - b.estBytes);

  // On 1-bpp UI/greyscale screenshots (e.g. i008), run Pure-4 Macro-Band Viterbi+Snap to catch embedded photo galleries
  if (bpp === 1) {
    const pureVit4 = buildPure4ViterbiPlan(height, rowLen, 8, 26);
    if (!arraysEqual(pureVit4, scored[0].plan)) {
      scored.splice(1, 0, {
        name: 'pureViterbi4',
        plan: pureVit4,
        estBytes: scored[0].estBytes + 8,
        strat: domStrat,
        isPhoto: false,
        exactUpMask,
      });
    }
  }

  return scored.map(({ name, plan, estBytes, isPhoto, exactUpMask: m }) => ({
    name,
    plan,
    estBytes,
    isPhoto,
    exactUpMask: m,
  }));
}
