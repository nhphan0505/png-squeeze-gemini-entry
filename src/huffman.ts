import { adler32 } from './png.ts';

export const LEN_BASE = new Uint16Array([
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
  35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
]);

export const LEN_EXTRA = new Uint8Array([
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
  3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
]);

export const DIST_BASE = new Uint16Array([
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
  257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
]);

export const DIST_EXTRA = new Uint8Array([
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
  7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
]);

export const PRECODE_ORDER = new Uint8Array([
  16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
]);

export const LEN_CODE = new Uint8Array(259);
export const DIST_CODE = new Uint8Array(32769);

(() => {
  for (let s = 0; s < 28; s++) {
    const start = LEN_BASE[s];
    const end = s === 27 ? 258 : LEN_BASE[s + 1];
    for (let l = start; l < end; l++) LEN_CODE[l] = s;
  }
  LEN_CODE[258] = 28;

  for (let s = 0; s < 30; s++) {
    const start = DIST_BASE[s];
    const end = s === 29 ? 32769 : DIST_BASE[s + 1];
    for (let d = start; d < end; d++) DIST_CODE[d] = s;
  }
})();

export const FIXED_LIT_LEN_LENGTHS = (() => {
  const a = new Uint8Array(288);
  for (let i = 0; i <= 143; i++) a[i] = 8;
  for (let i = 144; i <= 255; i++) a[i] = 9;
  for (let i = 256; i <= 279; i++) a[i] = 7;
  for (let i = 280; i <= 287; i++) a[i] = 8;
  return a;
})();

export const FIXED_DIST_LENGTHS = (() => {
  const a = new Uint8Array(32);
  a.fill(5);
  return a;
})();

function reverseBits(code: number, len: number): number {
  let res = 0;
  for (let i = 0; i < len; i++) {
    res = (res << 1) | (code & 1);
    code >>>= 1;
  }
  return res;
}

export function buildCanonicalCodes(lengths: Uint8Array): Uint16Array {
  const maxBits = 16;
  const blCount = new Uint16Array(maxBits);
  for (let i = 0; i < lengths.length; i++) {
    const l = lengths[i];
    if (l > 0) blCount[l]++;
  }
  const nextCode = new Uint16Array(maxBits);
  let code = 0;
  for (let bits = 1; bits < maxBits; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Uint16Array(lengths.length);
  for (let n = 0; n < lengths.length; n++) {
    const len = lengths[n];
    if (len !== 0) {
      codes[n] = reverseBits(nextCode[len]++, len);
    }
  }
  return codes;
}

export const FIXED_LIT_LEN_CODES = buildCanonicalCodes(FIXED_LIT_LEN_LENGTHS);
export const FIXED_DIST_CODES = buildCanonicalCodes(FIXED_DIST_LENGTHS);

const PM_SYMS = new Int32Array(288);
const PM_SORTED_W = new Float64Array(288);
const PM_BUF_A = new Float64Array(576);
const PM_BUF_B = new Float64Array(576);
const PM_IS_PKG = new Uint8Array(16 * 576);
const PM_LEAF_CNT = new Uint8Array(288);
const SHELL_GAPS = [57, 23, 10, 4, 1];

/**
 * Exact Length-Limited Canonical Huffman via Zero-Allocation Package-Merge (Katajainen / Larmore-Hirschberg).
 * Guarantees optimal bit lengths <= maxBits for arbitrary symbol frequencies.
 */
export function buildCodeLengths(
  freqs: Uint32Array,
  numSyms: number,
  maxBits: number,
  out?: Uint8Array,
): Uint8Array {
  const lengths = out ?? new Uint8Array(numSyms);
  if (out) lengths.fill(0, 0, numSyms);
  let m = 0;
  for (let i = 0; i < numSyms; i++) {
    if (freqs[i] > 0) PM_SYMS[m++] = i;
  }
  if (m === 0) return lengths;
  if (m === 1) {
    lengths[PM_SYMS[0]] = 1;
    return lengths;
  }

  for (let gi = 0; gi < 5; gi++) {
    const gap = SHELL_GAPS[gi];
    for (let i = gap; i < m; i++) {
      const sym = PM_SYMS[i];
      const fw = freqs[sym];
      let j = i;
      while (j >= gap) {
        const prevSym = PM_SYMS[j - gap];
        const pfw = freqs[prevSym];
        if (pfw > fw || (pfw === fw && prevSym > sym)) {
          PM_SYMS[j] = prevSym;
          j -= gap;
        } else {
          break;
        }
      }
      PM_SYMS[j] = sym;
    }
  }

  for (let i = 0; i < m; i++) PM_SORTED_W[i] = freqs[PM_SYMS[i]];

  if ((1 << maxBits) < m) {
    throw new Error(`Too many symbols ${m} for maxBits ${maxBits}`);
  }

  PM_IS_PKG.fill(0, 0, m);
  let prevW = PM_SORTED_W;
  let prevLen = m;

  for (let d = 1; d < maxBits; d++) {
    const numPairs = prevLen >> 1;
    const total = m + numPairs;
    const curW = (d & 1) === 1 ? PM_BUF_A : PM_BUF_B;
    const pkgBase = d * 576;
    let li = 0;
    let pi = 0;
    let outIdx = 0;
    while (li < m && pi < numPairs) {
      const lw = PM_SORTED_W[li];
      const pw = prevW[pi * 2] + prevW[pi * 2 + 1];
      if (lw <= pw) {
        curW[outIdx] = lw;
        PM_IS_PKG[pkgBase + outIdx] = 0;
        li++;
      } else {
        curW[outIdx] = pw;
        PM_IS_PKG[pkgBase + outIdx] = 1;
        pi++;
      }
      outIdx++;
    }
    while (li < m) {
      curW[outIdx] = PM_SORTED_W[li++];
      PM_IS_PKG[pkgBase + outIdx] = 0;
      outIdx++;
    }
    while (pi < numPairs) {
      curW[outIdx] = prevW[pi * 2] + prevW[pi * 2 + 1];
      PM_IS_PKG[pkgBase + outIdx] = 1;
      pi++;
      outIdx++;
    }
    prevW = curW;
    prevLen = total;
  }

  let take = 2 * (m - 1);
  PM_LEAF_CNT.fill(0, 0, m);
  for (let d = maxBits - 1; d >= 0; d--) {
    const pkgBase = d * 576;
    let pkgTaken = 0;
    let leafTaken = 0;
    for (let k = 0; k < take; k++) {
      if (PM_IS_PKG[pkgBase + k] === 1) pkgTaken++;
      else leafTaken++;
    }
    for (let j = 0; j < leafTaken; j++) PM_LEAF_CNT[j]++;
    take = pkgTaken * 2;
  }

  for (let j = 0; j < m; j++) {
    lengths[PM_SYMS[j]] = PM_LEAF_CNT[j];
  }
  return lengths;
}

const RLE_VARIANTS: ReadonlyArray<[number, number]> = [
  [3, 3],
  [4, 3],
  [999, 3],
  [3, 4],
];

const FAST_LL = new Uint8Array(286);
const FAST_DL = new Uint8Array(30);
const FAST_COMB = new Uint8Array(320);
const FAST_PRE_FREQ = new Uint32Array(19);
const FAST_PRE_LEN = new Uint8Array(19);

function scorePrecodeFreqsFast(freqs: Uint32Array): number {
  let activePre = 0;
  let singlePre = -1;
  for (let p = 0; p < 19; p++) {
    if (freqs[p] > 0) {
      activePre++;
      singlePre = p;
    }
  }
  if (activePre === 1) {
    FAST_PRE_LEN.fill(0);
    FAST_PRE_LEN[singlePre] = 1;
    FAST_PRE_LEN[singlePre === 0 ? 8 : 0] = 1;
  } else {
    buildCodeLengths(freqs, 19, 7, FAST_PRE_LEN);
  }
  let hclen = 19;
  while (hclen > 4 && FAST_PRE_LEN[PRECODE_ORDER[hclen - 1]] === 0) hclen--;
  let hBits = 17 + hclen * 3;
  for (let p = 0; p < 19; p++) {
    const f = freqs[p];
    if (f > 0) {
      const extraB = p === 16 ? 2 : p === 17 ? 3 : p === 18 ? 7 : 0;
      hBits += f * (FAST_PRE_LEN[p] + extraB);
    }
  }
  return hBits;
}

/**
 * Zero-allocation exact 15-bit Dynamic Huffman bit-length evaluator for hot block-splitting inner loops.
 */
export function computeDynamicBlockBitsFast(litFreq: Uint32Array, distFreq: Uint32Array): number {
  if (litFreq[256] === 0) litFreq[256] = 1;
  buildCodeLengths(litFreq, 286, 15, FAST_LL);

  let activeDist = 0;
  let singleDistSym = -1;
  for (let d = 0; d < 30; d++) {
    if (distFreq[d] > 0) {
      activeDist++;
      singleDistSym = d;
    }
  }
  if (activeDist === 0) {
    FAST_DL.fill(0);
  } else if (activeDist === 1) {
    FAST_DL.fill(0);
    FAST_DL[singleDistSym] = 1;
    FAST_DL[singleDistSym === 0 ? 1 : 0] = 1;
  } else {
    buildCodeLengths(distFreq, 30, 15, FAST_DL);
  }

  let hlit = 286;
  while (hlit > 257 && FAST_LL[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && FAST_DL[hdist - 1] === 0) hdist--;

  const combLen = hlit + hdist;
  for (let i = 0; i < hlit; i++) FAST_COMB[i] = FAST_LL[i];
  for (let i = 0; i < hdist; i++) FAST_COMB[hlit + i] = FAST_DL[i];

  let payloadBits = 0;
  for (let s = 0; s < 257; s++) {
    const f = litFreq[s];
    if (f > 0) payloadBits += f * FAST_LL[s];
  }
  for (let s = 257; s < 286; s++) {
    const f = litFreq[s];
    if (f > 0) payloadBits += f * (FAST_LL[s] + LEN_EXTRA[s - 257]);
  }
  for (let s = 0; s < 30; s++) {
    const f = distFreq[s];
    if (f > 0) payloadBits += f * (FAST_DL[s] + DIST_EXTRA[s]);
  }

  let bestHBits = 1e9;
  for (let v = 0; v < 4; v++) {
    const minRepeat16 = RLE_VARIANTS[v][0];
    const minZero17 = RLE_VARIANTS[v][1];
    FAST_PRE_FREQ.fill(0);
    let i = 0;
    while (i < combLen) {
      const val = FAST_COMB[i];
      let run = 1;
      while (i + run < combLen && FAST_COMB[i + run] === val) run++;
      if (val === 0) {
        let rem = run;
        while (rem >= 11) {
          const step = rem > 138 ? 138 : rem;
          FAST_PRE_FREQ[18]++;
          rem -= step;
        }
        if (rem >= minZero17 && rem >= 3) {
          FAST_PRE_FREQ[17]++;
          rem = 0;
        }
        if (rem > 0) FAST_PRE_FREQ[0] += rem;
      } else {
        FAST_PRE_FREQ[val]++;
        let rem = run - 1;
        if (rem >= minRepeat16) {
          while (rem >= 3) {
            const step = rem > 6 ? 6 : rem;
            FAST_PRE_FREQ[16]++;
            rem -= step;
          }
        }
        if (rem > 0) FAST_PRE_FREQ[val] += rem;
      }
      i += run;
    }
    const hb = scorePrecodeFreqsFast(FAST_PRE_FREQ);
    if (hb < bestHBits) bestHBits = hb;
  }

  return bestHBits + payloadBits;
}

interface PrecodeStream {
  syms: Uint8Array;
  extra: Uint8Array;
  count: number;
  freqs: Uint32Array;
}

function encodePrecodeRle(combined: Uint8Array, minRepeat16: number, minZero17: number): PrecodeStream {
  const n = combined.length;
  const syms = new Uint8Array(n);
  const extra = new Uint8Array(n);
  const freqs = new Uint32Array(19);
  let count = 0;
  let i = 0;

  while (i < n) {
    const v = combined[i];
    let run = 1;
    while (i + run < n && combined[i + run] === v) run++;

    if (v === 0) {
      let rem = run;
      while (rem >= 11) {
        const step = rem > 138 ? 138 : rem;
        syms[count] = 18;
        extra[count] = step - 11;
        freqs[18]++;
        count++;
        rem -= step;
      }
      if (rem >= minZero17 && rem >= 3) {
        syms[count] = 17;
        extra[count] = rem - 3;
        freqs[17]++;
        count++;
        rem = 0;
      }
      while (rem > 0) {
        syms[count] = 0;
        extra[count] = 0;
        freqs[0]++;
        count++;
        rem--;
      }
    } else {
      syms[count] = v;
      extra[count] = 0;
      freqs[v]++;
      count++;
      let rem = run - 1;
      if (rem >= minRepeat16) {
        while (rem >= 3) {
          const step = rem > 6 ? 6 : rem;
          syms[count] = 16;
          extra[count] = step - 3;
          freqs[16]++;
          count++;
          rem -= step;
        }
      }
      while (rem > 0) {
        syms[count] = v;
        extra[count] = 0;
        freqs[v]++;
        count++;
        rem--;
      }
    }
    i += run;
  }
  return { syms, extra, count, freqs };
}

export interface EncodedDynamicHeader {
  hlit: number;
  hdist: number;
  hclen: number;
  litLenLengths: Uint8Array;
  distLengths: Uint8Array;
  preLengths: Uint8Array;
  rleSyms: Uint8Array;
  rleExtra: Uint8Array;
  rleCount: number;
  headerBits: number;
  totalBits: number;
}

const DP_SYM_COST = new Float64Array(19);
const DP_RUN_ENDS = new Int32Array(320);
const DP_COST = new Float64Array(321);
const DP_CHOICE_SYM = new Uint8Array(320);
const DP_CHOICE_STEP = new Uint8Array(320);
const DP_CHOICE_EXTRA = new Uint8Array(320);

function encodePrecodeOptimalDp(combined: Uint8Array, seedPreLengths: Uint8Array): PrecodeStream {
  const n = combined.length;
  for (let s = 0; s < 19; s++) {
    DP_SYM_COST[s] = seedPreLengths[s] > 0 ? seedPreLengths[s] : 6.5;
  }

  for (let i = n - 1; i >= 0; i--) {
    DP_RUN_ENDS[i] = i + 1 < n && combined[i + 1] === combined[i] ? DP_RUN_ENDS[i + 1] : i + 1;
  }

  DP_COST[n] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const v = combined[i];
    const rem = DP_RUN_ENDS[i] - i;

    let best = DP_SYM_COST[v] + DP_COST[i + 1];
    let bSym = v;
    let bStep = 1;
    let bExtra = 0;

    if (v === 0) {
      const max17 = rem < 10 ? rem : 10;
      const c17 = DP_SYM_COST[17] + 3;
      for (let step = 3; step <= max17; step++) {
        const cand = c17 + DP_COST[i + step];
        if (cand < best) {
          best = cand;
          bSym = 17;
          bStep = step;
          bExtra = step - 3;
        }
      }
      const max18 = rem < 138 ? rem : 138;
      const c18 = DP_SYM_COST[18] + 7;
      for (let step = 11; step <= max18; step++) {
        const cand = c18 + DP_COST[i + step];
        if (cand < best) {
          best = cand;
          bSym = 18;
          bStep = step;
          bExtra = step - 11;
        }
      }
    } else if (i > 0 && combined[i - 1] === v && rem >= 3) {
      const max16 = rem < 6 ? rem : 6;
      const c16 = DP_SYM_COST[16] + 2;
      for (let step = 3; step <= max16; step++) {
        const cand = c16 + DP_COST[i + step];
        if (cand < best) {
          best = cand;
          bSym = 16;
          bStep = step;
          bExtra = step - 3;
        }
      }
    }

    DP_COST[i] = best;
    DP_CHOICE_SYM[i] = bSym;
    DP_CHOICE_STEP[i] = bStep;
    DP_CHOICE_EXTRA[i] = bExtra;
  }

  const syms = new Uint8Array(n);
  const extra = new Uint8Array(n);
  const freqs = new Uint32Array(19);
  let count = 0;
  let pos = 0;
  while (pos < n) {
    const s = DP_CHOICE_SYM[pos];
    syms[count] = s;
    extra[count] = DP_CHOICE_EXTRA[pos];
    freqs[s]++;
    count++;
    pos += DP_CHOICE_STEP[pos];
  }
  return { syms, extra, count, freqs };
}

function scorePrecodeStream(rle: PrecodeStream): { hBits: number; preLengths: Uint8Array; hclen: number } {
  let activePre = 0;
  let singlePre = -1;
  for (let p = 0; p < 19; p++) {
    if (rle.freqs[p] > 0) {
      activePre++;
      singlePre = p;
    }
  }
  let preLengths: Uint8Array;
  if (activePre === 1) {
    preLengths = new Uint8Array(19);
    preLengths[singlePre] = 1;
    preLengths[singlePre === 0 ? 8 : 0] = 1;
  } else {
    preLengths = buildCodeLengths(rle.freqs, 19, 7);
  }

  let hclen = 19;
  while (hclen > 4 && preLengths[PRECODE_ORDER[hclen - 1]] === 0) hclen--;

  let hBits = 3 + 5 + 5 + 4 + hclen * 3;
  for (let p = 0; p < 19; p++) {
    const f = rle.freqs[p];
    if (f > 0) {
      const extraB = p === 16 ? 2 : p === 17 ? 3 : p === 18 ? 7 : 0;
      hBits += f * (preLengths[p] + extraB);
    }
  }
  return { hBits, preLengths, hclen };
}

function encodeBestHeaderFromLengths(
  litFreq: Uint32Array,
  distFreq: Uint32Array,
  litLenLengths: Uint8Array,
  distLengths: Uint8Array,
  exactRleDp: boolean,
): EncodedDynamicHeader {
  let hlit = 286;
  while (hlit > 257 && litLenLengths[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLengths[hdist - 1] === 0) hdist--;

  const combined = new Uint8Array(hlit + hdist);
  combined.set(litLenLengths.subarray(0, hlit), 0);
  combined.set(distLengths.subarray(0, hdist), hlit);

  let payloadBits = 0;
  for (let s = 0; s < 257; s++) {
    if (litFreq[s] > 0) payloadBits += litFreq[s] * litLenLengths[s];
  }
  for (let s = 257; s < 286; s++) {
    if (litFreq[s] > 0) payloadBits += litFreq[s] * (litLenLengths[s] + LEN_EXTRA[s - 257]);
  }
  for (let s = 0; s < 30; s++) {
    if (distFreq[s] > 0) payloadBits += distFreq[s] * (distLengths[s] + DIST_EXTRA[s]);
  }

  let bestHeaderBits = 1e9;
  let bestRle: PrecodeStream | null = null;
  let bestPreLengths: Uint8Array | null = null;
  let bestHclen = 4;

  for (let v = 0; v < RLE_VARIANTS.length; v++) {
    const [m16, m17] = RLE_VARIANTS[v];
    const rle = encodePrecodeRle(combined, m16, m17);
    const sc = scorePrecodeStream(rle);
    if (sc.hBits < bestHeaderBits) {
      bestHeaderBits = sc.hBits;
      bestRle = rle;
      bestPreLengths = sc.preLengths;
      bestHclen = sc.hclen;
    }
  }

  if (exactRleDp) {
    let dpSeedLengths = bestPreLengths!;
    for (let dpIter = 0; dpIter < 3; dpIter++) {
      const dpRle = encodePrecodeOptimalDp(combined, dpSeedLengths);
      const sc = scorePrecodeStream(dpRle);
      dpSeedLengths = sc.preLengths;
      if (sc.hBits < bestHeaderBits) {
        bestHeaderBits = sc.hBits;
        bestRle = dpRle;
        bestPreLengths = sc.preLengths;
        bestHclen = sc.hclen;
      }
    }
  }

  return {
    hlit,
    hdist,
    hclen: bestHclen,
    litLenLengths,
    distLengths,
    preLengths: bestPreLengths!,
    rleSyms: bestRle!.syms,
    rleExtra: bestRle!.extra,
    rleCount: bestRle!.count,
    headerBits: bestHeaderBits,
    totalBits: bestHeaderBits + payloadBits,
  };
}

export function scoreCombinedHeaderBitsFast(combined: Uint8Array): number {
  let bestHeaderBits = 1e9;
  for (let v = 0; v < RLE_VARIANTS.length; v++) {
    const [m16, m17] = RLE_VARIANTS[v];
    const rle = encodePrecodeRle(combined, m16, m17);
    const sc = scorePrecodeStream(rle);
    if (sc.hBits < bestHeaderBits) bestHeaderBits = sc.hBits;
  }
  return bestHeaderBits;
}

function buildDynamicBlockSpecForCaps(
  litFreq: Uint32Array,
  distFreq: Uint32Array,
  maxLitBits: number,
  maxDistBits: number,
  exactRleDp: boolean,
): EncodedDynamicHeader {
  const litLenLengths = buildCodeLengths(litFreq, 286, maxLitBits);

  let activeDist = 0;
  let singleDistSym = -1;
  for (let d = 0; d < 30; d++) {
    if (distFreq[d] > 0) {
      activeDist++;
      singleDistSym = d;
    }
  }
  let distLengths: Uint8Array;
  if (activeDist === 0) {
    distLengths = new Uint8Array(30);
  } else if (activeDist === 1) {
    distLengths = new Uint8Array(30);
    distLengths[singleDistSym] = 1;
    distLengths[singleDistSym === 0 ? 1 : 0] = 1;
  } else {
    distLengths = buildCodeLengths(distFreq, 30, maxDistBits);
  }

  return encodeBestHeaderFromLengths(litFreq, distFreq, litLenLengths, distLengths, exactRleDp);
}

/**
 * Kraft-Exact Header RLE Repair:
 * 1) Bidirectional equal-pair swaps (`L+1 <-> L`) on `litLenLengths` and `distLengths`.
 * 2) Kraft 0-Hole Bridge (`0 -> L` on an isolated unused hole paired with `L-1 -> L` demotion, `2^{-(L-1)} = 2^{-L} + 2^{-L}`).
 */
function repairHeaderRleKraftExact(
  litFreq: Uint32Array,
  distFreq: Uint32Array,
  seed: EncodedDynamicHeader,
): EncodedDynamicHeader {
  let best = seed;
  const ll = seed.litLenLengths.slice();
  const dl = seed.distLengths.slice();
  const hlit = seed.hlit;
  const hdist = seed.hdist;

  for (let pass = 0; pass < 2; pass++) {
    let changed = false;

    // 1a. Down-swap u: lu -> lu - 1, isolated donor v: lu - 1 -> lu
    for (let u = 0; u < hlit; u++) {
      const lu = ll[u];
      if (lu < 2) continue;
      const targetL = lu - 1;
      const leftMatch = u > 0 && ll[u - 1] === targetL;
      const rightMatch = u + 1 < hlit && ll[u + 1] === targetL;
      if (!leftMatch && !rightMatch) continue;

      let bestV = -1;
      let bestVf = 0x7fffffff;
      for (let v = 0; v < hlit; v++) {
        if (v === u || ll[v] !== targetL) continue;
        if ((v > 0 && ll[v - 1] === targetL) || (v + 1 < hlit && ll[v + 1] === targetL)) continue;
        const vf = litFreq[v];
        if (vf < bestVf) {
          bestVf = vf;
          bestV = v;
        }
      }
      if (bestV === -1 || bestVf - litFreq[u] > 14) continue;

      ll[u] = targetL;
      ll[bestV] = lu;
      const cand = encodeBestHeaderFromLengths(litFreq, distFreq, ll.slice(), dl.slice(), true);
      if (cand.totalBits < best.totalBits) {
        best = cand;
        changed = true;
      } else {
        ll[u] = lu;
        ll[bestV] = targetL;
      }
    }

    // 1b. Up-swap u: lu -> lu + 1 when bridging [lu+1, lu, lu+1], paired with highest-freq isolated v: lu + 1 -> lu
    for (let u = 1; u + 1 < hlit; u++) {
      const lu = ll[u];
      if (lu < 1 || lu >= 15) continue;
      const targetL = lu + 1;
      if (ll[u - 1] !== targetL || ll[u + 1] !== targetL) continue;

      let bestV = -1;
      let bestVf = -1;
      for (let v = 0; v < hlit; v++) {
        if (v === u || v === u - 1 || v === u + 1 || ll[v] !== targetL) continue;
        if ((v > 0 && ll[v - 1] === targetL) && (v + 1 < hlit && ll[v + 1] === targetL)) continue;
        const vf = litFreq[v];
        if (vf > bestVf) {
          bestVf = vf;
          bestV = v;
        }
      }
      if (bestV === -1 || litFreq[u] - bestVf > 14) continue;

      ll[u] = targetL;
      ll[bestV] = lu;
      const cand = encodeBestHeaderFromLengths(litFreq, distFreq, ll.slice(), dl.slice(), true);
      if (cand.totalBits < best.totalBits) {
        best = cand;
        changed = true;
      } else {
        ll[u] = lu;
        ll[bestV] = targetL;
      }
    }

    // 2a. Kraft 1-Wide 0-Hole Bridge & Run-Boundary Extension (0 -> L paired with L-1 -> L)
    for (let hole = 0; hole < hlit; hole++) {
      if (ll[hole] !== 0 || litFreq[hole] !== 0) continue;
      const leftL = hole > 0 ? ll[hole - 1] : 0;
      const rightL = hole + 1 < hlit ? ll[hole + 1] : 0;
      let targetL = 0;
      if (leftL >= 2 && leftL === rightL) {
        targetL = leftL;
      } else if (hole >= 2 && leftL >= 2 && ll[hole - 2] === leftL && (hole + 1 >= hlit || ll[hole + 1] !== 0)) {
        targetL = leftL;
      } else if (hole + 2 < hlit && rightL >= 2 && ll[hole + 2] === rightL && (hole === 0 || ll[hole - 1] !== 0)) {
        targetL = rightL;
      }
      if (targetL < 2) continue;

      let bestV = -1;
      let bestVf = 0x7fffffff;
      const donorL = targetL - 1;
      for (let v = 0; v < hlit; v++) {
        if (ll[v] !== donorL) continue;
        if ((v > 0 && ll[v - 1] === donorL) && (v + 1 < hlit && ll[v + 1] === donorL)) continue;
        const vf = litFreq[v];
        if (vf < bestVf) {
          bestVf = vf;
          bestV = v;
        }
      }
      if (bestV === -1 || bestVf > 12) continue;

      ll[hole] = targetL;
      ll[bestV] = targetL;
      const cand = encodeBestHeaderFromLengths(litFreq, distFreq, ll.slice(), dl.slice(), true);
      if (cand.totalBits < best.totalBits) {
        best = cand;
        changed = true;
      } else {
        ll[hole] = 0;
        ll[bestV] = donorL;
      }
    }

    // 2b. Kraft 2-Wide 0-Hole Bridge: [L, 0, 0, L] -> [L, L, L, L] via donor L-2 -> L-1 (2^{-(L-2)} = 2^{-(L-1)} + 2^{-L} + 2^{-L})
    for (let hole = 1; hole + 2 < hlit; hole++) {
      if (ll[hole] !== 0 || ll[hole + 1] !== 0 || litFreq[hole] !== 0 || litFreq[hole + 1] !== 0) continue;
      const targetL = ll[hole - 1];
      if (targetL < 3 || ll[hole + 2] !== targetL) continue;
      const donorL = targetL - 2;
      let bestV = -1;
      let bestVf = 0x7fffffff;
      for (let v = 0; v < hlit; v++) {
        if (ll[v] !== donorL) continue;
        if ((v > 0 && ll[v - 1] === donorL) && (v + 1 < hlit && ll[v + 1] === donorL)) continue;
        if (litFreq[v] < bestVf) {
          bestVf = litFreq[v];
          bestV = v;
        }
      }
      if (bestV === -1 || bestVf > 12) continue;

      ll[hole] = targetL;
      ll[hole + 1] = targetL;
      ll[bestV] = donorL + 1;
      const cand = encodeBestHeaderFromLengths(litFreq, distFreq, ll.slice(), dl.slice(), true);
      if (cand.totalBits < best.totalBits) {
        best = cand;
        changed = true;
      } else {
        ll[hole] = 0;
        ll[hole + 1] = 0;
        ll[bestV] = donorL;
      }
    }

    // 3. Distance tree equal-pair swap & 0-hole bridge
    if (hdist >= 3) {
      for (let u = 0; u < hdist; u++) {
        const lu = dl[u];
        if (lu < 2) continue;
        const targetL = lu - 1;
        if (!(u > 0 && dl[u - 1] === targetL) && !(u + 1 < hdist && dl[u + 1] === targetL)) continue;
        let bestV = -1;
        let bestVf = 0x7fffffff;
        for (let v = 0; v < hdist; v++) {
          if (v === u || dl[v] !== targetL) continue;
          if ((v > 0 && dl[v - 1] === targetL) || (v + 1 < hdist && dl[v + 1] === targetL)) continue;
          if (distFreq[v] < bestVf) {
            bestVf = distFreq[v];
            bestV = v;
          }
        }
        if (bestV === -1 || bestVf - distFreq[u] > 12) continue;
        dl[u] = targetL;
        dl[bestV] = lu;
        const cand = encodeBestHeaderFromLengths(litFreq, distFreq, ll.slice(), dl.slice(), true);
        if (cand.totalBits < best.totalBits) {
          best = cand;
          changed = true;
        } else {
          dl[u] = lu;
          dl[bestV] = targetL;
        }
      }
    }

    if (!changed) break;
  }

  return best;
}

export function buildDynamicBlockSpec(
  litFreq: Uint32Array,
  distFreq: Uint32Array,
  exactRleDp = false,
): EncodedDynamicHeader {
  if (litFreq[256] === 0) litFreq[256] = 1;
  let best = buildDynamicBlockSpecForCaps(litFreq, distFreq, 15, 15, exactRleDp);
  if (!exactRleDp) return best;

  let activeLit = 0;
  for (let s = 0; s < 286; s++) if (litFreq[s] > 0) activeLit++;
  let activeDist = 0;
  for (let d = 0; d < 30; d++) if (distFreq[d] > 0) activeDist++;

  let winLitCap = 15;
  for (const cap of [14, 13, 12, 11, 10, 9]) {
    if ((1 << cap) < activeLit || (activeDist >= 2 && (1 << cap) < activeDist)) break;
    const cand = buildDynamicBlockSpecForCaps(litFreq, distFreq, cap, cap, true);
    if (cand.totalBits < best.totalBits) {
      best = cand;
      winLitCap = cap;
    }
  }

  if (activeDist >= 2) {
    for (const dCap of [11, 10, 9, 8, 7, 6]) {
      if (dCap >= winLitCap || (1 << dCap) < activeDist) continue;
      const cand = buildDynamicBlockSpecForCaps(litFreq, distFreq, winLitCap, dCap, true);
      if (cand.totalBits < best.totalBits) {
        best = cand;
      }
    }
  }

  return repairHeaderRleKraftExact(litFreq, distFreq, best);
}

export function computeFixedBlockBits(litFreq: Uint32Array, distFreq: Uint32Array): number {
  let bits = 3 + 7; // 3-bit block header + 7-bit EOB (symbol 256)
  for (let s = 0; s < 256; s++) {
    if (litFreq[s] > 0) bits += litFreq[s] * FIXED_LIT_LEN_LENGTHS[s];
  }
  for (let s = 257; s < 286; s++) {
    if (litFreq[s] > 0) bits += litFreq[s] * (FIXED_LIT_LEN_LENGTHS[s] + LEN_EXTRA[s - 257]);
  }
  for (let s = 0; s < 30; s++) {
    if (distFreq[s] > 0) bits += distFreq[s] * (5 + DIST_EXTRA[s]);
  }
  return bits;
}

export class BitWriter {
  private buf: Uint8Array;
  private bytePos = 0;
  private bitBuf = 0;
  private bitCount = 0;

  constructor(initialCapacity: number) {
    this.buf = new Uint8Array(initialCapacity);
  }

  get bitOffset(): number {
    return this.bytePos * 8 + this.bitCount;
  }

  private ensure(extraBytes: number): void {
    if (this.bytePos + extraBytes + 8 <= this.buf.length) return;
    const next = new Uint8Array(Math.max(this.buf.length * 2, this.bytePos + extraBytes + 1024));
    next.set(this.buf.subarray(0, this.bytePos));
    this.buf = next;
  }

  writeBits(val: number, count: number): void {
    this.bitBuf |= val << this.bitCount;
    this.bitCount += count;
    if (this.bitCount >= 16) {
      this.ensure(4);
      this.buf[this.bytePos++] = this.bitBuf & 0xff;
      this.buf[this.bytePos++] = (this.bitBuf >>> 8) & 0xff;
      this.bitBuf >>>= 16;
      this.bitCount -= 16;
    }
  }

  alignToByte(): void {
    while (this.bitCount >= 8) {
      this.ensure(2);
      this.buf[this.bytePos++] = this.bitBuf & 0xff;
      this.bitBuf >>>= 8;
      this.bitCount -= 8;
    }
    if (this.bitCount > 0) {
      this.ensure(1);
      this.buf[this.bytePos++] = this.bitBuf & 0xff;
      this.bitBuf = 0;
      this.bitCount = 0;
    }
  }

  writeBytes(bytes: Uint8Array, start = 0, len = bytes.length - start): void {
    this.alignToByte();
    this.ensure(len);
    this.buf.set(bytes.subarray(start, start + len), this.bytePos);
    this.bytePos += len;
  }

  writeUint16LE(v: number): void {
    this.alignToByte();
    this.ensure(2);
    this.buf[this.bytePos++] = v & 0xff;
    this.buf[this.bytePos++] = (v >>> 8) & 0xff;
  }

  writeUint32BE(v: number): void {
    this.alignToByte();
    this.ensure(4);
    this.buf[this.bytePos++] = (v >>> 24) & 0xff;
    this.buf[this.bytePos++] = (v >>> 16) & 0xff;
    this.buf[this.bytePos++] = (v >>> 8) & 0xff;
    this.buf[this.bytePos++] = v & 0xff;
  }

  finish(): Uint8Array {
    this.alignToByte();
    return this.buf.subarray(0, this.bytePos);
  }
}

export interface LzBlockSlice {
  tokenStart: number;
  tokenEnd: number;
  rawStart: number;
  rawEnd: number;
}

/**
 * Computes the exact byte length that `encodeZlibFromBlocks` will emit without bit-packing or Adler-32 scanning.
 */
export function measureZlibExactBytes(
  raw: Uint8Array,
  tokens: Uint32Array,
  blocks: LzBlockSlice[],
  fullExact = false,
): number {
  let bitOffset = 16;
  const litFreq = new Uint32Array(286);
  const distFreq = new Uint32Array(30);

  for (let bi = 0; bi < blocks.length; bi++) {
    const blk = blocks[bi];
    const rawLen = blk.rawEnd - blk.rawStart;
    litFreq.fill(0);
    distFreq.fill(0);
    let pos = blk.rawStart;
    for (let t = blk.tokenStart; t < blk.tokenEnd; t++) {
      const tok = tokens[t];
      const dist = tok >>> 16;
      if (dist === 0) {
        litFreq[raw[pos++]]++;
      } else {
        const len = tok & 0xffff;
        litFreq[257 + LEN_CODE[len]]++;
        distFreq[DIST_CODE[dist]]++;
        pos += len;
      }
    }
    litFreq[256] = 1;

    const dynBits = fullExact
      ? buildDynamicBlockSpec(litFreq, distFreq, true).totalBits
      : computeDynamicBlockBitsFast(litFreq, distFreq);
    const fixedBits = computeFixedBlockBits(litFreq, distFreq);
    const numStoredChunks = Math.max(1, Math.ceil(rawLen / 65535));
    const curBitMod8 = bitOffset & 7;
    const firstPadBits = (8 - ((curBitMod8 + 3) & 7)) & 7;
    const storedBits = 3 + firstPadBits + 32 + rawLen * 8 + (numStoredChunks - 1) * 40;

    let best = dynBits;
    if (fixedBits < best) best = fixedBits;
    if (storedBits < best) best = storedBits;
    bitOffset += best;
  }

  return ((bitOffset + 7) >>> 3) + 4;
}

/**
 * Encodes an array of LZ77 blocks into a complete RFC 1950 zlib stream (2-byte header + DEFLATE blocks + 4-byte Adler32).
 * `tokens` packs each token in Choice format: `(dist << 16) | len`, where `dist === 0` (`len === 1`) means literal `raw[pos]`.
 */
export function encodeZlibFromBlocks(
  raw: Uint8Array,
  tokens: Uint32Array,
  tokenCount: number,
  blocks: LzBlockSlice[],
): Uint8Array {
  const bw = new BitWriter(Math.max(512, (raw.length >>> 2) + 256));
  // Zlib header: CMF = 0x78 (Deflate, 32K window), FLG = 0xda (FLEVEL=3, checksum mod 31 == 0: (0x78*256 + 0xda) = 30938 = 998 * 31)
  bw.writeBytes(new Uint8Array([0x78, 0xda]));

  const litFreq = new Uint32Array(286);
  const distFreq = new Uint32Array(30);

  for (let bi = 0; bi < blocks.length; bi++) {
    const blk = blocks[bi];
    const isFinal = bi === blocks.length - 1 ? 1 : 0;
    const rawLen = blk.rawEnd - blk.rawStart;

    litFreq.fill(0);
    distFreq.fill(0);
    let pos = blk.rawStart;
    for (let t = blk.tokenStart; t < blk.tokenEnd; t++) {
      const tok = tokens[t];
      const dist = tok >>> 16;
      if (dist === 0) {
        litFreq[raw[pos]]++;
        pos++;
      } else {
        const len = tok & 0xffff;
        litFreq[257 + LEN_CODE[len]]++;
        distFreq[DIST_CODE[dist]]++;
        pos += len;
      }
    }
    litFreq[256] = 1;

    const dynSpec = buildDynamicBlockSpec(litFreq, distFreq, true);
    const fixedBits = computeFixedBlockBits(litFreq, distFreq);

    // Exact stored block cost given current bit alignment!
    const numStoredChunks = Math.max(1, Math.ceil(rawLen / 65535));
    const curBitMod8 = bw.bitOffset & 7;
    const firstPadBits = (8 - ((curBitMod8 + 3) & 7)) & 7;
    const storedBits = 3 + firstPadBits + 32 + rawLen * 8 + (numStoredChunks - 1) * (8 + 32);

    if (storedBits <= dynSpec.totalBits && storedBits <= fixedBits) {
      let rem = rawLen;
      let rOff = blk.rawStart;
      for (let sc = 0; sc < numStoredChunks; sc++) {
        const chunkLen = rem > 65535 ? 65535 : rem;
        const chunkFinal = isFinal === 1 && sc === numStoredChunks - 1 ? 1 : 0;
        bw.writeBits(chunkFinal, 1);
        bw.writeBits(0, 2); // BTYPE = 00
        bw.alignToByte();
        bw.writeUint16LE(chunkLen);
        bw.writeUint16LE((~chunkLen) & 0xffff);
        bw.writeBytes(raw, rOff, chunkLen);
        rOff += chunkLen;
        rem -= chunkLen;
      }
    } else if (fixedBits <= dynSpec.totalBits) {
      bw.writeBits(isFinal, 1);
      bw.writeBits(1, 2); // BTYPE = 01 (Fixed)
      let p = blk.rawStart;
      for (let t = blk.tokenStart; t < blk.tokenEnd; t++) {
        const tok = tokens[t];
        const dist = tok >>> 16;
        if (dist === 0) {
          const lit = raw[p++];
          bw.writeBits(FIXED_LIT_LEN_CODES[lit], FIXED_LIT_LEN_LENGTHS[lit]);
        } else {
          const len = tok & 0xffff;
          const lc = LEN_CODE[len];
          const lSym = 257 + lc;
          bw.writeBits(FIXED_LIT_LEN_CODES[lSym], FIXED_LIT_LEN_LENGTHS[lSym]);
          const le = LEN_EXTRA[lc];
          if (le > 0) bw.writeBits(len - LEN_BASE[lc], le);

          const dc = DIST_CODE[dist];
          bw.writeBits(FIXED_DIST_CODES[dc], 5);
          const de = DIST_EXTRA[dc];
          if (de > 0) bw.writeBits(dist - DIST_BASE[dc], de);
          p += len;
        }
      }
      bw.writeBits(FIXED_LIT_LEN_CODES[256], FIXED_LIT_LEN_LENGTHS[256]);
    } else {
      bw.writeBits(isFinal, 1);
      bw.writeBits(2, 2); // BTYPE = 10 (Dynamic)
      bw.writeBits(dynSpec.hlit - 257, 5);
      bw.writeBits(dynSpec.hdist - 1, 5);
      bw.writeBits(dynSpec.hclen - 4, 4);

      for (let i = 0; i < dynSpec.hclen; i++) {
        bw.writeBits(dynSpec.preLengths[PRECODE_ORDER[i]], 3);
      }
      const preCodes = buildCanonicalCodes(dynSpec.preLengths);
      for (let i = 0; i < dynSpec.rleCount; i++) {
        const sym = dynSpec.rleSyms[i];
        bw.writeBits(preCodes[sym], dynSpec.preLengths[sym]);
        if (sym === 16) bw.writeBits(dynSpec.rleExtra[i], 2);
        else if (sym === 17) bw.writeBits(dynSpec.rleExtra[i], 3);
        else if (sym === 18) bw.writeBits(dynSpec.rleExtra[i], 7);
      }

      const litCodes = buildCanonicalCodes(dynSpec.litLenLengths);
      const distCodes = buildCanonicalCodes(dynSpec.distLengths);
      let p = blk.rawStart;
      for (let t = blk.tokenStart; t < blk.tokenEnd; t++) {
        const tok = tokens[t];
        const dist = tok >>> 16;
        if (dist === 0) {
          const lit = raw[p++];
          bw.writeBits(litCodes[lit], dynSpec.litLenLengths[lit]);
        } else {
          const len = tok & 0xffff;
          const lc = LEN_CODE[len];
          const lSym = 257 + lc;
          bw.writeBits(litCodes[lSym], dynSpec.litLenLengths[lSym]);
          const le = LEN_EXTRA[lc];
          if (le > 0) bw.writeBits(len - LEN_BASE[lc], le);

          const dc = DIST_CODE[dist];
          bw.writeBits(distCodes[dc], dynSpec.distLengths[dc]);
          const de = DIST_EXTRA[dc];
          if (de > 0) bw.writeBits(dist - DIST_BASE[dc], de);
          p += len;
        }
      }
      bw.writeBits(litCodes[256], dynSpec.litLenLengths[256]);
    }
  }

  bw.alignToByte();
  bw.writeUint32BE(adler32(raw));
  return bw.finish();
}
