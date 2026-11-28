import {
  buildDynamicBlockSpec,
  computeDynamicBlockBitsFast,
  computeFixedBlockBits,
  DIST_CODE,
  DIST_EXTRA,
  encodeZlibFromBlocks,
  FIXED_LIT_LEN_LENGTHS,
  LEN_CODE,
  LEN_EXTRA,
  type LzBlockSlice,
  measureZlibExactBytes,
  scoreCombinedHeaderBitsFast,
} from './huffman.ts';
import {
  BLK_DCOST_BASE,
  BLK_DFREQ_BASE,
  BLK_END_TOK_BASE,
  BLOCK_STARTS_BASE,
  BPP_PARAM_BASE,
  COST_TABLES_BASE,
  DIST_FREQ_OUT_BASE,
  getWasmKernels,
  IS_PHOTO_PARAM_BASE,
  LIT_FREQ_OUT_BASE,
  RAW_BASE,
  ROW_LEN_PARAM_BASE,
  TOK_OFF_BASE,
  TOKENS_BASE,
  type WasmKernels,
} from './wasm.ts';

const NLOG2_MAX = 262144;
const NLOG2 = (() => {
  const t = new Float64Array(NLOG2_MAX);
  for (let i = 1; i < NLOG2_MAX; i++) {
    t[i] = i * Math.log2(i);
  }
  return t;
})();

function xLog2x(x: number): number {
  return x < NLOG2_MAX ? NLOG2[x] : x * Math.log2(x);
}

function setFixedCostTable(i32: Int32Array, blkIdx: number): void {
  const base = (COST_TABLES_BASE >> 2) + blkIdx * 320;
  for (let s = 0; s < 256; s++) {
    i32[base + s] = FIXED_LIT_LEN_LENGTHS[s] * 16;
  }
  for (let lc = 0; lc < 29; lc++) {
    i32[base + 256 + lc] = (FIXED_LIT_LEN_LENGTHS[257 + lc] + LEN_EXTRA[lc]) * 16;
  }
  for (let dc = 0; dc < 30; dc++) {
    i32[base + 288 + dc] = (5 + DIST_EXTRA[dc]) * 16;
  }
}

function setEntropyCostTable(
  i32: Int32Array,
  blkIdx: number,
  litFreq: Uint32Array,
  distFreq: Uint32Array,
  alpha = 0.5,
  prevLit?: Uint32Array | null,
  prevDist?: Uint32Array | null,
  mixPrev = 0,
): void {
  const base = (COST_TABLES_BASE >> 2) + blkIdx * 320;
  let totLit = 1;
  for (let s = 0; s < 286; s++) {
    totLit += litFreq[s] + (prevLit ? mixPrev * prevLit[s] : 0);
  }
  const logDenomLit = Math.log2(totLit + 286 * alpha);

  for (let s = 0; s < 256; s++) {
    const f = litFreq[s] + (prevLit ? mixPrev * prevLit[s] : 0);
    const scaled = Math.round((logDenomLit - Math.log2(f + alpha)) * 16);
    i32[base + s] = scaled < 16 ? 16 : scaled > 264 ? 264 : scaled;
  }
  for (let lc = 0; lc < 29; lc++) {
    const f = litFreq[257 + lc] + (prevLit ? mixPrev * prevLit[257 + lc] : 0);
    const scaled = Math.round((logDenomLit - Math.log2(f + alpha)) * 16);
    const clamped = scaled < 16 ? 16 : scaled > 264 ? 264 : scaled;
    i32[base + 256 + lc] = clamped + LEN_EXTRA[lc] * 16;
  }

  let totDist = 0;
  for (let d = 0; d < 30; d++) {
    totDist += distFreq[d] + (prevDist ? mixPrev * prevDist[d] : 0);
  }
  if (totDist === 0) {
    for (let d = 0; d < 30; d++) {
      i32[base + 288 + d] = (8 + DIST_EXTRA[d]) * 16;
    }
  } else {
    const logDenomDist = Math.log2(totDist + 30 * alpha);
    for (let d = 0; d < 30; d++) {
      const f = distFreq[d] + (prevDist ? mixPrev * prevDist[d] : 0);
      const scaled = Math.round((logDenomDist - Math.log2(f + alpha)) * 16);
      const clamped = scaled < 16 ? 16 : scaled > 264 ? 264 : scaled;
      i32[base + 288 + d] = clamped + DIST_EXTRA[d] * 16;
    }
  }
}

function setExactHuffmanCostTable(
  i32: Int32Array,
  blkIdx: number,
  litFreq: Uint32Array,
  distFreq: Uint32Array,
): void {
  const base = (COST_TABLES_BASE >> 2) + blkIdx * 320;
  litFreq[256] = 1;
  const spec = buildDynamicBlockSpec(litFreq, distFreq);
  const fixedBits = computeFixedBlockBits(litFreq, distFreq);

  if (fixedBits < spec.totalBits) {
    setFixedCostTable(i32, blkIdx);
    return;
  }

  const ll = spec.litLenLengths;
  const dl = spec.distLengths;
  const UNSEEN_LIT = 248;
  const UNSEEN_DIST = 240;

  for (let s = 0; s < 256; s++) {
    const l = ll[s];
    i32[base + s] = l > 0 ? l * 16 : UNSEEN_LIT;
  }
  for (let lc = 0; lc < 29; lc++) {
    const l = ll[257 + lc];
    i32[base + 256 + lc] = (l > 0 ? l * 16 : UNSEEN_LIT) + LEN_EXTRA[lc] * 16;
  }
  for (let dc = 0; dc < 30; dc++) {
    const l = dl[dc];
    i32[base + 288 + dc] = (l > 0 ? l * 16 : UNSEEN_DIST) + DIST_EXTRA[dc] * 16;
  }
}

function setSingletonPrunedCostTable(
  i32: Int32Array,
  blkIdx: number,
  litFreq: Uint32Array,
  distFreq: Uint32Array,
): void {
  const base = (COST_TABLES_BASE >> 2) + blkIdx * 320;
  litFreq[256] = 1;
  const spec = buildDynamicBlockSpec(litFreq, distFreq);
  const fixedBits = computeFixedBlockBits(litFreq, distFreq);

  if (fixedBits < spec.totalBits) {
    setFixedCostTable(i32, blkIdx);
    return;
  }

  const ll = spec.litLenLengths;
  const dl = spec.distLengths;
  const tax = (f: number, isTail: boolean): number => {
    let t = f === 1 ? 48 : f === 2 ? 24 : 0;
    if (isTail && f <= 2) t += 32;
    return t;
  };

  for (let s = 0; s < 256; s++) {
    const f = litFreq[s];
    i32[base + s] = f > 0 ? ll[s] * 16 + tax(f, false) : 256;
  }
  for (let lc = 0; lc < 29; lc++) {
    const s = 257 + lc;
    const f = litFreq[s];
    i32[base + 256 + lc] = (f > 0 ? ll[s] * 16 + tax(f, s === spec.hlit - 1) : 256) + LEN_EXTRA[lc] * 16;
  }
  for (let dc = 0; dc < 30; dc++) {
    const f = distFreq[dc];
    i32[base + 288 + dc] = (f > 0 ? dl[dc] * 16 + tax(f, dc === spec.hdist - 1) : 248) + DIST_EXTRA[dc] * 16;
  }
}

interface ParsedTokens {
  tokens: Uint32Array;
  tokRawOff: Uint32Array;
  count: number;
  litFreq: Uint32Array;
  distFreq: Uint32Array;
}

function extractTokensWasm(k: WasmKernels, n: number): ParsedTokens {
  const count = k.extractTokens(n);
  const tokens = k.u32.subarray(TOKENS_BASE >> 2, (TOKENS_BASE >> 2) + count);
  const tokRawOff = k.u32.subarray(TOK_OFF_BASE >> 2, (TOK_OFF_BASE >> 2) + count + 1);
  const litFreq = k.u32.slice(LIT_FREQ_OUT_BASE >> 2, (LIT_FREQ_OUT_BASE >> 2) + 286);
  const distFreq = k.u32.slice(DIST_FREQ_OUT_BASE >> 2, (DIST_FREQ_OUT_BASE >> 2) + 30);
  return { tokens, tokRawOff, count, litFreq, distFreq };
}

function exactSliceBits(
  litFreq: Uint32Array,
  distFreq: Uint32Array,
  rawByteLen: number,
): number {
  litFreq[256] = 1;
  const dynBits = computeDynamicBlockBitsFast(litFreq, distFreq);
  const fixBits = computeFixedBlockBits(litFreq, distFreq);
  const numStored = Math.max(1, Math.ceil(rawByteLen / 65535));
  const storedBits = 4 + 32 + rawByteLen * 8 + (numStored - 1) * 40;
  return Math.min(dynBits, fixBits, storedBits);
}

function detectTokenJsdPeaksForWindow(
  raw: Uint8Array,
  tokens: Uint32Array,
  tokRawOff: Uint32Array,
  tokCount: number,
  W: number,
  minGain: number,
): Array<{ tokIdx: number; g: number }> {
  const numW = Math.floor(tokCount / W);
  if (numW < 6) return [];

  const bins = new Uint16Array(numW * 16);
  const sums = new Uint16Array(numW);
  for (let w = 0; w < numW; w++) {
    const base = w * 16;
    const t0 = w * W;
    const t1 = t0 + W;
    let s = 0;
    for (let t = t0; t < t1; t++) {
      const tok = tokens[t];
      const dist = tok >>> 16;
      if (dist === 0) {
        const v = raw[tokRawOff[t]];
        const b =
          v === 0 ? 0 : v <= 4 ? 1 : v <= 15 ? 2 : v <= 63 ? 3 : v <= 191 ? 4 : v <= 239 ? 5 : v < 255 ? 6 : 7;
        bins[base + b]++;
        s++;
      } else {
        const len = tok & 0xffff;
        bins[base + (len <= 4 ? 8 : len <= 10 ? 9 : len <= 34 ? 10 : 11)]++;
        bins[base + (dist === 1 ? 12 : dist <= 4 ? 13 : dist <= 4096 ? 14 : 15)]++;
        s += 2;
      }
    }
    sums[w] = s;
  }

  const div = new Float64Array(numW);
  for (let w = 2; w <= numW - 2; w++) {
    const l0 = (w - 2) * 16;
    const l1 = (w - 1) * 16;
    const r0 = w * 16;
    const r1 = (w + 1) * 16;
    const sumL = sums[w - 2] + sums[w - 1];
    const sumR = sums[w] + sums[w + 1];
    if (sumL === 0 || sumR === 0) continue;
    let gain = xLog2x(sumL + sumR) - xLog2x(sumL) - xLog2x(sumR);
    for (let c = 0; c < 16; c++) {
      const lc = bins[l0 + c] + bins[l1 + c];
      const rc = bins[r0 + c] + bins[r1 + c];
      if (lc + rc > 0) {
        gain += xLog2x(lc) + xLog2x(rc) - xLog2x(lc + rc);
      }
    }
    div[w] = gain;
  }

  const cands: Array<{ tokIdx: number; g: number }> = [];
  for (let w = 2; w <= numW - 2; w++) {
    const g = div[w];
    if (g > minGain && g > div[w - 1] && g >= div[w + 1]) {
      cands.push({ tokIdx: w * W, g });
    }
  }
  return cands;
}

function detectTokenJsdPeaks(
  raw: Uint8Array,
  tokens: Uint32Array,
  tokRawOff: Uint32Array,
  tokCount: number,
  maxPeaks: number,
): number[] {
  if (maxPeaks <= 0) return [];
  const coarse = detectTokenJsdPeaksForWindow(raw, tokens, tokRawOff, tokCount, 128, 16);
  coarse.sort((a, b) => b.g - a.g || a.tokIdx - b.tokIdx);

  const chosen: number[] = [];
  for (const item of coarse) {
    if (chosen.length >= maxPeaks) break;
    const tokIdx = item.tokIdx;
    let tooClose = false;
    for (let j = 0; j < chosen.length; j++) {
      if (Math.abs(chosen[j] - tokIdx) < 192) {
        tooClose = true;
        break;
      }
    }
    if (!tooClose) chosen.push(tokIdx);
  }

  if (tokCount >= 45000 && tokCount <= 96000) {
    const fine = detectTokenJsdPeaksForWindow(raw, tokens, tokRawOff, tokCount, 48, 14);
    fine.sort((a, b) => b.g - a.g || a.tokIdx - b.tokIdx);
    let added = 0;
    for (const item of fine) {
      if (added >= 16) break;
      const tokIdx = item.tokIdx;
      let tooClose = false;
      for (let j = 0; j < chosen.length; j++) {
        if (Math.abs(chosen[j] - tokIdx) < 96) {
          tooClose = true;
          break;
        }
      }
      if (!tooClose) {
        chosen.push(tokIdx);
        added++;
      }
    }
  }
  return chosen;
}

function polishAndMergeSplitTokens(
  raw: Uint8Array,
  tokens: Uint32Array,
  tokRawOff: Uint32Array,
  splitTokens: number[],
  deltas: readonly number[],
): void {
  if (splitTokens.length <= 2) return;
  const litL = new Uint32Array(286);
  const distL = new Uint32Array(30);
  const litR = new Uint32Array(286);
  const distR = new Uint32Array(30);

  const addToken = (lf: Uint32Array, df: Uint32Array, t: number, delta: number) => {
    const tok = tokens[t];
    const dist = tok >>> 16;
    if (dist === 0) {
      lf[raw[tokRawOff[t]]] += delta;
    } else {
      lf[257 + LEN_CODE[tok & 0xffff]] += delta;
      df[DIST_CODE[dist]] += delta;
    }
  };

  for (let pass = 0; pass < 2; pass++) {
    let anyMoved = false;
    for (let m = 1; m < splitTokens.length - 1; m++) {
      const leftStart = splitTokens[m - 1];
      const rightEnd = splitTokens[m + 1];
      let mid = splitTokens[m];
      if (rightEnd - leftStart < 48) continue;

      litL.fill(0);
      distL.fill(0);
      litR.fill(0);
      distR.fill(0);
      for (let t = leftStart; t < mid; t++) addToken(litL, distL, t, 1);
      for (let t = mid; t < rightEnd; t++) addToken(litR, distR, t, 1);

      let bestPairBits =
        exactSliceBits(litL, distL, tokRawOff[mid] - tokRawOff[leftStart]) +
        exactSliceBits(litR, distR, tokRawOff[rightEnd] - tokRawOff[mid]);

      for (const delta of deltas) {
        let improved = true;
        while (improved) {
          improved = false;
          if (mid - delta >= leftStart + 24) {
            for (let t = mid - delta; t < mid; t++) {
              addToken(litL, distL, t, -1);
              addToken(litR, distR, t, 1);
            }
            const newMid = mid - delta;
            const candBits =
              exactSliceBits(litL, distL, tokRawOff[newMid] - tokRawOff[leftStart]) +
              exactSliceBits(litR, distR, tokRawOff[rightEnd] - tokRawOff[newMid]);
            if (candBits < bestPairBits) {
              bestPairBits = candBits;
              mid = newMid;
              improved = true;
              anyMoved = true;
              continue;
            } else {
              for (let t = newMid; t < mid; t++) {
                addToken(litL, distL, t, 1);
                addToken(litR, distR, t, -1);
              }
            }
          }
          if (mid + delta <= rightEnd - 24) {
            for (let t = mid; t < mid + delta; t++) {
              addToken(litL, distL, t, 1);
              addToken(litR, distR, t, -1);
            }
            const newMid = mid + delta;
            const candBits =
              exactSliceBits(litL, distL, tokRawOff[newMid] - tokRawOff[leftStart]) +
              exactSliceBits(litR, distR, tokRawOff[rightEnd] - tokRawOff[newMid]);
            if (candBits < bestPairBits) {
              bestPairBits = candBits;
              mid = newMid;
              improved = true;
              anyMoved = true;
            } else {
              for (let t = mid; t < newMid; t++) {
                addToken(litL, distL, t, -1);
                addToken(litR, distR, t, 1);
              }
            }
          }
        }
      }
      splitTokens[m] = mid;
    }
    if (!anyMoved) break;
  }

  let mergedAny = true;
  while (mergedAny && splitTokens.length > 2) {
    mergedAny = false;
    for (let m = 1; m < splitTokens.length - 1; m++) {
      const ls = splitTokens[m - 1];
      const mid = splitTokens[m];
      const re = splitTokens[m + 1];
      litL.fill(0);
      distL.fill(0);
      litR.fill(0);
      distR.fill(0);
      for (let t = ls; t < mid; t++) addToken(litL, distL, t, 1);
      for (let t = mid; t < re; t++) addToken(litR, distR, t, 1);
      const sepBits =
        exactSliceBits(litL, distL, tokRawOff[mid] - tokRawOff[ls]) +
        exactSliceBits(litR, distR, tokRawOff[re] - tokRawOff[mid]);
      for (let s = 0; s < 286; s++) litL[s] += litR[s];
      for (let d = 0; d < 30; d++) distL[d] += distR[d];
      const combBits = exactSliceBits(litL, distL, tokRawOff[re] - tokRawOff[ls]);
      if (combBits <= sepBits) {
        splitTokens.splice(m, 1);
        mergedAny = true;
        break;
      }
    }
  }

  while (splitTokens.length - 1 > 64) {
    let bestM = 1;
    let bestSpan = 1e18;
    for (let m = 1; m < splitTokens.length - 1; m++) {
      const span = splitTokens[m + 1] - splitTokens[m - 1];
      if (span < bestSpan) {
        bestSpan = span;
        bestM = m;
      }
    }
    splitTokens.splice(bestM, 1);
  }
}

export function splitBlocksOptimal(
  raw: Uint8Array,
  tokens: Uint32Array,
  tokRawOff: Uint32Array,
  tokCount: number,
  splitHintBytes: readonly number[] = [],
  maxChunks = 96,
  topBeam = 18,
): LzBlockSlice[] {
  if (tokCount <= 384) {
    return [{ tokenStart: 0, tokenEnd: tokCount, rawStart: 0, rawEnd: raw.length }];
  }

  const candSet = new Set<number>([0, tokCount]);
  if (splitHintBytes.length > 0) {
    let tIdx = 0;
    for (let h = 0; h < splitHintBytes.length; h++) {
      const targetByte = splitHintBytes[h];
      while (tIdx < tokCount && tokRawOff[tIdx] < targetByte) tIdx++;
      if (tIdx > 16 && tIdx < tokCount - 16) candSet.add(tIdx);
    }
  }

  const jsdPeaks = detectTokenJsdPeaks(raw, tokens, tokRawOff, tokCount, 36);
  for (let i = 0; i < jsdPeaks.length; i++) {
    const p = jsdPeaks[i];
    if (p > 16 && p < tokCount - 16) candSet.add(p);
  }

  const uniformChunks = Math.max(56, maxChunks);
  const step = Math.max(192, Math.ceil(tokCount / uniformChunks));
  for (let t = step; t < tokCount; t += step) {
    candSet.add(t);
  }

  const chunkEnds = [...candSet].sort((a, b) => a - b);
  const K = chunkEnds.length - 1;

  const prefLit = new Uint32Array((K + 1) * 286);
  const prefDist = new Uint32Array((K + 1) * 30);
  const prefExtra = new Float64Array(K + 1);
  const prefFixed = new Float64Array(K + 1);

  for (let k = 0; k < K; k++) {
    const pLitPrev = k * 286;
    const pLitCur = (k + 1) * 286;
    const pDistPrev = k * 30;
    const pDistCur = (k + 1) * 30;
    prefLit.set(prefLit.subarray(pLitPrev, pLitPrev + 286), pLitCur);
    prefDist.set(prefDist.subarray(pDistPrev, pDistPrev + 30), pDistCur);
    let extra = prefExtra[k];
    let fixB = prefFixed[k];

    const tStart = chunkEnds[k];
    const tEnd = chunkEnds[k + 1];
    for (let t = tStart; t < tEnd; t++) {
      const tok = tokens[t];
      const dist = tok >>> 16;
      if (dist === 0) {
        const lit = raw[tokRawOff[t]];
        prefLit[pLitCur + lit]++;
        fixB += FIXED_LIT_LEN_LENGTHS[lit];
      } else {
        const len = tok & 0xffff;
        const lc = LEN_CODE[len];
        const dc = DIST_CODE[dist];
        prefLit[pLitCur + 257 + lc]++;
        prefDist[pDistCur + dc]++;
        const ex = LEN_EXTRA[lc] + DIST_EXTRA[dc];
        extra += ex;
        fixB += FIXED_LIT_LEN_LENGTHS[257 + lc] + 5 + ex;
      }
    }
    prefExtra[k + 1] = extra;
    prefFixed[k + 1] = fixB;
  }

  const TOP_BEAM = topBeam;
  const estDp = new Float64Array(K + 1);
  const topPreds: number[][] = Array.from({ length: K + 1 }, () => []);
  const topA = new Int32Array(TOP_BEAM);
  const topS = new Float64Array(TOP_BEAM);

  for (let b = 1; b <= K; b++) {
    let topLen = 0;
    const bLit = b * 286;
    const bDist = b * 30;
    const bRawEnd = tokRawOff[chunkEnds[b]];
    let bestEst = 1e18;

    for (let a = 0; a < b; a++) {
      const aLit = a * 286;
      const aDist = a * 30;

      let sumLit = 1;
      let entLit = 0;
      let activeSyms = 1;
      for (let s = 0; s < 286; s++) {
        const f = prefLit[bLit + s] - prefLit[aLit + s];
        if (f > 0) {
          sumLit += f;
          entLit -= xLog2x(f);
          activeSyms++;
        }
      }
      entLit += xLog2x(sumLit);

      let sumDist = 0;
      let entDist = 0;
      for (let d = 0; d < 30; d++) {
        const f = prefDist[bDist + d] - prefDist[aDist + d];
        if (f > 0) {
          sumDist += f;
          entDist -= xLog2x(f);
          activeSyms++;
        }
      }
      if (sumDist > 0) entDist += xLog2x(sumDist);

      const headerEst = 68 + activeSyms * 3.15;
      const dynEst = headerEst + entLit + entDist + (prefExtra[b] - prefExtra[a]);
      const fixEst = 10 + (prefFixed[b] - prefFixed[a]);
      const rawSpan = bRawEnd - tokRawOff[chunkEnds[a]];
      const storedEst = 39 + rawSpan * 8 + (Math.max(1, Math.ceil(rawSpan / 65535)) - 1) * 40;
      const blkEst = dynEst < fixEst ? (dynEst < storedEst ? dynEst : storedEst) : (fixEst < storedEst ? fixEst : storedEst);
      const totalEst = estDp[a] + blkEst;
      if (totalEst < bestEst) bestEst = totalEst;

      if (topLen < TOP_BEAM) {
        let pos = topLen++;
        while (pos > 0 && totalEst < topS[pos - 1]) {
          topS[pos] = topS[pos - 1];
          topA[pos] = topA[pos - 1];
          pos--;
        }
        topS[pos] = totalEst;
        topA[pos] = a;
      } else if (totalEst < topS[TOP_BEAM - 1]) {
        let pos = TOP_BEAM - 1;
        while (pos > 0 && totalEst < topS[pos - 1]) {
          topS[pos] = topS[pos - 1];
          topA[pos] = topA[pos - 1];
          pos--;
        }
        topS[pos] = totalEst;
        topA[pos] = a;
      }
    }

    estDp[b] = bestEst;
    const chosen = topPreds[b];
    for (let j = 0; j < topLen; j++) chosen.push(topA[j]);
    if (!chosen.includes(0)) chosen.push(0);
    if (!chosen.includes(b - 1)) chosen.push(b - 1);
  }

  const exactDp = new Float64Array(K + 1);
  const parent = new Int32Array(K + 1);
  const tmpLit = new Uint32Array(286);
  const tmpDist = new Uint32Array(30);

  for (let b = 1; b <= K; b++) {
    let bestBits = 1e18;
    let bestA = 0;
    const bLit = b * 286;
    const bDist = b * 30;
    const rawEnd = tokRawOff[chunkEnds[b]];

    for (const a of topPreds[b]) {
      const aLit = a * 286;
      const aDist = a * 30;
      for (let s = 0; s < 286; s++) tmpLit[s] = prefLit[bLit + s] - prefLit[aLit + s];
      for (let d = 0; d < 30; d++) tmpDist[d] = prefDist[bDist + d] - prefDist[aDist + d];
      const rawStart = tokRawOff[chunkEnds[a]];
      const blkBits = exactSliceBits(tmpLit, tmpDist, rawEnd - rawStart);
      const cand = exactDp[a] + blkBits;
      if (cand < bestBits) {
        bestBits = cand;
        bestA = a;
      }
    }
    exactDp[b] = bestBits;
    parent[b] = bestA;
  }

  const splitTokens: number[] = [];
  let cur = K;
  while (cur > 0) {
    splitTokens.push(chunkEnds[cur]);
    cur = parent[cur];
  }
  splitTokens.push(0);
  splitTokens.reverse();

  polishAndMergeSplitTokens(raw, tokens, tokRawOff, splitTokens, [128, 32, 8, 2, 1]);

  const slices: LzBlockSlice[] = [];
  for (let m = 0; m < splitTokens.length - 1; m++) {
    const ts = splitTokens[m];
    const te = splitTokens[m + 1];
    if (te > ts) {
      slices.push({
        tokenStart: ts,
        tokenEnd: te,
        rawStart: tokRawOff[ts],
        rawEnd: tokRawOff[te],
      });
    }
  }
  return slices;
}

function refineBlocksRecursive(
  raw: Uint8Array,
  tokens: Uint32Array,
  tokRawOff: Uint32Array,
  blks: LzBlockSlice[],
): LzBlockSlice[] {
  const out: LzBlockSlice[] = [];
  const queue = [...blks];
  const totL = new Uint32Array(286);
  const totD = new Uint32Array(30);
  const curL = new Uint32Array(286);
  const curD = new Uint32Array(30);
  const remL = new Uint32Array(286);
  const remD = new Uint32Array(30);

  while (queue.length > 0 && out.length + queue.length < 64) {
    const bk = queue.shift()!;
    const span = bk.tokenEnd - bk.tokenStart;
    if (span < 192) {
      out.push(bk);
      continue;
    }

    totL.fill(0);
    totD.fill(0);
    for (let t = bk.tokenStart; t < bk.tokenEnd; t++) {
      const c = tokens[t];
      const d = c >>> 16;
      if (d === 0) totL[raw[tokRawOff[t]]]++;
      else {
        totL[257 + LEN_CODE[c & 0xffff]]++;
        totD[DIST_CODE[d]]++;
      }
    }
    const wholeBits = exactSliceBits(totL, totD, bk.rawEnd - bk.rawStart);

    const step = Math.max(48, Math.floor(span / 28));
    curL.fill(0);
    curD.fill(0);
    let bestMid = -1;
    let bestBits = wholeBits;
    let at = bk.tokenStart;

    for (let mid = bk.tokenStart + step; mid <= bk.tokenEnd - step; mid += step) {
      while (at < mid) {
        const c = tokens[at];
        const d = c >>> 16;
        if (d === 0) curL[raw[tokRawOff[at]]]++;
        else {
          curL[257 + LEN_CODE[c & 0xffff]]++;
          curD[DIST_CODE[d]]++;
        }
        at++;
      }
      for (let s = 0; s < 286; s++) remL[s] = totL[s] - curL[s];
      for (let d = 0; d < 30; d++) remD[d] = totD[d] - curD[d];
      const b = exactSliceBits(curL, curD, tokRawOff[mid] - bk.rawStart) + exactSliceBits(remL, remD, bk.rawEnd - tokRawOff[mid]);
      if (b < bestBits) {
        bestBits = b;
        bestMid = mid;
      }
    }

    if (bestMid !== -1) {
      curL.fill(0);
      curD.fill(0);
      for (let t = bk.tokenStart; t < bestMid; t++) {
        const c = tokens[t];
        const d = c >>> 16;
        if (d === 0) curL[raw[tokRawOff[t]]]++;
        else {
          curL[257 + LEN_CODE[c & 0xffff]]++;
          curD[DIST_CODE[d]]++;
        }
      }
      for (const delta of [64, 16, 4, 1]) {
        for (const dir of [-1, 1]) {
          while (true) {
            const cand = bestMid + dir * delta;
            if (cand <= bk.tokenStart + 24 || cand >= bk.tokenEnd - 24) break;
            if (dir === -1) {
              for (let t = cand; t < bestMid; t++) {
                const c = tokens[t];
                const d = c >>> 16;
                if (d === 0) curL[raw[tokRawOff[t]]]--;
                else {
                  curL[257 + LEN_CODE[c & 0xffff]]--;
                  curD[DIST_CODE[d]]--;
                }
              }
            } else {
              for (let t = bestMid; t < cand; t++) {
                const c = tokens[t];
                const d = c >>> 16;
                if (d === 0) curL[raw[tokRawOff[t]]]++;
                else {
                  curL[257 + LEN_CODE[c & 0xffff]]++;
                  curD[DIST_CODE[d]]++;
                }
              }
            }
            for (let s = 0; s < 286; s++) remL[s] = totL[s] - curL[s];
            for (let d = 0; d < 30; d++) remD[d] = totD[d] - curD[d];
            const b =
              exactSliceBits(curL, curD, tokRawOff[cand] - bk.rawStart) +
              exactSliceBits(remL, remD, bk.rawEnd - tokRawOff[cand]);
            if (b < bestBits) {
              bestBits = b;
              bestMid = cand;
            } else {
              if (dir === -1) {
                for (let t = cand; t < bestMid; t++) {
                  const c = tokens[t];
                  const d = c >>> 16;
                  if (d === 0) curL[raw[tokRawOff[t]]]++;
                  else {
                    curL[257 + LEN_CODE[c & 0xffff]]++;
                    curD[DIST_CODE[d]]++;
                  }
                }
              } else {
                for (let t = bestMid; t < cand; t++) {
                  const c = tokens[t];
                  const d = c >>> 16;
                  if (d === 0) curL[raw[tokRawOff[t]]]--;
                  else {
                    curL[257 + LEN_CODE[c & 0xffff]]--;
                    curD[DIST_CODE[d]]--;
                  }
                }
              }
              break;
            }
          }
        }
      }
      queue.unshift(
        { tokenStart: bk.tokenStart, tokenEnd: bestMid, rawStart: bk.rawStart, rawEnd: tokRawOff[bestMid] },
        { tokenStart: bestMid, tokenEnd: bk.tokenEnd, rawStart: tokRawOff[bestMid], rawEnd: bk.rawEnd },
      );
    } else {
      out.push(bk);
    }
  }

  out.push(...queue);
  out.sort((a, b) => a.tokenStart - b.tokenStart);

  if (out.length > 1) {
    const splitToks = [out[0].tokenStart];
    for (let i = 0; i < out.length; i++) splitToks.push(out[i].tokenEnd);
    polishAndMergeSplitTokens(raw, tokens, tokRawOff, splitToks, [32, 8, 2, 1]);
    const polished: LzBlockSlice[] = [];
    for (let m = 0; m < splitToks.length - 1; m++) {
      const ts = splitToks[m];
      const te = splitToks[m + 1];
      if (te > ts) {
        polished.push({
          tokenStart: ts,
          tokenEnd: te,
          rawStart: tokRawOff[ts],
          rawEnd: tokRawOff[te],
        });
      }
    }
    return polished;
  }
  return out;
}

function collapseBlockRunStrides(
  raw: Uint8Array,
  tokens: Uint32Array,
  tokRawOff: Uint32Array,
  blocks: LzBlockSlice[],
  bpp: number,
): void {
  if (bpp <= 1) return;
  const lf = new Uint32Array(286);
  const df = new Uint32Array(30);
  const dfCand = new Uint32Array(30);
  const dcBpp = DIST_CODE[bpp];

  for (let b = 0; b < blocks.length; b++) {
    const bk = blocks[b];
    const rawLen = bk.rawEnd - bk.rawStart;
    lf.fill(0);
    df.fill(0);
    let d1Cnt = 0;
    let dbppCnt = 0;
    for (let t = bk.tokenStart; t < bk.tokenEnd; t++) {
      const c = tokens[t];
      const d = c >>> 16;
      if (d === 0) {
        lf[raw[tokRawOff[t]]]++;
      } else {
        lf[257 + LEN_CODE[c & 0xffff]]++;
        df[DIST_CODE[d]]++;
        if (d === 1) d1Cnt++;
        else if (d === bpp) dbppCnt++;
      }
    }
    if (d1Cnt === 0 && dbppCnt === 0) continue;

    const baseBits = exactSliceBits(lf, df, rawLen);

    // Direction A: collapse valid d=1 -> d=bpp
    let movedToBpp = 0;
    if (d1Cnt > 0 && dbppCnt > 0) {
      for (let t = bk.tokenStart; t < bk.tokenEnd; t++) {
        const c = tokens[t];
        if ((c >>> 16) === 1) {
          const len = c & 0xffff;
          const pos = tokRawOff[t];
          if (pos >= bpp) {
            let ok = true;
            for (let j = 0; j < len; j++) {
              if (raw[pos - bpp + j] !== raw[pos + j]) {
                ok = false;
                break;
              }
            }
            if (ok) movedToBpp++;
          }
        }
      }
    }

    // Direction B: collapse valid d=bpp -> d=1
    let movedTo1 = 0;
    if (dbppCnt > 0 && d1Cnt > 0) {
      for (let t = bk.tokenStart; t < bk.tokenEnd; t++) {
        const c = tokens[t];
        if ((c >>> 16) === bpp) {
          const len = c & 0xffff;
          const pos = tokRawOff[t];
          if (pos >= 1) {
            let ok = true;
            for (let j = 0; j < len; j++) {
              if (raw[pos - 1 + j] !== raw[pos + j]) {
                ok = false;
                break;
              }
            }
            if (ok) movedTo1++;
          }
        }
      }
    }

    let bestDir = 0;
    let bestBits = baseBits;

    if (movedToBpp > 0) {
      dfCand.set(df);
      dfCand[0] -= movedToBpp;
      dfCand[dcBpp] += movedToBpp;
      const bitsA = exactSliceBits(lf, dfCand, rawLen);
      if (bitsA < bestBits || (bitsA === bestBits && dbppCnt >= d1Cnt)) {
        bestBits = bitsA;
        bestDir = 1;
      }
    }

    if (movedTo1 > 0) {
      dfCand.set(df);
      dfCand[dcBpp] -= movedTo1;
      dfCand[0] += movedTo1;
      const bitsB = exactSliceBits(lf, dfCand, rawLen);
      if (bitsB < bestBits || (bitsB === bestBits && bestDir === 0 && d1Cnt > dbppCnt)) {
        bestBits = bitsB;
        bestDir = 2;
      }
    }

    if (bestDir === 1) {
      for (let t = bk.tokenStart; t < bk.tokenEnd; t++) {
        const c = tokens[t];
        if ((c >>> 16) === 1) {
          const len = c & 0xffff;
          const pos = tokRawOff[t];
          if (pos >= bpp) {
            let ok = true;
            for (let j = 0; j < len; j++) {
              if (raw[pos - bpp + j] !== raw[pos + j]) {
                ok = false;
                break;
              }
            }
            if (ok) tokens[t] = (bpp << 16) | len;
          }
        }
      }
    } else if (bestDir === 2) {
      for (let t = bk.tokenStart; t < bk.tokenEnd; t++) {
        const c = tokens[t];
        if ((c >>> 16) === bpp) {
          const len = c & 0xffff;
          const pos = tokRawOff[t];
          if (pos >= 1) {
            let ok = true;
            for (let j = 0; j < len; j++) {
              if (raw[pos - 1 + j] !== raw[pos + j]) {
                ok = false;
                break;
              }
            }
            if (ok) tokens[t] = (1 << 16) | len;
          }
        }
      }
    }
  }
}

function concentrateDistancesInWasm(
  k: WasmKernels,
  raw: Uint8Array,
  n: number,
  tokens: Uint32Array,
  tokRawOff: Uint32Array,
  tokCount: number,
  blocks: LzBlockSlice[],
  rowLen: number,
  bpp: number,
  maxPasses: number,
): void {
  const backup = tokens.slice(0, tokCount);
  const beforeBytes = measureZlibExactBytes(raw, tokens, blocks);

  collapseBlockRunStrides(raw, tokens, tokRawOff, blocks, bpp);

  const wasmToks = k.u32.subarray(TOKENS_BASE >> 2, (TOKENS_BASE >> 2) + tokCount);
  const wasmOffs = k.u32.subarray(TOK_OFF_BASE >> 2, (TOK_OFF_BASE >> 2) + tokCount + 1);
  if (tokens.byteOffset !== TOKENS_BASE) wasmToks.set(tokens.subarray(0, tokCount));
  if (tokRawOff.byteOffset !== TOK_OFF_BASE) wasmOffs.set(tokRawOff.subarray(0, tokCount + 1));

  const lf = new Uint32Array(286);
  const df = new Uint32Array(30);
  const numBlks = blocks.length;

  for (let b = 0; b < numBlks; b++) {
    k.i32[(BLK_END_TOK_BASE >> 2) + b] = blocks[b].tokenEnd;
  }

  for (let pass = 0; pass < maxPasses; pass++) {
    for (let b = 0; b < numBlks; b++) {
      const bk = blocks[b];
      lf.fill(0);
      df.fill(0);
      for (let t = bk.tokenStart; t < bk.tokenEnd; t++) {
        const c = wasmToks[t];
        const d = c >>> 16;
        if (d === 0) lf[raw[wasmOffs[t]]]++;
        else {
          lf[257 + LEN_CODE[c & 0xffff]]++;
          df[DIST_CODE[d]]++;
        }
      }
      lf[256] = 1;
      const spec = buildDynamicBlockSpec(lf, df, false);
      const fixB = computeFixedBlockBits(lf, df);
      const dcBase = (BLK_DCOST_BASE >> 2) + b * 32;
      const dfBase = (BLK_DFREQ_BASE >> 2) + b * 32;
      if (fixB <= spec.totalBits) {
        k.i32[dcBase] = -1;
      } else {
        for (let dc = 0; dc < 30; dc++) {
          k.i32[dcBase + dc] = (spec.distLengths[dc] > 0 ? spec.distLengths[dc] : 15) + DIST_EXTRA[dc];
          k.i32[dfBase + dc] = df[dc];
        }
        let canImpMask = 0;
        for (let dc = 0; dc < 30; dc++) {
          const c = k.i32[dcBase + dc];
          const f2 = df[dc] * 2;
          for (let odc = 0; odc < 30; odc++) {
            if (odc === dc) continue;
            const oc = k.i32[dcBase + odc];
            if (oc < c || (oc === c && df[odc] > f2)) {
              canImpMask |= 1 << dc;
              break;
            }
          }
        }
        k.i32[dcBase + 30] = canImpMask;
      }
    }
    const chg = k.reselectDistances(n, tokCount, numBlks, rowLen);
    if (chg === 0) break;
  }

  // Exact-guarded singleton & tail-HDIST distance pruning pass
  if (tokCount <= 96000) {
    const midBackup = wasmToks.slice();
    const midBytes = measureZlibExactBytes(raw, wasmToks, blocks);
    let anyPrune = false;
    for (let b = 0; b < numBlks; b++) {
      const bk = blocks[b];
      lf.fill(0);
      df.fill(0);
      for (let t = bk.tokenStart; t < bk.tokenEnd; t++) {
        const c = wasmToks[t];
        const d = c >>> 16;
        if (d === 0) lf[raw[wasmOffs[t]]]++;
        else {
          lf[257 + LEN_CODE[c & 0xffff]]++;
          df[DIST_CODE[d]]++;
        }
      }
      lf[256] = 1;
      const spec = buildDynamicBlockSpec(lf, df, false);
      const fixB = computeFixedBlockBits(lf, df);
      const dcBase = (BLK_DCOST_BASE >> 2) + b * 32;
      const dfBase = (BLK_DFREQ_BASE >> 2) + b * 32;
      if (fixB <= spec.totalBits) {
        k.i32[dcBase] = -1;
      } else {
        for (let dc = 0; dc < 30; dc++) {
          const isTail = dc === spec.hdist - 1;
          const tax = df[dc] === 1 ? (isTail ? 4 : 2) : df[dc] === 2 && isTail ? 2 : 0;
          if (tax > 0) anyPrune = true;
          k.i32[dcBase + dc] = (spec.distLengths[dc] > 0 ? spec.distLengths[dc] + tax : 18) + DIST_EXTRA[dc];
          k.i32[dfBase + dc] = df[dc];
        }
        let canImpMask = 0;
        for (let dc = 0; dc < 30; dc++) {
          const c = k.i32[dcBase + dc];
          const f2 = df[dc] * 2;
          for (let odc = 0; odc < 30; odc++) {
            if (odc === dc) continue;
            const oc = k.i32[dcBase + odc];
            if (oc < c || (oc === c && df[odc] > f2)) {
              canImpMask |= 1 << dc;
              break;
            }
          }
        }
        k.i32[dcBase + 30] = canImpMask;
      }
    }
    if (anyPrune && k.reselectDistances(n, tokCount, numBlks, rowLen) > 0) {
      if (measureZlibExactBytes(raw, wasmToks, blocks) > midBytes) {
        wasmToks.set(midBackup);
      }
    }
  }

  if (tokens.byteOffset !== TOKENS_BASE) {
    tokens.subarray(0, tokCount).set(wasmToks);
  }
  if (measureZlibExactBytes(raw, tokens, blocks) > beforeBytes) {
    tokens.subarray(0, tokCount).set(backup);
  }
}

export interface PalettePostOpt {
  plte: Uint8Array;
  samples: Uint8Array;
  trnsLen: number;
  plan: Uint8Array;
  exactUpMask: Uint8Array;
  width: number;
  height: number;
}

export interface DeflateOptions {
  btSteps?: number;
  runSteps?: number;
  seedMode?: 'fixed' | 'chunked' | 'both';
  basinIters?: number;
  multiBlockIters?: number;
  postSplitReparse?: boolean;
  splitHintBytes?: readonly number[];
  rowLen?: number;
  bpp?: number;
  isPhoto?: boolean;
  fastScreenOnly?: boolean;
  palettePostOpt?: PalettePostOpt;
}

export function compressRawInWasm(n: number, opts: DeflateOptions = {}): Uint8Array {
  const k = getWasmKernels();
  const btSteps = opts.btSteps ?? 320;
  const runSteps = opts.runSteps ?? 64;
  const seedMode = opts.seedMode ?? 'both';
  const basinIters = opts.basinIters ?? 2;
  const multiBlockIters = opts.multiBlockIters ?? 2;
  const postSplitReparse = opts.postSplitReparse ?? true;
  const splitHintBytes = opts.splitHintBytes ?? [];
  const rowLen = opts.rowLen ?? 0;
  const bpp = opts.bpp ?? (rowLen > 1 ? Math.max(1, Math.round((rowLen - 1) / 1280)) : 1);
  const isPhoto = opts.isPhoto ?? false;

  const rawView = k.u8.subarray(RAW_BASE, RAW_BASE + n);

  // 1. Precompute Alias-Free 64K-Ring 256K-BT3 + HEAD4 + Dual-Stride + rowLen Pareto Matches & PREV3/PREV4 Chains ONCE!
  k.i32[ROW_LEN_PARAM_BASE >> 2] = rowLen;
  k.i32[BPP_PARAM_BASE >> 2] = bpp;
  k.i32[IS_PHOTO_PARAM_BASE >> 2] = isPhoto ? 1 : 0;
  k.findAllMatches(n, btSteps, runSteps);
  if (!opts.fastScreenOnly) {
    k.buildDistanceChains(n);
  }

  interface StreamCand {
    fastB: number;
    cnt: number;
    blks: LzBlockSlice[];
    toks: Uint32Array;
  }
  const topCands: StreamCand[] = [];

  const recordCandidate = (toks: Uint32Array, cnt: number, blks: LzBlockSlice[], _checkExact = false) => {
    const fastB = measureZlibExactBytes(rawView, toks, blks, false);
    for (let i = 0; i < topCands.length; i++) {
      if (topCands[i].fastB === fastB && topCands[i].cnt === cnt && topCands[i].blks.length === blks.length) {
        return;
      }
    }
    if (topCands.length < 14 || fastB < topCands[topCands.length - 1].fastB) {
      topCands.push({ fastB, cnt, blks, toks: toks.slice(0, cnt) });
      topCands.sort((a, b) => a.fastB - b.fastB);
      if (topCands.length > 14) topCands.pop();
    }
  };

  const blkLit = new Uint32Array(286);
  const blkDist = new Uint32Array(30);

  interface BasinSeed {
    basin: number;
    blocks: LzBlockSlice[];
    tokens: Uint32Array;
    rawOff: Uint32Array;
    count: number;
    fastBytes: number;
  }
  const basinSeeds: BasinSeed[] = [];
  const basinsToRun = seedMode === 'fixed' ? [0] : seedMode === 'chunked' ? [1] : [0, 1];

  const beamFor = (cnt: number) => (cnt <= 36000 ? 8 : 6);

  const pushSplitSeed = (basinId: number, tokSrc: Uint32Array, offSrc: Uint32Array, count: number) => {
    const splitChunks = count > 36000 ? 72 : 60;
    const tokCopy = tokSrc.slice(0, count);
    const offCopy = offSrc.slice(0, count + 1);
    let blocks = splitBlocksOptimal(rawView, tokCopy, offCopy, count, splitHintBytes, splitChunks, beamFor(count));
    blocks = refineBlocksRecursive(rawView, tokCopy, offCopy, blocks);
    concentrateDistancesInWasm(k, rawView, n, tokCopy, offCopy, count, blocks, rowLen, bpp, 2);
    const fastBytes = measureZlibExactBytes(rawView, tokCopy, blocks, false);
    recordCandidate(tokCopy, count, blocks, true);
    basinSeeds.push({ basin: basinId, blocks, tokens: tokCopy, rawOff: offCopy, count, fastBytes });
  };

  for (const basin of basinsToRun) {
    let parsed: ParsedTokens | null = null;
    let smoothedSnap: { tokens: Uint32Array; rawOff: Uint32Array; count: number } | null = null;
    let midExactSnap: { tokens: Uint32Array; rawOff: Uint32Array; count: number } | null = null;

    if (basin === 0) {
      k.i32[BLOCK_STARTS_BASE >> 2] = 0;
      setFixedCostTable(k.i32, 0);
      let prevG0Lit: Uint32Array | null = null;
      let prevG0Dist: Uint32Array | null = null;
      for (let it = 0; it < basinIters; it++) {
        k.optimalParseBackward(n, 1);
        parsed = extractTokensWasm(k, n);
        if (it === 1 && basinIters >= 3 && !opts.fastScreenOnly) {
          smoothedSnap = {
            tokens: parsed.tokens.slice(0, parsed.count),
            rawOff: parsed.tokRawOff.slice(0, parsed.count + 1),
            count: parsed.count,
          };
        } else if (it === 3 && basinIters >= 6 && !opts.fastScreenOnly) {
          midExactSnap = {
            tokens: parsed.tokens.slice(0, parsed.count),
            rawOff: parsed.tokRawOff.slice(0, parsed.count + 1),
            count: parsed.count,
          };
        }
        if (it < basinIters - 1) {
          collapseBlockRunStrides(
            rawView,
            parsed.tokens,
            parsed.tokRawOff,
            [{ tokenStart: 0, tokenEnd: parsed.count, rawStart: 0, rawEnd: n }],
            bpp,
          );
          parsed.litFreq.fill(0);
          parsed.distFreq.fill(0);
          for (let t = 0; t < parsed.count; t++) {
            const tk = parsed.tokens[t];
            const d = tk >>> 16;
            if (d === 0) parsed.litFreq[rawView[parsed.tokRawOff[t]]]++;
            else {
              parsed.litFreq[257 + LEN_CODE[tk & 0xffff]]++;
              parsed.distFreq[DIST_CODE[d]]++;
            }
          }
          parsed.litFreq[256] = 1;
          if (it === 0) {
            setEntropyCostTable(k.i32, 0, parsed.litFreq, parsed.distFreq, 0.35);
          } else if (it === 1 && basinIters >= 4) {
            setEntropyCostTable(k.i32, 0, parsed.litFreq, parsed.distFreq, 0.08, prevG0Lit, prevG0Dist, 0.5);
          } else {
            setExactHuffmanCostTable(k.i32, 0, parsed.litFreq, parsed.distFreq);
          }
          prevG0Lit = parsed.litFreq.slice();
          prevG0Dist = parsed.distFreq.slice();
        }
      }
    } else {
      const targetChunk = basin === 2 ? 38400 : 98304;
      const seedBlocks = Math.min(32, Math.max(1, Math.round(n / targetChunk)));
      const chunkBytes = Math.ceil(n / seedBlocks);
      const shortDist = new Uint32Array(30);
      for (let d = 0; d < 30; d++) shortDist[d] = Math.max(1, Math.floor(8192 / ((d + 1) * (d + 2))));

      for (let m = 0; m < seedBlocks; m++) {
        const sOff = m * chunkBytes;
        const eOff = Math.min(n, sOff + chunkBytes);
        k.i32[(BLOCK_STARTS_BASE >> 2) + m] = sOff;
        blkLit.fill(0);
        for (let i = sOff; i < eOff; i++) blkLit[rawView[i]]++;
        const lenScale = Math.max(1, Math.floor((eOff - sOff) / 96));
        for (let lc = 0; lc < 29; lc++) blkLit[257 + lc] = Math.max(1, Math.floor(lenScale / (lc + 2)));
        setEntropyCostTable(k.i32, m, blkLit, shortDist, 0.75);
      }

      const b1Iters = basinIters >= 5 ? 3 : Math.min(basinIters, 2);
      for (let it = 0; it < b1Iters; it++) {
        k.optimalParseBackward(n, seedBlocks);
        parsed = extractTokensWasm(k, n);
        if (it === 1 && b1Iters >= 3 && !opts.fastScreenOnly) {
          smoothedSnap = {
            tokens: parsed.tokens.slice(0, parsed.count),
            rawOff: parsed.tokRawOff.slice(0, parsed.count + 1),
            count: parsed.count,
          };
        }
        if (it < b1Iters - 1) {
          let tIdx = 0;
          for (let m = 0; m < seedBlocks; m++) {
            const targetEnd = m === seedBlocks - 1 ? n : (m + 1) * chunkBytes;
            blkLit.fill(0);
            blkDist.fill(0);
            while (tIdx < parsed.count && parsed.tokRawOff[tIdx] < targetEnd) {
              const tok = parsed.tokens[tIdx];
              const dist = tok >>> 16;
              if (dist === 0) blkLit[rawView[parsed.tokRawOff[tIdx]]]++;
              else {
                blkLit[257 + LEN_CODE[tok & 0xffff]]++;
                blkDist[DIST_CODE[dist]]++;
              }
              tIdx++;
            }
            setEntropyCostTable(k.i32, m, blkLit, blkDist, it === 0 ? 0.35 : 0.08);
          }
        }
      }
    }

    const p = parsed!;
    if (opts.fastScreenOnly) {
      const blocks = splitBlocksOptimal(rawView, p.tokens, p.tokRawOff, p.count, splitHintBytes, 48);
      collapseBlockRunStrides(rawView, p.tokens, p.tokRawOff, blocks, bpp);
      return new Uint8Array(measureZlibExactBytes(rawView, p.tokens, blocks, false));
    }
    pushSplitSeed(basin, p.tokens, p.tokRawOff, p.count);
  }

  basinSeeds.sort((a, b) => a.fastBytes - b.fastBytes);

  const refineBasin = (seed: BasinSeed, iters: number) => {
    let curBlocks = seed.blocks;
    let curTokens = seed.tokens;
    let curRawOff = seed.rawOff;
    let curCount = seed.count;
    let basinBestFast = seed.fastBytes;
    let basinBestBlocks = seed.blocks;
    let basinBestTokens = seed.tokens;
    let basinBestOff = seed.rawOff;
    let basinBestCount = seed.count;
    let prevRoundLits: Uint32Array[] | null = null;
    let prevRoundDists: Uint32Array[] | null = null;

    const runOneParse = (
      blks: LzBlockSlice[],
      toks: Uint32Array,
      offs: Uint32Array,
      smoothAlpha: number,
      distPasses = 2,
      mixPrev = 0,
      singletonPrune = false,
    ) => {
      const M = blks.length;
      const nextLits: Uint32Array[] = [];
      const nextDists: Uint32Array[] = [];
      for (let m = 0; m < M; m++) {
        const blk = blks[m];
        k.i32[(BLOCK_STARTS_BASE >> 2) + m] = blk.rawStart;
        blkLit.fill(0);
        blkDist.fill(0);
        for (let t = blk.tokenStart; t < blk.tokenEnd; t++) {
          const tok = toks[t];
          const dist = tok >>> 16;
          if (dist === 0) blkLit[rawView[offs[t]]]++;
          else {
            blkLit[257 + LEN_CODE[tok & 0xffff]]++;
            blkDist[DIST_CODE[dist]]++;
          }
        }
        const pL = mixPrev > 0 && prevRoundLits !== null && prevRoundLits.length === M ? prevRoundLits[m] : null;
        const pD = mixPrev > 0 && prevRoundDists !== null && prevRoundDists.length === M ? prevRoundDists[m] : null;
        if (smoothAlpha > 0) setEntropyCostTable(k.i32, m, blkLit, blkDist, smoothAlpha, pL, pD, mixPrev);
        else if (singletonPrune) setSingletonPrunedCostTable(k.i32, m, blkLit, blkDist);
        else setExactHuffmanCostTable(k.i32, m, blkLit, blkDist);
        nextLits.push(blkLit.slice());
        nextDists.push(blkDist.slice());
      }
      prevRoundLits = nextLits;
      prevRoundDists = nextDists;
      k.optimalParseBackward(n, M);
      const reparsed = extractTokensWasm(k, n);
      const snapped: LzBlockSlice[] = [];
      let tIdx = 0;
      for (let m = 0; m < M; m++) {
        const ts = tIdx;
        const targetEnd = m === M - 1 ? n : blks[m].rawEnd;
        while (tIdx < reparsed.count && reparsed.tokRawOff[tIdx] < targetEnd) tIdx++;
        if (tIdx > ts) {
          snapped.push({
            tokenStart: ts,
            tokenEnd: tIdx,
            rawStart: reparsed.tokRawOff[ts],
            rawEnd: reparsed.tokRawOff[tIdx],
          });
        }
      }
      const rToks = reparsed.tokens.slice(0, reparsed.count);
      const rOffs = reparsed.tokRawOff.slice(0, reparsed.count + 1);
      if (snapped.length > 0) {
        if (distPasses > 0) {
          concentrateDistancesInWasm(k, rawView, n, rToks, rOffs, reparsed.count, snapped, rowLen, bpp, distPasses);
        } else {
          collapseBlockRunStrides(rawView, rToks, rOffs, snapped, bpp);
        }
      }
      return { snapped, rToks, rOffs, rCount: reparsed.count };
    };

    for (let round = 0; round < iters; round++) {
      const useSmooth = round === 0 && iters >= 3 && (isPhoto || bpp < 4);
      const smoothAlpha = useSmooth ? 0.25 : round === 1 && iters >= 4 ? 0.06 : 0;
      const mixPrev = round === 1 && iters >= 4 ? 0.5 : 0;
      let res = runOneParse(curBlocks, curTokens, curRawOff, smoothAlpha, round === iters - 1 ? 2 : 1, mixPrev);
      if (res.snapped.length > 0) {
        let snapFast = measureZlibExactBytes(rawView, res.rToks, res.snapped, false);
        if (smoothAlpha > 0 && !isPhoto && snapFast > basinBestFast + 24) {
          const exactRes = runOneParse(curBlocks, curTokens, curRawOff, 0);
          if (exactRes.snapped.length > 0) {
            const exactFast = measureZlibExactBytes(rawView, exactRes.rToks, exactRes.snapped, false);
            if (exactFast < snapFast) {
              res = exactRes;
              snapFast = exactFast;
            }
          }
        }
        recordCandidate(res.rToks, res.rCount, res.snapped, round === iters - 1);
        if (snapFast <= basinBestFast) {
          basinBestFast = snapFast;
          basinBestBlocks = res.snapped;
          basinBestTokens = res.rToks;
          basinBestOff = res.rOffs;
          basinBestCount = res.rCount;
        }
        if (snapFast <= basinBestFast + (smoothAlpha > 0 ? 160 : 24)) {
          curBlocks = res.snapped;
          curTokens = res.rToks;
          curRawOff = res.rOffs;
          curCount = res.rCount;
        }
      }

      // Mid-Basin Pass-2b Re-Split: record intermediate specialized block split into candidate pool without perturbing curBlocks!
      if (round === 1 && iters >= 3 && n <= 1500000 && basinBestCount <= 120000) {
        let midBlocks = splitBlocksOptimal(
          rawView,
          basinBestTokens,
          basinBestOff,
          basinBestCount,
          splitHintBytes,
          basinBestCount > 36000 ? 96 : 72,
          beamFor(basinBestCount),
        );
        midBlocks = refineBlocksRecursive(rawView, basinBestTokens, basinBestOff, midBlocks);
        const midCopy = basinBestTokens.slice(0, basinBestCount);
        concentrateDistancesInWasm(k, rawView, n, midCopy, basinBestOff, basinBestCount, midBlocks, rowLen, bpp, 2);
        recordCandidate(midCopy, basinBestCount, midBlocks, false);
      }

      if (round === iters - 1) {
        let reSplitBlocks = splitBlocksOptimal(
          rawView,
          basinBestTokens,
          basinBestOff,
          basinBestCount,
          splitHintBytes,
          basinBestCount > 240000 ? 64 : basinBestCount > 36000 ? 96 : 72,
          beamFor(basinBestCount),
        );
        reSplitBlocks = refineBlocksRecursive(rawView, basinBestTokens, basinBestOff, reSplitBlocks);
        const splitCopy = basinBestTokens.slice(0, basinBestCount);
        concentrateDistancesInWasm(k, rawView, n, splitCopy, basinBestOff, basinBestCount, reSplitBlocks, rowLen, bpp, 3);
        const candFast = measureZlibExactBytes(rawView, splitCopy, reSplitBlocks, false);
        recordCandidate(splitCopy, basinBestCount, reSplitBlocks, true);

        let ranFinPrn = false;
        if (candFast <= basinBestFast + 12) {
          const F = reSplitBlocks.length;
          if (postSplitReparse && F > 1) {
            const fin = runOneParse(reSplitBlocks, splitCopy, basinBestOff, 0, 3);
            if (fin.snapped.length > 0) {
              recordCandidate(fin.rToks, fin.rCount, fin.snapped, true);
              let finLeaf = fin;
              if (n <= 1500000 && basinBestCount <= 120000) {
                const fin2 = runOneParse(fin.snapped, fin.rToks, fin.rOffs, 0, 3);
                if (fin2.snapped.length > 0) {
                  recordCandidate(fin2.rToks, fin2.rCount, fin2.snapped, true);
                  if (
                    measureZlibExactBytes(rawView, fin2.rToks, fin2.snapped, false) <=
                    measureZlibExactBytes(rawView, fin.rToks, fin.snapped, false)
                  ) {
                    finLeaf = fin2;
                  }
                }
              }
              if (n <= 1500000 || !isPhoto) {
                const prn = runOneParse(finLeaf.snapped, finLeaf.rToks, finLeaf.rOffs, 0, 2, 0, true);
                if (prn.snapped.length > 0) {
                  recordCandidate(prn.rToks, prn.rCount, prn.snapped, true);
                  if (n <= 1500000 && basinBestCount <= 96000) {
                    const prnEx = runOneParse(prn.snapped, prn.rToks, prn.rOffs, 0, 3);
                    if (prnEx.snapped.length > 0) {
                      recordCandidate(prnEx.rToks, prnEx.rCount, prnEx.snapped, true);
                    }
                  }
                }
                ranFinPrn = true;
              }
            }
          }
        }
        const bestCopy = basinBestTokens.slice(0, basinBestCount);
        concentrateDistancesInWasm(k, rawView, n, bestCopy, basinBestOff, basinBestCount, basinBestBlocks, rowLen, bpp, 3);
        recordCandidate(bestCopy, basinBestCount, basinBestBlocks, true);
        if (!ranFinPrn && n <= 1500000) {
          const bestPrn = runOneParse(basinBestBlocks, bestCopy, basinBestOff, 0, 2, 0, true);
          if (bestPrn.snapped.length > 0) {
            recordCandidate(bestPrn.rToks, bestPrn.rCount, bestPrn.snapped, true);
          }
        }
      }
    }
  };

  if (multiBlockIters > 0 && basinSeeds.length > 0) {
    const refined = new Set<BasinSeed>();
    refineBasin(basinSeeds[0], multiBlockIters);
    refined.add(basinSeeds[0]);
    if (n <= 1500000 && basinSeeds.length > 1 && basinSeeds[1].fastBytes <= basinSeeds[0].fastBytes * 1.006 + 64) {
      refineBasin(basinSeeds[1], Math.max(2, multiBlockIters - 1));
      refined.add(basinSeeds[1]);
    }
    if (n <= 1500000 && seedMode === 'both') {
      const otherBasin = basinSeeds.find((s) => s.basin !== basinSeeds[0].basin && !refined.has(s));
      if (otherBasin && otherBasin.fastBytes <= basinSeeds[0].fastBytes * 1.008 + 64) {
        refineBasin(otherBasin, Math.max(2, multiBlockIters - 1));
      }
    }
  }

  let bestIdx = 0;
  let bestExact = measureZlibExactBytes(rawView, topCands[0].toks, topCands[0].blks, true);
  const exactCheckCount = Math.min(4, topCands.length);
  for (let i = 1; i < exactCheckCount; i++) {
    if (topCands[i].fastB <= topCands[0].fastB + 20) {
      const ex = measureZlibExactBytes(rawView, topCands[i].toks, topCands[i].blks, true);
      if (ex < bestExact) {
        bestExact = ex;
        bestIdx = i;
      }
    }
  }
  const win = topCands[bestIdx];

  // Cached O(M) Post-Zopfli Exact-Header Adjacent-Block Merge Check (replaces O(M^3) full-stream recomputation!)
  if (win.blks.length >= 2) {
    const exactSingleBlkBits = (bk: LzBlockSlice): number => {
      blkLit.fill(0);
      blkDist.fill(0);
      let pos = bk.rawStart;
      for (let t = bk.tokenStart; t < bk.tokenEnd; t++) {
        const tok = win.toks[t];
        const d = tok >>> 16;
        if (d === 0) blkLit[rawView[pos++]]++;
        else {
          const len = tok & 0xffff;
          blkLit[257 + LEN_CODE[len]]++;
          blkDist[DIST_CODE[d]]++;
          pos += len;
        }
      }
      blkLit[256] = 1;
      const dynB = buildDynamicBlockSpec(blkLit, blkDist, true).totalBits;
      const fixB = computeFixedBlockBits(blkLit, blkDist);
      const rawLen = bk.rawEnd - bk.rawStart;
      const numStored = Math.max(1, Math.ceil(rawLen / 65535));
      const storedB = 4 + 32 + rawLen * 8 + (numStored - 1) * 40;
      return Math.min(dynB, fixB, storedB);
    };

    const curBlks = win.blks.slice();
    const blkBits = curBlks.map((b) => exactSingleBlkBits(b));
    let totalBits = blkBits.reduce((s, x) => s + x, 0);
    let merged = true;
    while (merged && curBlks.length >= 2) {
      merged = false;
      for (let m = 0; m < curBlks.length - 1; m++) {
        const combBlk: LzBlockSlice = {
          tokenStart: curBlks[m].tokenStart,
          tokenEnd: curBlks[m + 1].tokenEnd,
          rawStart: curBlks[m].rawStart,
          rawEnd: curBlks[m + 1].rawEnd,
        };
        const combB = exactSingleBlkBits(combBlk);
        const oldPairB = blkBits[m] + blkBits[m + 1];
        const newTotal = totalBits - oldPairB + combB;
        if (Math.ceil(newTotal / 8) < Math.ceil(totalBits / 8) || combB < oldPairB) {
          curBlks.splice(m, 2, combBlk);
          blkBits.splice(m, 2, combB);
          totalBits = newTotal;
          merged = true;
          break;
        }
      }
    }
    if (curBlks.length !== win.blks.length) {
      const candEx = measureZlibExactBytes(rawView, win.toks, curBlks, true);
      if (candEx <= bestExact) {
        bestExact = candEx;
        win.blks = curBlks;
      }
    }
  }

  // Exact Token-Invariant Post-Zopfli Palette Permutation with Transition-Exact Pinning!
  if (opts.palettePostOpt) {
    const { plte, samples, trnsLen, plan, exactUpMask, width, height } = opts.palettePostOpt;
    const P = Math.floor(plte.length / 3);
    const pinned = new Uint8Array(256);
    for (let i = 0; i < trnsLen; i++) pinned[i] = 1;
    pinned[0] = 1;
    const rLen = width + 1;
    for (let y = 0; y < height; y++) {
      const ft = plan[y];
      pinned[ft] = 1;
      if (ft !== 0 && !(ft === 2 && exactUpMask[y] === 1)) {
        const r0 = y * width;
        const rawRow = y * rLen + 1;
        for (let x = 0; x < width; x++) {
          const cur = samples[r0 + x];
          const a = x > 0 ? samples[r0 + x - 1] : 0;
          const b = y > 0 ? samples[r0 - width + x] : 0;
          const c = x > 0 && y > 0 ? samples[r0 - width + x - 1] : 0;
          const flat =
            ft === 1 ? cur === a : ft === 2 ? cur === b : ft === 3 ? cur === a && cur === b : cur === a && cur === b && cur === c;
          if (!flat) {
            pinned[cur] = 1;
            pinned[rawView[rawRow + x]] = 1;
            if (ft === 1 || ft === 3 || ft === 4) pinned[a] = 1;
            if (ft === 2 || ft === 3 || ft === 4) pinned[b] = 1;
            if (ft === 4) pinned[c] = 1;
          }
        }
      }
    }
    const freeSyms: number[] = [];
    for (let c = 0; c < P; c++) {
      if (pinned[c] === 0) freeSyms.push(c);
    }
    if (freeSyms.length >= 2) {
      const B = win.blks.length;
      const dynCombs: Uint8Array[] = [];
      const dynOrigLL: Uint8Array[] = [];
      const dynWeights: number[] = [];
      const origL = new Uint32Array(286);
      const origD = new Uint32Array(30);
      for (let b = 0; b < B; b++) {
        const bk = win.blks[b];
        origL.fill(0);
        origD.fill(0);
        let pos = bk.rawStart;
        for (let t = bk.tokenStart; t < bk.tokenEnd; t++) {
          const tok = win.toks[t];
          const d = tok >>> 16;
          if (d === 0) origL[rawView[pos++]]++;
          else {
            const len = tok & 0xffff;
            origL[257 + LEN_CODE[len]]++;
            origD[DIST_CODE[d]]++;
            pos += len;
          }
        }
        origL[256] = 1;
        const spec = buildDynamicBlockSpec(origL, origD, true);
        const rawSpec = buildDynamicBlockSpec(origL, origD, false);
        const fixB = computeFixedBlockBits(origL, origD);
        if (spec.totalBits < fixB) {
          const comb = new Uint8Array(rawSpec.hlit + rawSpec.hdist);
          comb.set(rawSpec.litLenLengths.subarray(0, rawSpec.hlit), 0);
          comb.set(rawSpec.distLengths.subarray(0, rawSpec.hdist), rawSpec.hlit);
          dynCombs.push(comb);
          dynOrigLL.push(rawSpec.litLenLengths.slice(0, 256));
          dynWeights.push(bk.tokenEnd - bk.tokenStart);
        }
      }
      if (dynCombs.length > 0) {
        const F = freeSyms.length;
        const D = dynCombs.length;
        const evalPermBits = (perm: number[]): number => {
          let tot = 0;
          for (let d = 0; d < D; d++) {
            const comb = dynCombs[d];
            const ll = dynOrigLL[d];
            for (let i = 0; i < F; i++) {
              comb[freeSyms[i]] = ll[perm[i]];
            }
            tot += scoreCombinedHeaderBitsFast(comb);
          }
          return tot;
        };

        // Construct fast O(F log F) & O(F^2 * D) multi-block RLE clustering seeds
        const domOrder = Array.from({ length: D }, (_, idx) => idx).sort((a, b) => dynWeights[b] - dynWeights[a]);
        const lexSeed = [...freeSyms].sort((a, b) => {
          for (let kIdx = 0; kIdx < D; kIdx++) {
            const d = domOrder[kIdx];
            const diff = dynOrigLL[d][a] - dynOrigLL[d][b];
            if (diff !== 0) return diff;
          }
          return a - b;
        });
        // Zero-last seed: ascending active code lengths next to ll[0], and unused 0-lengths at P-1 merging into [P..255] code-18 run!
        const zeroLastSeed = [...freeSyms].sort((a, b) => {
          for (let kIdx = 0; kIdx < D; kIdx++) {
            const d = domOrder[kIdx];
            const la = dynOrigLL[d][a] === 0 ? 99 : dynOrigLL[d][a];
            const lb = dynOrigLL[d][b] === 0 ? 99 : dynOrigLL[d][b];
            if (la !== lb) return la - lb;
          }
          return a - b;
        });

        // Slot-aware greedy nearest-neighbor permutation minimizing code-length transitions across all Dynamic blocks
        const nnSeed: number[] = [];
        const used = new Uint8Array(256);
        const workCombs = dynCombs.map((c) => c.slice());
        for (let slotIdx = 0; slotIdx < F; slotIdx++) {
          const targetSlot = freeSyms[slotIdx];
          const nextPinned = slotIdx + 1 < F && freeSyms[slotIdx + 1] === targetSlot + 1 ? -1 : targetSlot + 1;
          let bestSym = -1;
          let bestPen = 1e9;
          for (let cIdx = 0; cIdx < F; cIdx++) {
            const candSym = lexSeed[cIdx];
            if (used[candSym]) continue;
            let pen = 0;
            for (let d = 0; d < D; d++) {
              const l = dynOrigLL[d][candSym];
              if (targetSlot > 0 && workCombs[d][targetSlot - 1] !== l) pen += l === 0 ? 2 : 3;
              if (nextPinned >= 0 && nextPinned < workCombs[d].length && workCombs[d][nextPinned] !== l) {
                pen += l === 0 ? 2 : 3;
              }
            }
            if (pen < bestPen) {
              bestPen = pen;
              bestSym = candSym;
              if (pen === 0) break;
            }
          }
          used[bestSym] = 1;
          nnSeed.push(bestSym);
          for (let d = 0; d < D; d++) workCombs[d][targetSlot] = dynOrigLL[d][bestSym];
        }

        let perm = freeSyms.slice();
        const baseBits = evalPermBits(perm);
        let bestBits = baseBits;
        for (const candSeed of [lexSeed, zeroLastSeed, nnSeed]) {
          const b = evalPermBits(candSeed);
          if (b < bestBits) {
            bestBits = b;
            perm = candSeed.slice();
          }
        }

        // Bounded hill-climb: full swaps+insertions for small palettes (F <= 44), fast windowed local search for large palettes (F > 44)
        let evalBudget = F <= 44 ? 6000 : 2000;
        const maxPasses = F <= 44 ? 3 : 2;
        const winSpan = F <= 44 ? F : 20;
        for (let pass = 0; pass < maxPasses && evalBudget > 0; pass++) {
          let improved = false;
          for (let i = 0; i < F - 1 && evalBudget > 0; i++) {
            const jLim = Math.min(F, i + winSpan);
            for (let j = i + 1; j < jLim && evalBudget > 0; j++) {
              const tmp = perm[i];
              perm[i] = perm[j];
              perm[j] = tmp;
              evalBudget--;
              const b = evalPermBits(perm);
              if (b < bestBits) {
                bestBits = b;
                improved = true;
              } else {
                perm[j] = perm[i];
                perm[i] = tmp;
              }
            }
          }
          if (F <= 44 && evalBudget > 0) {
            for (let i = 0; i < F && evalBudget > 0; i++) {
              const val = perm[i];
              for (let j = 0; j < F && evalBudget > 0; j++) {
                if (j === i) continue;
                if (j < i) {
                  for (let kIdx = i; kIdx > j; kIdx--) perm[kIdx] = perm[kIdx - 1];
                  perm[j] = val;
                } else {
                  for (let kIdx = i; kIdx < j; kIdx++) perm[kIdx] = perm[kIdx + 1];
                  perm[j] = val;
                }
                evalBudget--;
                const b = evalPermBits(perm);
                if (b < bestBits) {
                  bestBits = b;
                  improved = true;
                  break;
                } else {
                  if (j < i) {
                    for (let kIdx = j; kIdx < i; kIdx++) perm[kIdx] = perm[kIdx + 1];
                    perm[i] = val;
                  } else {
                    for (let kIdx = j; kIdx > i; kIdx--) perm[kIdx] = perm[kIdx - 1];
                    perm[i] = val;
                  }
                }
              }
            }
          }
          if (!improved) break;
        }

        if (bestBits < baseBits) {
          const oldToNew = new Uint8Array(256);
          for (let i = 0; i < 256; i++) oldToNew[i] = i;
          for (let i = 0; i < F; i++) {
            oldToNew[perm[i]] = freeSyms[i];
          }
          const rawBackup = rawView.slice();
          for (let y = 0; y < height; y++) {
            if (plan[y] === 0) {
              const rOff = y * rLen + 1;
              for (let x = 0; x < width; x++) {
                rawView[rOff + x] = oldToNew[rawView[rOff + x]];
              }
            }
          }
          const newExact = measureZlibExactBytes(rawView, win.toks, win.blks, true);
          if (newExact <= bestExact) {
            const oldPlte = plte.slice();
            for (let i = 0; i < F; i++) {
              const newIdx = freeSyms[i];
              const oldIdx = perm[i];
              plte[newIdx * 3] = oldPlte[oldIdx * 3];
              plte[newIdx * 3 + 1] = oldPlte[oldIdx * 3 + 1];
              plte[newIdx * 3 + 2] = oldPlte[oldIdx * 3 + 2];
            }
          } else {
            rawView.set(rawBackup);
          }
        }
      }
    }
  }

  return encodeZlibFromBlocks(rawView, win.toks, win.cnt, win.blks);
}
