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
} from './huffman.ts';
import {
  BLK_DCOST_BASE,
  BLK_DFREQ_BASE,
  BLK_END_TOK_BASE,
  BLOCK_STARTS_BASE,
  COST_TABLES_BASE,
  DIST_FREQ_OUT_BASE,
  getWasmKernels,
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
): void {
  const base = (COST_TABLES_BASE >> 2) + blkIdx * 320;
  let totLit = 1;
  for (let s = 0; s < 286; s++) totLit += litFreq[s];
  const logDenomLit = Math.log2(totLit + 286 * alpha);

  for (let s = 0; s < 256; s++) {
    const scaled = Math.round((logDenomLit - Math.log2(litFreq[s] + alpha)) * 16);
    i32[base + s] = scaled < 16 ? 16 : scaled > 264 ? 264 : scaled;
  }
  for (let lc = 0; lc < 29; lc++) {
    const scaled = Math.round((logDenomLit - Math.log2(litFreq[257 + lc] + alpha)) * 16);
    const clamped = scaled < 16 ? 16 : scaled > 264 ? 264 : scaled;
    i32[base + 256 + lc] = clamped + LEN_EXTRA[lc] * 16;
  }

  let totDist = 0;
  for (let d = 0; d < 30; d++) totDist += distFreq[d];
  if (totDist === 0) {
    for (let d = 0; d < 30; d++) {
      i32[base + 288 + d] = (8 + DIST_EXTRA[d]) * 16;
    }
  } else {
    const logDenomDist = Math.log2(totDist + 30 * alpha);
    for (let d = 0; d < 30; d++) {
      const scaled = Math.round((logDenomDist - Math.log2(distFreq[d] + alpha)) * 16);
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

export function splitBlocksOptimal(
  raw: Uint8Array,
  tokens: Uint32Array,
  tokRawOff: Uint32Array,
  tokCount: number,
  splitHintBytes: readonly number[] = [],
  maxChunks = 96,
): LzBlockSlice[] {
  if (tokCount <= 384) {
    return [{ tokenStart: 0, tokenEnd: tokCount, rawStart: 0, rawEnd: raw.length }];
  }

  const uniformChunks = Math.max(48, maxChunks - Math.min(48, splitHintBytes.length));
  const step = Math.max(256, Math.ceil(tokCount / uniformChunks));
  const candSet = new Set<number>([0, tokCount]);
  for (let t = step; t < tokCount; t += step) {
    candSet.add(t);
  }
  if (splitHintBytes.length > 0) {
    let tIdx = 0;
    for (let h = 0; h < splitHintBytes.length; h++) {
      const targetByte = splitHintBytes[h];
      while (tIdx < tokCount && tokRawOff[tIdx] < targetByte) tIdx++;
      if (tIdx > 16 && tIdx < tokCount - 16) candSet.add(tIdx);
    }
  }
  const chunkEnds = [...candSet].sort((a, b) => a - b);
  const K = chunkEnds.length - 1;

  const prefLit = new Uint32Array((K + 1) * 286);
  const prefDist = new Uint32Array((K + 1) * 30);
  const prefExtra = new Float64Array(K + 1);

  for (let k = 0; k < K; k++) {
    const pLitPrev = k * 286;
    const pLitCur = (k + 1) * 286;
    const pDistPrev = k * 30;
    const pDistCur = (k + 1) * 30;
    prefLit.set(prefLit.subarray(pLitPrev, pLitPrev + 286), pLitCur);
    prefDist.set(prefDist.subarray(pDistPrev, pDistPrev + 30), pDistCur);
    let extra = prefExtra[k];

    const tStart = chunkEnds[k];
    const tEnd = chunkEnds[k + 1];
    for (let t = tStart; t < tEnd; t++) {
      const tok = tokens[t];
      const dist = tok >>> 16;
      if (dist === 0) {
        prefLit[pLitCur + raw[tokRawOff[t]]]++;
      } else {
        const len = tok & 0xffff;
        const lc = LEN_CODE[len];
        const dc = DIST_CODE[dist];
        prefLit[pLitCur + 257 + lc]++;
        prefDist[pDistCur + dc]++;
        extra += LEN_EXTRA[lc] + DIST_EXTRA[dc];
      }
    }
    prefExtra[k + 1] = extra;
  }

  const estDp = new Float64Array(K + 1);
  const topPreds: number[][] = Array.from({ length: K + 1 }, () => []);
  const topA = new Int32Array(4);
  const topS = new Float64Array(4);

  for (let b = 1; b <= K; b++) {
    let topLen = 0;
    const bLit = b * 286;
    const bDist = b * 30;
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
      const totalEst = estDp[a] + headerEst + entLit + entDist + (prefExtra[b] - prefExtra[a]);
      if (totalEst < bestEst) bestEst = totalEst;

      if (topLen < 4) {
        let pos = topLen++;
        while (pos > 0 && totalEst < topS[pos - 1]) {
          topS[pos] = topS[pos - 1];
          topA[pos] = topA[pos - 1];
          pos--;
        }
        topS[pos] = totalEst;
        topA[pos] = a;
      } else if (totalEst < topS[3]) {
        let pos = 3;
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

  if (splitTokens.length > 2) {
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
        if (rightEnd - leftStart < 64) continue;

        litL.fill(0);
        distL.fill(0);
        litR.fill(0);
        distR.fill(0);
        for (let t = leftStart; t < mid; t++) addToken(litL, distL, t, 1);
        for (let t = mid; t < rightEnd; t++) addToken(litR, distR, t, 1);

        let bestPairBits =
          exactSliceBits(litL, distL, tokRawOff[mid] - tokRawOff[leftStart]) +
          exactSliceBits(litR, distR, tokRawOff[rightEnd] - tokRawOff[mid]);

        for (const delta of [128, 32, 8, 2, 1]) {
          let improved = true;
          while (improved) {
            improved = false;
            if (mid - delta >= leftStart + 32) {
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
            if (mid + delta <= rightEnd - 32) {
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

    // Exact Adjacent-Block Merge Pass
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
  }

  // Enforce <= 64 blocks for COST_TABLES_BASE by merging smallest adjacent pair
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
  return out;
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
  maxPasses: number,
): void {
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

  if (tokens.byteOffset !== TOKENS_BASE) {
    tokens.subarray(0, tokCount).set(wasmToks);
  }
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
  fastScreenOnly?: boolean;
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

  const rawView = k.u8.subarray(RAW_BASE, RAW_BASE + n);

  // 1. Precompute Alias-Free 64K-Ring 256K-BT3 + HEAD4 + rowLen Pareto Matches & Zero-Clog-Free PREV3/PREV4 Chains ONCE!
  k.i32[ROW_LEN_PARAM_BASE >> 2] = rowLen;
  k.findAllMatches(n, btSteps, runSteps);
  k.buildDistanceChains(n);

  let bestByteLen = 1e18;
  let bestBlocks: LzBlockSlice[] | null = null;
  let bestTokensSnapshot: Uint32Array | null = null;
  let bestTokRawOffSnapshot: Uint32Array | null = null;
  let bestTokCount = 0;

  const blkLit = new Uint32Array(286);
  const blkDist = new Uint32Array(30);

  const basinsToRun = seedMode === 'fixed' ? [0] : seedMode === 'chunked' ? [1] : [0, 1];

  for (const basin of basinsToRun) {
    let parsed: ParsedTokens | null = null;

    if (basin === 0) {
      k.i32[BLOCK_STARTS_BASE >> 2] = 0;
      setFixedCostTable(k.i32, 0);
      for (let it = 0; it < basinIters; it++) {
        k.optimalParseBackward(n, 1);
        parsed = extractTokensWasm(k, n);
        if (it < basinIters - 1) {
          if (it === 0) setEntropyCostTable(k.i32, 0, parsed.litFreq, parsed.distFreq, 0.35);
          else setExactHuffmanCostTable(k.i32, 0, parsed.litFreq, parsed.distFreq);
        }
      }
    } else {
      const seedBlocks = Math.min(32, Math.max(1, Math.round(n / 98304)));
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

      const b1Iters = Math.min(basinIters, 2);
      for (let it = 0; it < b1Iters; it++) {
        k.optimalParseBackward(n, seedBlocks);
        parsed = extractTokensWasm(k, n);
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
            setEntropyCostTable(k.i32, m, blkLit, blkDist, 0.35);
          }
        }
      }
    }

    const p = parsed!;
    if (opts.fastScreenOnly) {
      const blocks = splitBlocksOptimal(rawView, p.tokens, p.tokRawOff, p.count, splitHintBytes, 48);
      return new Uint8Array(measureZlibExactBytes(rawView, p.tokens, blocks));
    }
    const splitChunks = p.count > 36000 ? 96 : 64;
    let blocks = splitBlocksOptimal(rawView, p.tokens, p.tokRawOff, p.count, splitHintBytes, splitChunks);
    blocks = refineBlocksRecursive(rawView, p.tokens, p.tokRawOff, blocks);
    concentrateDistancesInWasm(k, rawView, n, p.tokens, p.tokRawOff, p.count, blocks, rowLen, 2);
    const candBytes = measureZlibExactBytes(rawView, p.tokens, blocks);

    if (candBytes < bestByteLen) {
      bestByteLen = candBytes;
      bestBlocks = blocks;
      bestTokCount = p.count;
      bestTokensSnapshot = p.tokens.slice(0, p.count);
      bestTokRawOffSnapshot = p.tokRawOff.slice(0, p.count + 1);
    }
  }

  // Joint Multi-Block Global-Window Exact-258 Re-Parsing + Block Boundary Re-Optimization + WASM Distance Concentration
  let curBlocks = bestBlocks!;
  let curTokens = bestTokensSnapshot!;
  let curRawOff = bestTokRawOffSnapshot!;
  let curCount = bestTokCount;

  for (let round = 0; round < multiBlockIters; round++) {
    const M = curBlocks.length;
    for (let m = 0; m < M; m++) {
      const blk = curBlocks[m];
      k.i32[(BLOCK_STARTS_BASE >> 2) + m] = blk.rawStart;
      blkLit.fill(0);
      blkDist.fill(0);
      for (let t = blk.tokenStart; t < blk.tokenEnd; t++) {
        const tok = curTokens[t];
        const dist = tok >>> 16;
        if (dist === 0) {
          blkLit[rawView[curRawOff[t]]]++;
        } else {
          blkLit[257 + LEN_CODE[tok & 0xffff]]++;
          blkDist[DIST_CODE[dist]]++;
        }
      }
      if (round === 0 && multiBlockIters >= 3) {
        setEntropyCostTable(k.i32, m, blkLit, blkDist, 0.25);
      } else {
        setExactHuffmanCostTable(k.i32, m, blkLit, blkDist);
      }
    }

    k.optimalParseBackward(n, M);
    const reparsed = extractTokensWasm(k, n);

    const snapped: LzBlockSlice[] = [];
    let tIdx = 0;
    for (let m = 0; m < M; m++) {
      const ts = tIdx;
      const targetEnd = m === M - 1 ? n : curBlocks[m].rawEnd;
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

    if (snapped.length > 0) {
      concentrateDistancesInWasm(k, rawView, n, reparsed.tokens, reparsed.tokRawOff, reparsed.count, snapped, rowLen, 2);
      const snapBytes = measureZlibExactBytes(rawView, reparsed.tokens, snapped);
      if (snapBytes <= bestByteLen || round === 0) {
        if (snapBytes < bestByteLen) {
          bestByteLen = snapBytes;
          bestBlocks = snapped;
          bestTokCount = reparsed.count;
          bestTokensSnapshot = reparsed.tokens.slice(0, reparsed.count);
          bestTokRawOffSnapshot = reparsed.tokRawOff.slice(0, reparsed.count + 1);
        }
        curBlocks = snapped;
        curCount = reparsed.count;
        curTokens = reparsed.tokens.slice(0, reparsed.count);
        curRawOff = reparsed.tokRawOff.slice(0, reparsed.count + 1);
      }
    }

    if (round === multiBlockIters - 1) {
      const baseToks = bestTokensSnapshot!;
      const baseOff = bestTokRawOffSnapshot!;
      const baseCnt = bestTokCount;
      let reSplitBlocks = splitBlocksOptimal(rawView, baseToks, baseOff, baseCnt, splitHintBytes, baseCnt > 36000 ? 96 : 64);
      reSplitBlocks = refineBlocksRecursive(rawView, baseToks, baseOff, reSplitBlocks);
      const splitCopy = baseToks.slice(0, baseCnt);
      concentrateDistancesInWasm(k, rawView, n, splitCopy, baseOff, baseCnt, reSplitBlocks, rowLen, 3);
      const candBytes = measureZlibExactBytes(rawView, splitCopy, reSplitBlocks);
      if (candBytes <= bestByteLen) {
        if (candBytes < bestByteLen) {
          bestByteLen = candBytes;
          bestBlocks = reSplitBlocks;
          bestTokCount = baseCnt;
          bestTokensSnapshot = splitCopy;
        }
        curBlocks = reSplitBlocks;
        const F = curBlocks.length;
        if (postSplitReparse && F > 1) {
          for (let m = 0; m < F; m++) {
            const blk = curBlocks[m];
            k.i32[(BLOCK_STARTS_BASE >> 2) + m] = blk.rawStart;
            blkLit.fill(0);
            blkDist.fill(0);
            for (let t = blk.tokenStart; t < blk.tokenEnd; t++) {
              const tok = splitCopy[t];
              const dist = tok >>> 16;
              if (dist === 0) blkLit[rawView[baseOff[t]]]++;
              else {
                blkLit[257 + LEN_CODE[tok & 0xffff]]++;
                blkDist[DIST_CODE[dist]]++;
              }
            }
            setExactHuffmanCostTable(k.i32, m, blkLit, blkDist);
          }
          k.optimalParseBackward(n, F);
          const aligned = extractTokensWasm(k, n);
          const finSnapped: LzBlockSlice[] = [];
          let ftIdx = 0;
          for (let m = 0; m < F; m++) {
            const fts = ftIdx;
            const fEnd = m === F - 1 ? n : curBlocks[m].rawEnd;
            while (ftIdx < aligned.count && aligned.tokRawOff[ftIdx] < fEnd) ftIdx++;
            if (ftIdx > fts) {
              finSnapped.push({
                tokenStart: fts,
                tokenEnd: ftIdx,
                rawStart: aligned.tokRawOff[fts],
                rawEnd: aligned.tokRawOff[ftIdx],
              });
            }
          }
          if (finSnapped.length > 0) {
            concentrateDistancesInWasm(k, rawView, n, aligned.tokens, aligned.tokRawOff, aligned.count, finSnapped, rowLen, 2);
            const finBytes = measureZlibExactBytes(rawView, aligned.tokens, finSnapped);
            if (finBytes < bestByteLen) {
              bestByteLen = finBytes;
              bestBlocks = finSnapped;
              bestTokCount = aligned.count;
              bestTokensSnapshot = aligned.tokens.slice(0, aligned.count);
            }
          }
        }
      } else {
        // Ensure even if reSplit didn't beat bestBlocks, bestBlocks gets full 3-pass WASM distance concentration!
        const bestCopy = baseToks.slice(0, baseCnt);
        concentrateDistancesInWasm(k, rawView, n, bestCopy, baseOff, baseCnt, bestBlocks!, rowLen, 3);
        const concBytes = measureZlibExactBytes(rawView, bestCopy, bestBlocks!);
        if (concBytes < bestByteLen) {
          bestByteLen = concBytes;
          bestTokCount = baseCnt;
          bestTokensSnapshot = bestCopy;
        }
      }
    }
  }

  return encodeZlibFromBlocks(rawView, bestTokensSnapshot!, bestTokCount, bestBlocks!);
}
