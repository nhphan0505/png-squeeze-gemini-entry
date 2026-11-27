import {
  buildDynamicBlockSpec,
  computeFixedBlockBits,
  DIST_CODE,
  DIST_EXTRA,
  encodeZlibFromBlocks,
  FIXED_LIT_LEN_LENGTHS,
  LEN_CODE,
  LEN_EXTRA,
  type LzBlockSlice,
} from './huffman.ts';
import {
  BLOCK_STARTS_BASE,
  CHOICE_BASE,
  COST_TABLES_BASE,
  getWasmKernels,
  RAW_BASE,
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

function extractTokens(
  rawBaseU8: Uint8Array,
  choiceU32: Uint32Array,
  n: number,
  tokensBuf: Uint32Array,
  rawOffBuf: Uint32Array,
): ParsedTokens {
  const litFreq = new Uint32Array(286);
  const distFreq = new Uint32Array(30);
  let pos = 0;
  let count = 0;
  while (pos < n) {
    const c = choiceU32[pos];
    tokensBuf[count] = c;
    rawOffBuf[count] = pos;
    count++;
    const dist = c >>> 16;
    if (dist === 0) {
      litFreq[rawBaseU8[pos]]++;
      pos++;
    } else {
      const len = c & 0xffff;
      litFreq[257 + LEN_CODE[len]]++;
      distFreq[DIST_CODE[dist]]++;
      pos += len;
    }
  }
  rawOffBuf[count] = n;
  litFreq[256] = 1;
  return { tokens: tokensBuf, tokRawOff: rawOffBuf, count, litFreq, distFreq };
}

function exactSliceBits(
  litFreq: Uint32Array,
  distFreq: Uint32Array,
  rawByteLen: number,
): number {
  litFreq[256] = 1;
  const dynBits = buildDynamicBlockSpec(litFreq, distFreq).totalBits;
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
  const candBuf: Array<{ a: number; score: number }> = [];

  for (let b = 1; b <= K; b++) {
    candBuf.length = 0;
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
      candBuf.push({ a, score: totalEst });
    }

    estDp[b] = bestEst;
    candBuf.sort((x, y) => x.score - y.score);
    const chosen = topPreds[b];
    const limit = Math.min(candBuf.length, 8);
    for (let j = 0; j < limit; j++) chosen.push(candBuf[j].a);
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

export interface DeflateOptions {
  btSteps?: number;
  runSteps?: number;
  basins?: number;
  basinIters?: number;
  multiBlockIters?: number;
  splitHintBytes?: readonly number[];
}

let sharedTokBuf: Uint32Array | null = null;
let sharedRawOffBuf: Uint32Array | null = null;

export function compressRawInWasm(n: number, opts: DeflateOptions = {}): Uint8Array {
  const k = getWasmKernels();
  const btSteps = opts.btSteps ?? 384;
  const runSteps = opts.runSteps ?? 64;
  const numBasins = opts.basins ?? 2;
  const basinIters = opts.basinIters ?? 2;
  const multiBlockIters = opts.multiBlockIters ?? 2;
  const splitHintBytes = opts.splitHintBytes ?? [];

  if (sharedTokBuf === null || sharedTokBuf.length < n + 4) {
    sharedTokBuf = new Uint32Array(3700004);
    sharedRawOffBuf = new Uint32Array(3700004);
  }
  const tokensBuf = sharedTokBuf;
  const rawOffBuf = sharedRawOffBuf!;

  const rawView = k.u8.subarray(RAW_BASE, RAW_BASE + n);
  const choiceView = k.u32.subarray(CHOICE_BASE >> 2, (CHOICE_BASE >> 2) + n);

  // 1. Precompute Alias-Free 64K-Ring 256K-BT3 + Symmetric Run-Transition Pareto Matches ONCE!
  k.findAllMatches(n, btSteps, runSteps);

  let bestZlib: Uint8Array | null = null;
  let bestBlocks: LzBlockSlice[] | null = null;
  let bestTokensSnapshot: Uint32Array | null = null;
  let bestTokRawOffSnapshot: Uint32Array | null = null;
  let bestTokCount = 0;

  const blkLit = new Uint32Array(286);
  const blkDist = new Uint32Array(30);

  for (let basin = 0; basin < numBasins; basin++) {
    let parsed: ParsedTokens | null = null;

    if (basin === 0) {
      // Basin 0: Global Fixed-Huffman seed -> smooth Shannon -> Katajainen
      k.i32[BLOCK_STARTS_BASE >> 2] = 0;
      setFixedCostTable(k.i32, 0);
      for (let it = 0; it < basinIters; it++) {
        k.optimalParseBackward(n, 1);
        parsed = extractTokens(rawView, choiceView, n, tokensBuf, rawOffBuf);
        if (it < basinIters - 1) {
          if (it === 0) setEntropyCostTable(k.i32, 0, parsed.litFreq, parsed.distFreq, 0.35);
          else setExactHuffmanCostTable(k.i32, 0, parsed.litFreq, parsed.distFreq);
        }
      }
    } else if (basin === 1) {
      // Basin 1: Local-Block-Adapted Z_FILTERED / Raw-Byte Entropy Seed (~96 KB chunks)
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
        parsed = extractTokens(rawView, choiceView, n, tokensBuf, rawOffBuf);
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
    } else {
      // Basin 2 (for compact high-leverage 1-bpp images): RLE / close-stride prior
      k.i32[BLOCK_STARTS_BASE >> 2] = 0;
      blkLit.fill(0);
      for (let i = 0; i < n; i++) blkLit[rawView[i]]++;
      blkLit[257 + 28] = Math.max(8, Math.floor(n / 512));
      for (let lc = 0; lc < 28; lc++) blkLit[257 + lc] = Math.max(2, Math.floor(n / (256 * (lc + 2))));
      blkDist.fill(1);
      blkDist[0] = 4096;
      for (let d = 1; d < 30; d++) blkDist[d] += Math.max(2, Math.floor(1024 / (d + 1)));
      setEntropyCostTable(k.i32, 0, blkLit, blkDist, 0.5);

      for (let it = 0; it < basinIters; it++) {
        k.optimalParseBackward(n, 1);
        parsed = extractTokens(rawView, choiceView, n, tokensBuf, rawOffBuf);
        if (it < basinIters - 1) {
          setExactHuffmanCostTable(k.i32, 0, parsed.litFreq, parsed.distFreq);
        }
      }
    }

    const p = parsed!;
    const blocks = splitBlocksOptimal(rawView, p.tokens, p.tokRawOff, p.count, splitHintBytes);
    const candZlib = encodeZlibFromBlocks(rawView, p.tokens, p.count, blocks);

    if (bestZlib === null || candZlib.length < bestZlib.length) {
      bestZlib = candZlib;
      bestBlocks = blocks;
      bestTokCount = p.count;
      bestTokensSnapshot = p.tokens.slice(0, p.count);
      bestTokRawOffSnapshot = p.tokRawOff.slice(0, p.count + 1);
    }
  }

  // Joint Multi-Block Global-Window Exact-258 Re-Parsing + Block Boundary Re-Optimization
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
    const reparsed = extractTokens(rawView, choiceView, n, tokensBuf, rawOffBuf);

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
      const snapZlib = encodeZlibFromBlocks(rawView, reparsed.tokens, reparsed.count, snapped);
      if (snapZlib.length <= bestZlib!.length || round === 0) {
        if (snapZlib.length < bestZlib!.length) bestZlib = snapZlib;
        curBlocks = snapped;
        curCount = reparsed.count;
        curTokens = reparsed.tokens.slice(0, reparsed.count);
        curRawOff = reparsed.tokRawOff.slice(0, reparsed.count + 1);
      }
    }

    if (round === multiBlockIters - 1) {
      const reSplitBlocks = splitBlocksOptimal(rawView, reparsed.tokens, reparsed.tokRawOff, reparsed.count, splitHintBytes);
      const candZlib = encodeZlibFromBlocks(rawView, reparsed.tokens, reparsed.count, reSplitBlocks);
      if (candZlib.length < bestZlib!.length) {
        bestZlib = candZlib;
        curBlocks = reSplitBlocks;
        const F = curBlocks.length;
        if (F > 1) {
          for (let m = 0; m < F; m++) {
            const blk = curBlocks[m];
            k.i32[(BLOCK_STARTS_BASE >> 2) + m] = blk.rawStart;
            blkLit.fill(0);
            blkDist.fill(0);
            for (let t = blk.tokenStart; t < blk.tokenEnd; t++) {
              const tok = reparsed.tokens[t];
              const dist = tok >>> 16;
              if (dist === 0) blkLit[rawView[reparsed.tokRawOff[t]]]++;
              else {
                blkLit[257 + LEN_CODE[tok & 0xffff]]++;
                blkDist[DIST_CODE[dist]]++;
              }
            }
            setExactHuffmanCostTable(k.i32, m, blkLit, blkDist);
          }
          k.optimalParseBackward(n, F);
          const aligned = extractTokens(rawView, choiceView, n, tokensBuf, rawOffBuf);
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
            const finZlib = encodeZlibFromBlocks(rawView, aligned.tokens, aligned.count, finSnapped);
            if (finZlib.length < bestZlib!.length) {
              bestZlib = finZlib;
            }
          }
        }
      }
    }
  }

  return bestZlib!;
}
