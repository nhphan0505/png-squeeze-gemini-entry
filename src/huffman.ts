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

/**
 * Exact Length-Limited Canonical Huffman via Package-Merge (Katajainen / Larmore-Hirschberg).
 * Guarantees optimal bit lengths <= maxBits for arbitrary symbol frequencies.
 */
export function buildCodeLengths(freqs: Uint32Array, numSyms: number, maxBits: number): Uint8Array {
  const lengths = new Uint8Array(numSyms);
  const activeSyms: number[] = [];
  for (let i = 0; i < numSyms; i++) {
    if (freqs[i] > 0) activeSyms.push(i);
  }
  const m = activeSyms.length;
  if (m === 0) return lengths;
  if (m === 1) {
    lengths[activeSyms[0]] = 1;
    return lengths;
  }

  activeSyms.sort((a, b) => freqs[a] - freqs[b] || a - b);
  const sortedWeights = new Float64Array(m);
  for (let i = 0; i < m; i++) sortedWeights[i] = freqs[activeSyms[i]];

  const effectiveMaxBits = maxBits;
  if ((1 << effectiveMaxBits) < m) {
    throw new Error(`Too many symbols ${m} for maxBits ${effectiveMaxBits}`);
  }

  // Package-Merge across effectiveMaxBits levels:
  // At level d (0 .. maxBits-1), items are either a leaf i (0..m-1) or a merged pair of two items from level d-1.
  // Store for each level the weights and whether item k is a package (true -> took 2 items from previous level).
  const levelIsPkg: Uint8Array[] = new Array(effectiveMaxBits);
  let prevWeights = sortedWeights;

  for (let d = 0; d < effectiveMaxBits; d++) {
    if (d === 0) {
      levelIsPkg[0] = new Uint8Array(m); // all leaves (0)
      continue;
    }
    const numPairs = prevWeights.length >> 1;
    const total = m + numPairs;
    const curWeights = new Float64Array(total);
    const curIsPkg = new Uint8Array(total);
    let li = 0;
    let pi = 0;
    let out = 0;
    while (li < m && pi < numPairs) {
      const lw = sortedWeights[li];
      const pw = prevWeights[pi * 2] + prevWeights[pi * 2 + 1];
      // Tie-break leaves before packages for shallower trees
      if (lw <= pw) {
        curWeights[out] = lw;
        curIsPkg[out] = 0;
        li++;
      } else {
        curWeights[out] = pw;
        curIsPkg[out] = 1;
        pi++;
      }
      out++;
    }
    while (li < m) {
      curWeights[out] = sortedWeights[li++];
      curIsPkg[out] = 0;
      out++;
    }
    while (pi < numPairs) {
      curWeights[out] = prevWeights[pi * 2] + prevWeights[pi * 2 + 1];
      curIsPkg[out] = 1;
      pi++;
      out++;
    }
    levelIsPkg[d] = curIsPkg;
    prevWeights = curWeights;
  }

  // Take 2*(m - 1) smallest items at the top level and trace down to count leaf occurrences
  let take = 2 * (m - 1);
  const leafCounts = new Uint8Array(m);
  for (let d = effectiveMaxBits - 1; d >= 0; d--) {
    const isPkg = levelIsPkg[d];
    let pkgTaken = 0;
    let leafTaken = 0;
    for (let k = 0; k < take; k++) {
      if (isPkg[k] === 1) pkgTaken++;
      else leafTaken++;
    }
    for (let j = 0; j < leafTaken; j++) leafCounts[j]++;
    take = pkgTaken * 2;
  }

  for (let j = 0; j < m; j++) {
    lengths[activeSyms[j]] = leafCounts[j];
  }
  return lengths;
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

const RLE_VARIANTS: ReadonlyArray<[number, number]> = [
  [3, 3],
  [4, 3],
  [999, 3],
  [3, 4],
];

function encodePrecodeOptimalDp(combined: Uint8Array, seedPreLengths: Uint8Array): PrecodeStream {
  const n = combined.length;
  const symCost = new Float64Array(19);
  for (let s = 0; s < 19; s++) {
    symCost[s] = seedPreLengths[s] > 0 ? seedPreLengths[s] : 6.5;
  }

  const runEnds = new Int32Array(n);
  for (let i = n - 1; i >= 0; i--) {
    runEnds[i] = i + 1 < n && combined[i + 1] === combined[i] ? runEnds[i + 1] : i + 1;
  }

  const dp = new Float64Array(n + 1);
  const choiceSym = new Uint8Array(n);
  const choiceStep = new Uint8Array(n);
  const choiceExtra = new Uint8Array(n);

  for (let i = n - 1; i >= 0; i--) {
    const v = combined[i];
    const rem = runEnds[i] - i;

    let best = symCost[v] + dp[i + 1];
    let bSym = v;
    let bStep = 1;
    let bExtra = 0;

    if (v === 0) {
      const max17 = rem < 10 ? rem : 10;
      const c17 = symCost[17] + 3;
      for (let step = 3; step <= max17; step++) {
        const cand = c17 + dp[i + step];
        if (cand < best) {
          best = cand;
          bSym = 17;
          bStep = step;
          bExtra = step - 3;
        }
      }
      const max18 = rem < 138 ? rem : 138;
      const c18 = symCost[18] + 7;
      for (let step = 11; step <= max18; step++) {
        const cand = c18 + dp[i + step];
        if (cand < best) {
          best = cand;
          bSym = 18;
          bStep = step;
          bExtra = step - 11;
        }
      }
    } else if (i > 0 && combined[i - 1] === v && rem >= 3) {
      const max16 = rem < 6 ? rem : 6;
      const c16 = symCost[16] + 2;
      for (let step = 3; step <= max16; step++) {
        const cand = c16 + dp[i + step];
        if (cand < best) {
          best = cand;
          bSym = 16;
          bStep = step;
          bExtra = step - 3;
        }
      }
    }

    dp[i] = best;
    choiceSym[i] = bSym;
    choiceStep[i] = bStep;
    choiceExtra[i] = bExtra;
  }

  const syms = new Uint8Array(n);
  const extra = new Uint8Array(n);
  const freqs = new Uint32Array(19);
  let count = 0;
  let pos = 0;
  while (pos < n) {
    const s = choiceSym[pos];
    syms[count] = s;
    extra[count] = choiceExtra[pos];
    freqs[s]++;
    count++;
    pos += choiceStep[pos];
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
    for (let dpIter = 0; dpIter < 2; dpIter++) {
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

  // Test shallower maxBits caps (trims PRECODE_ORDER tail 13/14/15 and boosts RLE symbol 16 repeats)
  for (const cap of [14, 13, 12, 11]) {
    if ((1 << cap) < activeLit || (activeDist >= 2 && (1 << cap) < activeDist)) break;
    const cand = buildDynamicBlockSpecForCaps(litFreq, distFreq, cap, cap, true);
    if (cand.totalBits < best.totalBits) {
      best = cand;
    }
  }
  return best;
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

    const dynBits = buildDynamicBlockSpec(litFreq, distFreq, true).totalBits;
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
