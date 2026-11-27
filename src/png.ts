import { inflateSync } from 'node:zlib';

export const PNG_SIGNATURE = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? (0xedb88320 ^ (c >>> 1)) >>> 0 : c >>> 1;
    }
    t[n] = c;
  }
  return t;
})();

export function crc32(bytes: Uint8Array, start = 0, end = bytes.length): number {
  let c = 0xffffffff;
  for (let i = start; i < end; i++) {
    c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

export function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  const len = bytes.length;
  let i = 0;
  while (i < len) {
    const end = i + 5552 < len ? i + 5552 : len;
    while (i < end) {
      a += bytes[i++];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return (((b << 16) >>> 0) | a) >>> 0;
}

export function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = p >= a ? p - a : a - p;
  const pb = p >= b ? p - b : b - p;
  const pc = p >= c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

export interface DecodedPng {
  width: number;
  height: number;
  rgba: Uint8Array;
}

export function decodePng(bytes: Uint8Array): DecodedPng {
  if (bytes.length < 8) throw new Error('PNG too short');
  for (let i = 0; i < 8; i++) {
    if (bytes[i] !== PNG_SIGNATURE[i]) throw new Error('Bad PNG signature');
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let width = 0;
  let height = 0;
  let depth = 0;
  let colourType = -1;
  let plte: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idat: Uint8Array[] = [];
  let ended = false;

  while (at < bytes.length) {
    if (ended) throw new Error('Trailing bytes after IEND');
    if (at + 12 > bytes.length) throw new Error('Truncated chunk');
    const len = dv.getUint32(at);
    if (len > 0x7fffffff || at + 12 + len > bytes.length) throw new Error('Chunk length overflow');
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    if (crc32(bytes, at + 4, at + 8 + len) !== dv.getUint32(at + 8 + len)) {
      throw new Error(`CRC mismatch in ${type}`);
    }
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;

    if (type === 'IHDR') {
      const hdv = new DataView(data.buffer, data.byteOffset, 13);
      width = hdv.getUint32(0);
      height = hdv.getUint32(4);
      depth = data[8];
      colourType = data[9];
      if (depth !== 8 || data[10] !== 0 || data[11] !== 0 || data[12] !== 0) {
        throw new Error('Unsupported IHDR parameters');
      }
    } else if (type === 'PLTE') {
      plte = data;
    } else if (type === 'tRNS') {
      trns = data;
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      ended = true;
    } else {
      throw new Error(`Disallowed chunk ${type}`);
    }
  }

  if (!ended || idat.length === 0) throw new Error('Missing IDAT or IEND');
  const bpp = colourType === 6 ? 4 : colourType === 2 ? 3 : colourType === 4 ? 2 : 1;
  const stride = width * bpp;
  const expected = height * (stride + 1);
  const raw = new Uint8Array(inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat)));
  if (raw.length !== expected) throw new Error(`Inflated size ${raw.length} !== ${expected}`);

  const samples = new Uint8Array(width * height * bpp);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) throw new Error(`Bad filter ${ft}`);
    const src = y * (stride + 1) + 1;
    const dst = y * stride;
    const prev = dst - stride;
    if (ft === 0) {
      samples.set(raw.subarray(src, src + stride), dst);
    } else if (ft === 1) {
      for (let i = 0; i < stride; i++) {
        samples[dst + i] = (raw[src + i] + (i >= bpp ? samples[dst + i - bpp] : 0)) & 0xff;
      }
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) {
        samples[dst + i] = (raw[src + i] + (y > 0 ? samples[prev + i] : 0)) & 0xff;
      }
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[dst + i - bpp] : 0;
        const b = y > 0 ? samples[prev + i] : 0;
        samples[dst + i] = (raw[src + i] + ((a + b) >> 1)) & 0xff;
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[dst + i - bpp] : 0;
        const b = y > 0 ? samples[prev + i] : 0;
        const c = y > 0 && i >= bpp ? samples[prev + i - bpp] : 0;
        samples[dst + i] = (raw[src + i] + paeth(a, b, c)) & 0xff;
      }
    }
  }

  const n = width * height;
  if (colourType === 6) {
    return { width, height, rgba: samples };
  }
  const rgba = new Uint8Array(n * 4);
  if (colourType === 2) {
    const key = trns !== null ? (trns[1] << 16) | (trns[3] << 8) | trns[5] : -1;
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      const r = samples[s], g = samples[s + 1], b = samples[s + 2];
      rgba[d] = r;
      rgba[d + 1] = g;
      rgba[d + 2] = b;
      rgba[d + 3] = ((r << 16) | (g << 8) | b) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns !== null ? trns[1] : -1;
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = g;
      rgba[d + 1] = g;
      rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      const g = samples[s];
      rgba[d] = g;
      rgba[d + 1] = g;
      rgba[d + 2] = g;
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    if (!plte) throw new Error('Missing PLTE');
    const entries = plte.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = plte[e * 3];
      lut[e * 4 + 1] = plte[e * 3 + 1];
      lut[e * 4 + 2] = plte[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      if (e >= entries) throw new Error('Palette index out of bounds');
      rgba[d] = lut[e * 4];
      rgba[d + 1] = lut[e * 4 + 1];
      rgba[d + 2] = lut[e * 4 + 2];
      rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { width, height, rgba };
}

export interface ColourForm {
  name: string;
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
  chunkOverhead: number;
}

export function buildPngFile(
  width: number,
  height: number,
  form: ColourForm,
  idatStream: Uint8Array,
): Uint8Array {
  const ihdr = new Uint8Array(13);
  const ihdv = new DataView(ihdr.buffer);
  ihdv.setUint32(0, width);
  ihdv.setUint32(4, height);
  ihdr[8] = 8;
  ihdr[9] = form.colourType;

  const chunks: Array<[string, Uint8Array]> = [['IHDR', ihdr]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idatStream]);
  chunks.push(['IEND', new Uint8Array(0)]);

  let total = 8;
  for (const [, data] of chunks) total += 12 + data.length;
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  out.set(PNG_SIGNATURE, 0);
  let at = 8;
  for (const [type, data] of chunks) {
    dv.setUint32(at, data.length);
    out[at + 4] = type.charCodeAt(0);
    out[at + 5] = type.charCodeAt(1);
    out[at + 6] = type.charCodeAt(2);
    out[at + 7] = type.charCodeAt(3);
    out.set(data, at + 8);
    dv.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

export function verifyLosslessPng(pngBytes: Uint8Array, expectedWidth: number, expectedHeight: number, expectedRgba: Uint8Array): boolean {
  try {
    const dec = decodePng(pngBytes);
    if (dec.width !== expectedWidth || dec.height !== expectedHeight) return false;
    const a = dec.rgba;
    if (a.length !== expectedRgba.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (a[i] !== expectedRgba[i]) return false;
    }
    return true;
  } catch {
    return false;
  }
}

interface PaletteColour {
  r: number;
  g: number;
  b: number;
  a: number;
  key: number;
  count: number;
  origIdx: number;
}

function findTransparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let i = 0; i < rgba.length; i += 4) {
    const a = rgba[i + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[i] : (rgba[i] << 16) | (rgba[i + 1] << 8) | rgba[i + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let i = 0; i < rgba.length; i += 4) {
    if (rgba[i + 3] !== 255) continue;
    const v = grey ? rgba[i] : (rgba[i] << 16) | (rgba[i + 1] << 8) | rgba[i + 2];
    if (v === key) return null;
  }
  return key;
}

function makePaletteForm(
  name: string,
  u32: Uint32Array,
  ordered: PaletteColour[],
): ColourForm {
  const map = new Map<number, number>();
  const plte = new Uint8Array(ordered.length * 3);
  let lastTrans = -1;
  for (let i = 0; i < ordered.length; i++) {
    const c = ordered[i];
    map.set(c.key, i);
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) lastTrans = i;
  }
  let trns: Uint8Array | null = null;
  if (lastTrans >= 0) {
    trns = new Uint8Array(lastTrans + 1);
    for (let i = 0; i <= lastTrans; i++) trns[i] = ordered[i].a;
  }
  const indices = new Uint8Array(u32.length);
  for (let i = 0; i < u32.length; i++) {
    indices[i] = map.get(u32[i])!;
  }
  const chunkOverhead = 8 + 25 + (12 + plte.length) + (trns ? 12 + trns.length : 0) + 12 + 12;
  return {
    name,
    colourType: 3,
    bpp: 1,
    samples: indices,
    plte,
    trns,
    chunkOverhead,
  };
}

export function extractCandidateForms(width: number, height: number, rgba: Uint8Array): ColourForm[] {
  const n = width * height;
  const aligned = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  const u32 = new Uint32Array(aligned.buffer, aligned.byteOffset, n);

  let opaque = true;
  let grey = true;
  const colourMap = new Map<number, number>();
  let tooMany = false;

  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!tooMany) {
      const k = u32[i];
      const cur = colourMap.get(k);
      if (cur === undefined) {
        if (colourMap.size === 256) tooMany = true;
        else colourMap.set(k, 1);
      } else {
        colourMap.set(k, cur + 1);
      }
    }
  }

  const forms: ColourForm[] = [];

  if (!tooMany && colourMap.size >= 1 && (!grey || colourMap.size <= 24)) {
    const colours: PaletteColour[] = [];
    const keyToOrig = new Map<number, number>();
    let idx = 0;
    for (const [k, count] of colourMap.entries()) {
      const b = new Uint8Array(Uint32Array.of(k).buffer);
      keyToOrig.set(k, idx);
      colours.push({ r: b[0], g: b[1], b: b[2], a: b[3], key: k, count, origIdx: idx });
      idx++;
    }

    const trans = colours.filter((c) => c.a !== 255).sort((x, y) => x.a - y.a || y.count - x.count || x.key - y.key);
    const opq = colours.filter((c) => c.a === 255);

    // 1. Frequency order (transparent entries first so tRNS is minimal, then most frequent opaque first!)
    const opqByCount = [...opq].sort((x, y) => y.count - x.count || x.key - y.key);
    const byCount = [...trans, ...opqByCount];
    forms.push(makePaletteForm('pal-count', u32, byCount));

    // 2. Spatial-Adjacency 2-opt TSP order (minimizes circular Z_256 delta log-distance across pixel edges while keeping tRNS minimal!)
    if (opq.length >= 3) {
      const m = colours.length;
      const W = new Float64Array(m * m);
      for (let y = 0; y < height; y++) {
        const rowOff = y * width;
        for (let x = 0; x < width; x++) {
          const a = keyToOrig.get(u32[rowOff + x])!;
          if (x > 0) {
            const b = keyToOrig.get(u32[rowOff + x - 1])!;
            if (a !== b) {
              W[a * m + b]++;
              W[b * m + a]++;
            }
          }
          if (y > 0) {
            const b = keyToOrig.get(u32[rowOff - width + x])!;
            if (a !== b) {
              W[a * m + b]++;
              W[b * m + a]++;
            }
          }
        }
      }

      const used = new Uint8Array(opq.length);
      const tspOpq: PaletteColour[] = [];
      let startIdx = 0; // opqByCount[0] is already most frequent
      used[startIdx] = 1;
      tspOpq.push(opqByCount[startIdx]);
      while (tspOpq.length < opqByCount.length) {
        const lastOrig = tspOpq[tspOpq.length - 1].origIdx;
        let pick = -1;
        let bestW = -1;
        for (let j = 0; j < opqByCount.length; j++) {
          if (used[j]) continue;
          const w = W[lastOrig * m + opqByCount[j].origIdx];
          if (w > bestW) {
            bestW = w;
            pick = j;
          }
        }
        used[pick] = 1;
        tspOpq.push(opqByCount[pick]);
      }

      const fullPerm = [...trans, ...tspOpq];
      const tLen = trans.length;
      const fLen = fullPerm.length;
      const posOfOrig = new Int32Array(m);
      const costFull = (): number => {
        for (let i = 0; i < fLen; i++) posOfOrig[fullPerm[i].origIdx] = i;
        let c = 0;
        for (let a = 0; a < m; a++) {
          for (let b = a + 1; b < m; b++) {
            const w = W[a * m + b];
            if (w > 0) {
              const d = Math.abs(posOfOrig[a] - posOfOrig[b]);
              const cyc = d < 256 - d ? d : 256 - d;
              c += w * Math.log2(1 + cyc);
            }
          }
        }
        return c;
      };

      let curCost = costFull();
      for (let pass = 0; pass < 16; pass++) {
        let improved = false;
        for (let i = Math.max(1, tLen); i < fLen; i++) {
          for (let j = i + 1; j < fLen; j++) {
            const tmp = fullPerm[i];
            fullPerm[i] = fullPerm[j];
            fullPerm[j] = tmp;
            const nc = costFull();
            if (nc < curCost - 1e-6) {
              curCost = nc;
              improved = true;
            } else {
              fullPerm[j] = fullPerm[i];
              fullPerm[i] = tmp;
            }
          }
        }
        if (!improved) break;
      }

      let diff = false;
      for (let i = 0; i < fLen; i++) {
        if (fullPerm[i].key !== byCount[i].key) {
          diff = true;
          break;
        }
      }
      if (diff) {
        forms.push(makePaletteForm('pal-tsp', u32, fullPerm));
      }
    }

    if (!grey) return forms;
  }

  const tKey = opaque ? null : findTransparentKey(rgba, grey);
  let ct: number;
  let trns: Uint8Array | null = null;
  if (grey) {
    ct = opaque || tKey !== null ? 0 : 4;
    if (tKey !== null) trns = new Uint8Array([0, tKey & 0xff]);
  } else {
    ct = opaque || tKey !== null ? 2 : 6;
    if (tKey !== null) {
      trns = new Uint8Array([0, (tKey >>> 16) & 0xff, 0, (tKey >>> 8) & 0xff, 0, tKey & 0xff]);
    }
  }
  const bpp = ct === 0 ? 1 : ct === 4 ? 2 : ct === 2 ? 3 : 4;
  const samples = new Uint8Array(n * bpp);
  if (ct === 6) {
    samples.set(rgba);
  } else if (ct === 0) {
    for (let i = 0, s = 0; i < n; i++, s += 4) samples[i] = rgba[s];
  } else if (ct === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 4, d += 2) {
      samples[d] = rgba[s];
      samples[d + 1] = rgba[s + 3];
    }
  } else {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 4, d += 3) {
      samples[d] = rgba[s];
      samples[d + 1] = rgba[s + 1];
      samples[d + 2] = rgba[s + 2];
    }
  }
  const chunkOverhead = 8 + 25 + (trns ? 12 + trns.length : 0) + 12 + 12;
  // Put native grey/channel form first when grey (PLTE costs up to 780 bytes)
  forms.unshift({
    name: `ct${ct}`,
    colourType: ct,
    bpp,
    samples,
    plte: null,
    trns,
    chunkOverhead,
  });
  return forms;
}
