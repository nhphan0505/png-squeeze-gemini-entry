import { chmodSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync, inflateSync } from 'node:zlib';

process.umask(0o022);

const PNG_SIG = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);

const CRC_TAB = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? (0xedb88320 ^ (c >>> 1)) >>> 0 : c >>> 1;
    }
    t[i] = c;
  }
  return t;
})();

function crc32(buf: Uint8Array, start: number, end: number): number {
  let c = 0xffffffff;
  for (let i = start; i < end; i++) {
    c = CRC_TAB[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = p >= a ? p - a : a - p;
  const pb = p >= b ? p - b : b - p;
  const pc = p >= c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

interface DecodedImage {
  width: number;
  height: number;
  rgba: Uint8Array;
}

function decodeInputPng(bytes: Uint8Array): DecodedImage {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = 8;
  let width = 0;
  let height = 0;
  let colourType = 6;
  const idatParts: Uint8Array[] = [];
  let plte: Uint8Array | null = null;
  let trns: Uint8Array | null = null;

  while (pos < bytes.length) {
    const len = dv.getUint32(pos);
    const t0 = bytes[pos + 4];
    const t1 = bytes[pos + 5];
    const t2 = bytes[pos + 6];
    const t3 = bytes[pos + 7];
    const data = bytes.subarray(pos + 8, pos + 8 + len);
    pos += 12 + len;

    if (t0 === 73 && t1 === 72 && t2 === 68 && t3 === 82) {
      const hdv = new DataView(data.buffer, data.byteOffset, 13);
      width = hdv.getUint32(0);
      height = hdv.getUint32(4);
      colourType = data[9];
    } else if (t0 === 80 && t1 === 76 && t2 === 84 && t3 === 69) {
      plte = data;
    } else if (t0 === 116 && t1 === 82 && t2 === 78 && t3 === 83) {
      trns = data;
    } else if (t0 === 73 && t1 === 68 && t2 === 65 && t3 === 84) {
      idatParts.push(data);
    } else if (t0 === 73 && t1 === 69 && t2 === 78 && t3 === 68) {
      break;
    }
  }

  const bpp = colourType === 6 ? 4 : colourType === 2 ? 3 : colourType === 4 ? 2 : 1;
  const stride = width * bpp;
  const idatBuf = idatParts.length === 1 ? idatParts[0] : Buffer.concat(idatParts);
  const raw = new Uint8Array(inflateSync(idatBuf));
  const samples = new Uint8Array(width * height * bpp);

  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    const srcOff = y * (stride + 1) + 1;
    const dstOff = y * stride;
    const prevOff = dstOff - stride;
    if (ft === 0) {
      samples.set(raw.subarray(srcOff, srcOff + stride), dstOff);
    } else if (ft === 1) {
      for (let i = 0; i < stride; i++) {
        samples[dstOff + i] = (raw[srcOff + i] + (i >= bpp ? samples[dstOff + i - bpp] : 0)) & 0xff;
      }
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) {
        samples[dstOff + i] = (raw[srcOff + i] + (y > 0 ? samples[prevOff + i] : 0)) & 0xff;
      }
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[dstOff + i - bpp] : 0;
        const b = y > 0 ? samples[prevOff + i] : 0;
        samples[dstOff + i] = (raw[srcOff + i] + ((a + b) >> 1)) & 0xff;
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[dstOff + i - bpp] : 0;
        const b = y > 0 ? samples[prevOff + i] : 0;
        const c = y > 0 && i >= bpp ? samples[prevOff + i - bpp] : 0;
        samples[dstOff + i] = (raw[srcOff + i] + paeth(a, b, c)) & 0xff;
      }
    }
  }

  if (colourType === 6) {
    return { width, height, rgba: samples };
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 2) {
    const key = trns ? (trns[1] << 16) | (trns[3] << 8) | trns[5] : -1;
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      const r = samples[s], g = samples[s + 1], b = samples[s + 2];
      rgba[d] = r; rgba[d + 1] = g; rgba[d + 2] = b;
      rgba[d + 3] = ((r << 16) | (g << 8) | b) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns ? trns[1] : -1;
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = g; rgba[d + 1] = g; rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      const g = samples[s];
      rgba[d] = g; rgba[d + 1] = g; rgba[d + 2] = g;
      rgba[d + 3] = samples[s + 1];
    }
  } else if (plte) {
    const entries = plte.length / 3;
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const idx = samples[i];
      rgba[d] = plte[idx * 3];
      rgba[d + 1] = plte[idx * 3 + 1];
      rgba[d + 2] = plte[idx * 3 + 2];
      rgba[d + 3] = trns && idx < trns.length ? trns[idx] : 255;
    }
  }
  return { width, height, rgba };
}

function encodePngChunks(width: number, height: number, colourType: number, plte: Uint8Array | null, trns: Uint8Array | null, idat: Uint8Array): Uint8Array {
  const ihdr = new Uint8Array(13);
  const ihdv = new DataView(ihdr.buffer);
  ihdv.setUint32(0, width);
  ihdv.setUint32(4, height);
  ihdr[8] = 8;
  ihdr[9] = colourType;

  const chunks: Array<[string, Uint8Array]> = [['IHDR', ihdr]];
  if (plte) chunks.push(['PLTE', plte]);
  if (trns) chunks.push(['tRNS', trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);

  let total = 8;
  for (const [, d] of chunks) total += 12 + d.length;
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  out.set(PNG_SIG, 0);
  let pos = 8;
  for (const [type, d] of chunks) {
    dv.setUint32(pos, d.length);
    out[pos + 4] = type.charCodeAt(0);
    out[pos + 5] = type.charCodeAt(1);
    out[pos + 6] = type.charCodeAt(2);
    out[pos + 7] = type.charCodeAt(3);
    out.set(d, pos + 8);
    dv.setUint32(pos + 8 + d.length, crc32(out, pos + 4, pos + 8 + d.length));
    pos += 12 + d.length;
  }
  return out;
}

function compressInitial(width: number, height: number, rgba: Uint8Array): Uint8Array {
  const n = width * height;
  let allOpaque = true;
  let allGrey = true;
  for (let i = 0; i < rgba.length; i += 4) {
    if (rgba[i + 3] !== 255) allOpaque = false;
    if (rgba[i] !== rgba[i + 1] || rgba[i] !== rgba[i + 2]) allGrey = false;
  }

  let ct = allGrey ? (allOpaque ? 0 : 4) : (allOpaque ? 2 : 6);
  const bpp = ct === 0 ? 1 : ct === 4 ? 2 : ct === 2 ? 3 : 4;
  const samples = new Uint8Array(n * bpp);
  for (let i = 0, s = 0, d = 0; i < n; i++, s += 4, d += bpp) {
    if (ct === 0) samples[d] = rgba[s];
    else if (ct === 4) { samples[d] = rgba[s]; samples[d + 1] = rgba[s + 3]; }
    else if (ct === 2) { samples[d] = rgba[s]; samples[d + 1] = rgba[s + 1]; samples[d + 2] = rgba[s + 2]; }
    else { samples[d] = rgba[s]; samples[d + 1] = rgba[s + 1]; samples[d + 2] = rgba[s + 2]; samples[d + 3] = rgba[s + 3]; }
  }

  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 0;
    raw.set(samples.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1);
  }
  const idat = new Uint8Array(deflateSync(raw, { level: 9, memLevel: 9 }));
  return encodePngChunks(width, height, ct, null, null, idat);
}

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(inputDir).sort()) {
  const srcBytes = new Uint8Array(readFileSync(join(inputDir, id, 'image.png')));
  const { width, height, rgba } = decodeInputPng(srcBytes);
  const outBytes = compressInitial(width, height, rgba);
  const instOutDir = join(outputDir, id);
  mkdirSync(instOutDir, { recursive: true, mode: 0o755 });
  chmodSync(instOutDir, 0o755);
  const outFile = join(instOutDir, 'image.png');
  writeFileSync(outFile, outBytes, { mode: 0o644 });
  chmodSync(outFile, 0o644);
}
