import { DIST_CODE, LEN_BASE, LEN_CODE, LEN_EXTRA } from './huffman.ts';

// WASM Linear Memory Map (1640 pages = 107,479,040 bytes = ~102.5 MiB)
export const WASM_PAGES = 1640;
export const SAMPLES_BASE = 0x0000000;        // 3.8 MB: raw samples
export const FILT_BASE = 0x03a0000;           // 18.5 MB: 5 * height * rowLen pre-filtered rows
export const RAW_BASE = 0x1520000;            // 3.8 MB: active filtered stream + 512 zero guard bytes
export const HEAD3_BASE = 0x18c0000;          // 1.0 MB: 262,144 * i32 (Unified 18-bit BT3 roots for len 3..258!)
export const BT_LEFT_BASE = 0x19c0000;        // 128 KB: 32,768 * i32
export const BT_RIGHT_BASE = 0x19e0000;       // 128 KB: 32,768 * i32
export const HEAD_RUN_BASE = 0x1a00000;       // 128 KB: 32,768 * i32 (Run+Transition hash heads!)

// Static LUTs + Cost tables in 0x1a20000 .. 0x1a3ffff
export const DIST_LUT_BASE = 0x1a20000;       // 32,769 bytes
export const LEN_CODE_LUT_BASE = 0x1a28100;   // 260 bytes
export const LEN_END_LUT_BASE = 0x1a28220;    // 32 * i32
export const LEN_BASE_LUT_BASE = 0x1a282a0;   // 32 * i32
export const BLOCK_STARTS_BASE = 0x1a28320;   // 128 * i32
export const LEN_ST_OFF_LUT_BASE = 0x1a28600; // 32 * i32
export const FILTER_PLAN_BASE = 0x1a28700;    // 4096 bytes
export const COST_TABLES_BASE = 0x1a2a000;    // 64 blocks * 1280 bytes = 81,920 bytes (ends 0x1a3e000)

export const CHAIN_RUN_BASE = 0x1a40000;      // 128 KB: 32,768 * i32 (Run+Transition hash chains!)
export const ST_RING_BASE = 0x1a60000;        // 12 KB: 6 levels * 512 * i32 Sparse Table RMQ
export const SCRATCH_PAIRS_BASE = 0x1a64000;  // 512 * i32 (BT3 candidates)
export const SCRATCH_RUN_BASE = 0x1a64800;    // 512 * i32 (Run-hash candidates for run-start merge)

export const CHOICE_BASE = 0x1a70000;         // 3,700,000 * u32 (~14.8 MB)
export const MATCH_OFF_BASE = 0x2890000;      // 3,700,001 * u32 (~14.8 MB)
export const MATCH_PAIRS_BASE = 0x36b0000;    // 12,450,000 * u32 (~49.8 MB)
export const MAX_MATCH_PAIRS = 12449500;

const I32 = 0x7f;
const I64 = 0x7e;
const VOID = 0x40;

function uleb(n: number): number[] {
  const out: number[] = [];
  let v = n >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
}

function sleb(n: number): number[] {
  const out: number[] = [];
  let v = n | 0;
  let more = true;
  while (more) {
    let b = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) {
      more = false;
    } else {
      b |= 0x80;
    }
    out.push(b);
  }
  return out;
}

function section(id: number, body: number[]): number[] {
  return [id, ...uleb(body.length), ...body];
}

function strBytes(s: string): number[] {
  const b: number[] = [];
  for (let i = 0; i < s.length; i++) b.push(s.charCodeAt(i));
  return [...uleb(b.length), ...b];
}

const OP = {
  block: (bt = VOID) => [0x02, bt],
  loop: (bt = VOID) => [0x03, bt],
  if_: (bt = VOID) => [0x04, bt],
  else_: [0x05],
  end: [0x0b],
  br: (d: number) => [0x0c, ...uleb(d)],
  br_if: (d: number) => [0x0d, ...uleb(d)],
  ret: [0x0f],
  call: (f: number) => [0x10, ...uleb(f)],
  select: [0x1b],

  get: (l: number) => [0x20, ...uleb(l)],
  set: (l: number) => [0x21, ...uleb(l)],
  tee: (l: number) => [0x22, ...uleb(l)],

  i32_load: (off = 0, align = 2) => [0x28, ...uleb(align), ...uleb(off)],
  i64_load: (off = 0, align = 3) => [0x29, ...uleb(align), ...uleb(off)],
  i32_load8_u: (off = 0) => [0x2d, 0x00, ...uleb(off)],
  i32_load16_u: (off = 0, align = 0) => [0x2f, ...uleb(align), ...uleb(off)],

  i32_store: (off = 0, align = 2) => [0x36, ...uleb(align), ...uleb(off)],
  i32_store8: (off = 0) => [0x3a, 0x00, ...uleb(off)],

  i32_const: (v: number) => [0x41, ...sleb(v)],

  i32_eqz: [0x45],
  i32_eq: [0x46],
  i32_lt_s: [0x48],
  i32_lt_u: [0x49],
  i32_gt_s: [0x4a],
  i32_le_s: [0x4c],
  i32_ge_s: [0x4e],

  i64_eqz: [0x50],

  i32_clz: [0x67],
  i32_add: [0x6a],
  i32_sub: [0x6b],
  i32_mul: [0x6c],
  i32_and: [0x71],
  i32_or: [0x72],
  i32_xor: [0x73],
  i32_shl: [0x74],
  i32_shr_u: [0x76],

  i64_ctz: [0x7a],
  i64_xor: [0x85],

  i32_wrap_i64: [0xa7],

  mem_copy: [0xfc, 0x0a, 0x00, 0x00],
  mem_fill: [0xfc, 0x0b, 0x00],
};

function encodeFuncBody(locals: Array<[number, number]>, code: number[]): number[] {
  const locBytes: number[] = [...uleb(locals.length)];
  for (const [cnt, t] of locals) {
    locBytes.push(...uleb(cnt), t);
  }
  const full = [...locBytes, ...code, 0x0b];
  return [...uleb(full.length), ...full];
}

function buildWasmBytes(): Uint8Array {
  // Function 0: matchLen(p: i32, q: i32, len: i32, maxLen: i32) -> i32
  const fnMatchLen = encodeFuncBody([[1, I64]], [
    ...OP.block(VOID),
      ...OP.loop(VOID),
        ...OP.get(2), ...OP.get(3), ...OP.i32_ge_s,
        ...OP.if_(VOID), ...OP.get(3), ...OP.ret, ...OP.end,

        ...OP.get(0), ...OP.get(2), ...OP.i32_add, ...OP.i64_load(0, 0),
        ...OP.get(1), ...OP.get(2), ...OP.i32_add, ...OP.i64_load(0, 0),
        ...OP.i64_xor, ...OP.tee(4), ...OP.i64_eqz,
        ...OP.if_(VOID),
          ...OP.get(2), ...OP.i32_const(8), ...OP.i32_add, ...OP.set(2),
          ...OP.br(1),
        ...OP.end,

        ...OP.get(2),
        ...OP.get(4), ...OP.i64_ctz, ...OP.i32_wrap_i64, ...OP.i32_const(3), ...OP.i32_shr_u,
        ...OP.i32_add, ...OP.tee(2),
        ...OP.get(3), ...OP.i32_gt_s,
        ...OP.if_(VOID), ...OP.get(3), ...OP.ret, ...OP.end,
        ...OP.get(2), ...OP.ret,
      ...OP.end,
    ...OP.end,
    ...OP.get(3),
  ]);

  // Function 1: precomputeFilters(width: i32, height: i32, bpp: i32) -> void
  const fnPrecomputeFilters = encodeFuncBody([[17, I32]], [
    ...OP.get(0), ...OP.get(2), ...OP.i32_mul, ...OP.tee(3),
    ...OP.i32_const(1), ...OP.i32_add, ...OP.tee(4),
    ...OP.get(1), ...OP.i32_mul, ...OP.set(5),

    ...OP.i32_const(0), ...OP.set(6),
    ...OP.block(VOID),
      ...OP.loop(VOID),
        ...OP.get(6), ...OP.get(1), ...OP.i32_ge_s, ...OP.br_if(1),

        ...OP.i32_const(SAMPLES_BASE), ...OP.get(6), ...OP.get(3), ...OP.i32_mul, ...OP.i32_add, ...OP.tee(8),
        ...OP.get(3), ...OP.i32_sub, ...OP.set(9),

        ...OP.i32_const(FILT_BASE), ...OP.get(6), ...OP.get(4), ...OP.i32_mul, ...OP.i32_add, ...OP.set(10),

        ...OP.get(10), ...OP.i32_const(0), ...OP.i32_store8(0),
        ...OP.get(10), ...OP.get(5), ...OP.i32_add, ...OP.i32_const(1), ...OP.i32_store8(0),
        ...OP.get(10), ...OP.get(5), ...OP.i32_const(2), ...OP.i32_mul, ...OP.i32_add, ...OP.i32_const(2), ...OP.i32_store8(0),
        ...OP.get(10), ...OP.get(5), ...OP.i32_const(3), ...OP.i32_mul, ...OP.i32_add, ...OP.i32_const(3), ...OP.i32_store8(0),
        ...OP.get(10), ...OP.get(5), ...OP.i32_const(4), ...OP.i32_mul, ...OP.i32_add, ...OP.i32_const(4), ...OP.i32_store8(0),

        ...OP.get(10), ...OP.i32_const(1), ...OP.i32_add,
        ...OP.get(8),
        ...OP.get(3),
        ...OP.mem_copy,

        ...OP.i32_const(0), ...OP.set(7),
        ...OP.block(VOID),
          ...OP.loop(VOID),
            ...OP.get(7), ...OP.get(3), ...OP.i32_ge_s, ...OP.br_if(1),

            ...OP.get(8), ...OP.get(7), ...OP.i32_add, ...OP.i32_load8_u(0), ...OP.set(18),

            ...OP.get(7), ...OP.get(2), ...OP.i32_ge_s,
            ...OP.if_(I32),
              ...OP.get(8), ...OP.get(7), ...OP.i32_add, ...OP.get(2), ...OP.i32_sub, ...OP.i32_load8_u(0),
            ...OP.else_,
              ...OP.i32_const(0),
            ...OP.end,
            ...OP.set(11),

            ...OP.get(6), ...OP.i32_const(0), ...OP.i32_gt_s,
            ...OP.if_(I32),
              ...OP.get(9), ...OP.get(7), ...OP.i32_add, ...OP.i32_load8_u(0),
            ...OP.else_,
              ...OP.i32_const(0),
            ...OP.end,
            ...OP.set(12),

            ...OP.get(6), ...OP.i32_const(0), ...OP.i32_gt_s,
            ...OP.get(7), ...OP.get(2), ...OP.i32_ge_s,
            ...OP.i32_and,
            ...OP.if_(I32),
              ...OP.get(9), ...OP.get(7), ...OP.i32_add, ...OP.get(2), ...OP.i32_sub, ...OP.i32_load8_u(0),
            ...OP.else_,
              ...OP.i32_const(0),
            ...OP.end,
            ...OP.set(13),

            ...OP.get(10), ...OP.get(5), ...OP.i32_add, ...OP.get(7), ...OP.i32_add,
            ...OP.get(18), ...OP.get(11), ...OP.i32_sub,
            ...OP.i32_store8(1),

            ...OP.get(10), ...OP.get(5), ...OP.i32_const(2), ...OP.i32_mul, ...OP.i32_add, ...OP.get(7), ...OP.i32_add,
            ...OP.get(18), ...OP.get(12), ...OP.i32_sub,
            ...OP.i32_store8(1),

            ...OP.get(10), ...OP.get(5), ...OP.i32_const(3), ...OP.i32_mul, ...OP.i32_add, ...OP.get(7), ...OP.i32_add,
            ...OP.get(18),
            ...OP.get(11), ...OP.get(12), ...OP.i32_add, ...OP.i32_const(1), ...OP.i32_shr_u,
            ...OP.i32_sub,
            ...OP.i32_store8(1),

            ...OP.get(11), ...OP.get(12), ...OP.i32_add, ...OP.get(13), ...OP.i32_sub, ...OP.set(14),
            ...OP.get(14), ...OP.get(11), ...OP.i32_sub, ...OP.tee(15),
            ...OP.i32_const(0), ...OP.get(15), ...OP.i32_sub,
            ...OP.get(15), ...OP.i32_const(0), ...OP.i32_ge_s, ...OP.select, ...OP.set(15),

            ...OP.get(14), ...OP.get(12), ...OP.i32_sub, ...OP.tee(16),
            ...OP.i32_const(0), ...OP.get(16), ...OP.i32_sub,
            ...OP.get(16), ...OP.i32_const(0), ...OP.i32_ge_s, ...OP.select, ...OP.set(16),

            ...OP.get(14), ...OP.get(13), ...OP.i32_sub, ...OP.tee(17),
            ...OP.i32_const(0), ...OP.get(17), ...OP.i32_sub,
            ...OP.get(17), ...OP.i32_const(0), ...OP.i32_ge_s, ...OP.select, ...OP.set(17),

            ...OP.get(15), ...OP.get(16), ...OP.i32_le_s,
            ...OP.get(15), ...OP.get(17), ...OP.i32_le_s,
            ...OP.i32_and,
            ...OP.if_(I32),
              ...OP.get(11),
            ...OP.else_,
              ...OP.get(12), ...OP.get(13),
              ...OP.get(16), ...OP.get(17), ...OP.i32_le_s,
              ...OP.select,
            ...OP.end,
            ...OP.set(19),

            ...OP.get(10), ...OP.get(5), ...OP.i32_const(4), ...OP.i32_mul, ...OP.i32_add, ...OP.get(7), ...OP.i32_add,
            ...OP.get(18), ...OP.get(19), ...OP.i32_sub,
            ...OP.i32_store8(1),

            ...OP.get(7), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(7),
            ...OP.br(0),
          ...OP.end,
        ...OP.end,

        ...OP.get(6), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(6),
        ...OP.br(0),
      ...OP.end,
    ...OP.end,
  ]);

  // Function 2: assembleRaw(height: i32, rowLen: i32) -> void
  const fnAssembleRaw = encodeFuncBody([[3, I32]], [
    ...OP.get(0), ...OP.get(1), ...OP.i32_mul, ...OP.set(2),
    ...OP.i32_const(0), ...OP.set(3),
    ...OP.block(VOID),
      ...OP.loop(VOID),
        ...OP.get(3), ...OP.get(0), ...OP.i32_ge_s, ...OP.br_if(1),
        ...OP.i32_const(FILTER_PLAN_BASE), ...OP.get(3), ...OP.i32_add, ...OP.i32_load8_u(0), ...OP.set(4),
        ...OP.i32_const(RAW_BASE), ...OP.get(3), ...OP.get(1), ...OP.i32_mul, ...OP.i32_add,
        ...OP.i32_const(FILT_BASE),
        ...OP.get(4), ...OP.get(2), ...OP.i32_mul, ...OP.i32_add,
        ...OP.get(3), ...OP.get(1), ...OP.i32_mul, ...OP.i32_add,
        ...OP.get(1),
        ...OP.mem_copy,
        ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
        ...OP.br(0),
      ...OP.end,
    ...OP.end,
    ...OP.i32_const(RAW_BASE), ...OP.get(2), ...OP.i32_add,
    ...OP.i32_const(0), ...OP.i32_const(512), ...OP.mem_fill,
  ]);

  // Function 3: findAllMatches(n: i32, maxBtSteps: i32, maxRunSteps: i32) -> i32
  // Unified 256K-Bucket BT3 (finds ALL 3..258 matches in one tree!) + O(1) Cached `runEnd` +Symmetric `HEAD_RUN`!
  // params: 0=n, 1=maxBtSteps, 2=maxRunSteps
  // locals (3..31):
  //   3=pairIdx, 4=i, 5=maxLen, 6=rawPtr, 7=runEnd, 8=fRunLen, 9=isRunInterior,
  //   10=hOff, 11=cur, 12=cyc, 13=ptrLeft, 14=ptrRight, 15=len0, 16=len1,
  //   17=steps, 18=len, 19=dist, 20=curPtr, 21=bestLen, 22=cntBt, 23=cntRun,
  //   24=q, 25=rSteps, 26=ia, 27=ib, 28=pa, 29=pb, 30=mergedBest
  const fnFindAllMatches = encodeFuncBody([[29, I32]], [
    // Initialize HEAD3 (1,048,576 B) and HEAD_RUN (131,072 B) with -1 (0xff)
    ...OP.i32_const(HEAD3_BASE), ...OP.i32_const(0xff), ...OP.i32_const(1048576), ...OP.mem_fill,
    ...OP.i32_const(HEAD_RUN_BASE), ...OP.i32_const(0xff), ...OP.i32_const(131072), ...OP.mem_fill,

    ...OP.i32_const(0), ...OP.set(3), // pairIdx = 0
    ...OP.i32_const(0), ...OP.set(4), // i = 0
    ...OP.i32_const(0), ...OP.set(7), // runEnd = 0

    ...OP.block(VOID),
      ...OP.loop(VOID),
        ...OP.get(4), ...OP.get(0), ...OP.i32_ge_s, ...OP.br_if(1),

        // matchOff[i] = pairIdx
        ...OP.i32_const(MATCH_OFF_BASE), ...OP.get(4), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
        ...OP.get(3), ...OP.i32_store(0),

        // maxLen = min(258, n - i)
        ...OP.get(0), ...OP.get(4), ...OP.i32_sub, ...OP.tee(5),
        ...OP.i32_const(258),
        ...OP.get(5), ...OP.i32_const(258), ...OP.i32_lt_s,
        ...OP.select, ...OP.set(5),

        ...OP.get(5), ...OP.i32_const(3), ...OP.i32_ge_s,
        ...OP.get(3), ...OP.i32_const(MAX_MATCH_PAIRS), ...OP.i32_lt_s,
        ...OP.i32_and,
        ...OP.if_(VOID),
          ...OP.i32_const(RAW_BASE), ...OP.get(4), ...OP.i32_add, ...OP.set(6), // rawPtr

          // Maintain O(1) amortized runEnd!
          ...OP.get(4), ...OP.get(7), ...OP.i32_ge_s,
          ...OP.if_(VOID),
            ...OP.get(4), ...OP.i32_const(1), ...OP.i32_add,
            ...OP.get(6), ...OP.get(6), ...OP.i32_const(1), ...OP.i32_add,
            ...OP.i32_const(0),
            ...OP.get(0), ...OP.get(4), ...OP.i32_sub, ...OP.i32_const(1), ...OP.i32_sub,
            ...OP.call(0),
            ...OP.i32_add, ...OP.set(7), // runEnd = i + 1 + matchLen(rawPtr, rawPtr+1, 0, n-i-1)
          ...OP.end,

          // fRunLen = min(maxLen, runEnd - i)
          ...OP.get(7), ...OP.get(4), ...OP.i32_sub, ...OP.tee(8),
          ...OP.get(5),
          ...OP.get(8), ...OP.get(5), ...OP.i32_lt_s,
          ...OP.select, ...OP.set(8),

          // isRunInterior = (i > 0 && raw[i] == raw[i - 1] && fRunLen >= 4)
          ...OP.i32_const(0), ...OP.set(9),
          ...OP.get(4), ...OP.i32_const(0), ...OP.i32_gt_s,
          ...OP.get(8), ...OP.i32_const(4), ...OP.i32_ge_s,
          ...OP.i32_and,
          ...OP.if_(VOID),
            ...OP.get(6), ...OP.i32_load8_u(0),
            ...OP.get(6), ...OP.i32_const(1), ...OP.i32_sub, ...OP.i32_load8_u(0),
            ...OP.i32_eq,
            ...OP.set(9),
          ...OP.end,

          ...OP.get(9),
          ...OP.if_(VOID),
            // === CASE 1: RUN INTERIOR (dist=1 gives fRunLen immediately; do NOT pollute BT3!) ===
            // Emit (1 << 16) | fRunLen directly to MATCH_PAIRS_BASE[pairIdx++]
            ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
            ...OP.i32_const(1 << 16), ...OP.get(8), ...OP.i32_or,
            ...OP.i32_store(0),
            ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),

            // If fRunLen < maxLen, probe & insert into HEAD_RUN for matches > fRunLen!
            ...OP.get(8), ...OP.get(5), ...OP.i32_lt_s,
            ...OP.if_(VOID),
              ...OP.get(8), ...OP.set(21), // bestLen = fRunLen
              // hRun = ((((fRunLen << 8) | raw[i]) ^ (load16_u(rawPtr + fRunLen) * 0x27d4eb2d)) * 0x1e35a7bd) >>> 17
              ...OP.get(8), ...OP.i32_const(8), ...OP.i32_shl, ...OP.get(6), ...OP.i32_load8_u(0), ...OP.i32_or,
              ...OP.get(6), ...OP.get(8), ...OP.i32_add, ...OP.i32_load16_u(0, 0), ...OP.i32_const(0x27d4eb2d), ...OP.i32_mul,
              ...OP.i32_xor, ...OP.i32_const(0x1e35a7bd), ...OP.i32_mul,
              ...OP.i32_const(17), ...OP.i32_shr_u, ...OP.i32_const(2), ...OP.i32_shl,
              ...OP.i32_const(HEAD_RUN_BASE), ...OP.i32_add, ...OP.tee(10),
              ...OP.i32_load(0), ...OP.set(24), // q = *hRunOff
              ...OP.get(10), ...OP.get(4), ...OP.i32_store(0), // *hRunOff = i
              ...OP.get(4), ...OP.i32_const(32767), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
              ...OP.get(24), ...OP.i32_store(CHAIN_RUN_BASE),

              ...OP.get(2), ...OP.set(25), // rSteps = maxRunSteps
              ...OP.block(VOID),
                ...OP.loop(VOID),
                  ...OP.get(24), ...OP.i32_const(0), ...OP.i32_lt_s, ...OP.br_if(1),
                  ...OP.get(4), ...OP.get(24), ...OP.i32_sub, ...OP.tee(19),
                  ...OP.i32_const(32768), ...OP.i32_gt_s, ...OP.br_if(1),
                  ...OP.get(25), ...OP.i32_const(0), ...OP.i32_le_s, ...OP.br_if(1),

                  ...OP.i32_const(RAW_BASE), ...OP.get(24), ...OP.i32_add, ...OP.tee(20),
                  ...OP.get(21), ...OP.i32_add, ...OP.i32_load8_u(0),
                  ...OP.get(6), ...OP.get(21), ...OP.i32_add, ...OP.i32_load8_u(0),
                  ...OP.i32_eq,
                  ...OP.if_(VOID),
                    ...OP.get(20), ...OP.get(6), ...OP.i32_const(0), ...OP.get(5), ...OP.call(0),
                    ...OP.tee(18),
                    ...OP.get(21), ...OP.i32_gt_s,
                    ...OP.if_(VOID),
                      ...OP.get(18), ...OP.set(21),
                      ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                      ...OP.get(19), ...OP.i32_const(16), ...OP.i32_shl, ...OP.get(18), ...OP.i32_or,
                      ...OP.i32_store(0),
                      ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
                      ...OP.get(18), ...OP.get(5), ...OP.i32_ge_s, ...OP.br_if(3),
                    ...OP.end,
                  ...OP.end,

                  ...OP.get(24), ...OP.i32_const(32767), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
                  ...OP.i32_load(CHAIN_RUN_BASE), ...OP.set(24),
                  ...OP.get(25), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(25),
                  ...OP.br(0),
                ...OP.end,
              ...OP.end,
            ...OP.end,
          ...OP.else_,
            // === CASE 2: NORMAL POSITION OR RUN-START -> Unified 256K-Bucket BT3 (+ symmetric HEAD_RUN if 4 <= fRunLen < maxLen)! ===
            ...OP.i32_const(0), ...OP.set(22), // cntBt = 0
            ...OP.i32_const(2), ...OP.set(21), // bestLen = 2 (collects len >= 3!)

            // 18-bit 3-byte hash: (((load16_u(rawPtr) | (load8_u(rawPtr+2) << 16)) * 0x1e35a7bd) >>> 14) << 2
            ...OP.get(6), ...OP.i32_load16_u(0, 0),
            ...OP.get(6), ...OP.i32_load8_u(2), ...OP.i32_const(16), ...OP.i32_shl, ...OP.i32_or,
            ...OP.i32_const(0x1e35a7bd), ...OP.i32_mul, ...OP.i32_const(14), ...OP.i32_shr_u,
            ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_const(HEAD3_BASE), ...OP.i32_add, ...OP.tee(10),
            ...OP.i32_load(0), ...OP.set(11), // cur = *hOff
            ...OP.get(10), ...OP.get(4), ...OP.i32_store(0), // *hOff = i

            ...OP.get(4), ...OP.i32_const(32767), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl, ...OP.tee(12),
            ...OP.i32_const(BT_LEFT_BASE), ...OP.i32_add, ...OP.set(13),
            ...OP.get(12), ...OP.i32_const(BT_RIGHT_BASE), ...OP.i32_add, ...OP.set(14),
            ...OP.i32_const(0), ...OP.set(15),
            ...OP.i32_const(0), ...OP.set(16),
            ...OP.get(1), ...OP.set(17), // steps = maxBtSteps

            ...OP.block(VOID),
              ...OP.loop(VOID),
                ...OP.get(11), ...OP.i32_const(0), ...OP.i32_lt_s,
                ...OP.if_(VOID),
                  ...OP.get(13), ...OP.i32_const(-1), ...OP.i32_store(0),
                  ...OP.get(14), ...OP.i32_const(-1), ...OP.i32_store(0),
                  ...OP.br(2),
                ...OP.end,

                ...OP.get(4), ...OP.get(11), ...OP.i32_sub, ...OP.tee(19),
                ...OP.i32_const(32768), ...OP.i32_gt_s,
                ...OP.get(17), ...OP.i32_const(0), ...OP.i32_le_s,
                ...OP.i32_or,
                ...OP.if_(VOID),
                  ...OP.get(13), ...OP.i32_const(-1), ...OP.i32_store(0),
                  ...OP.get(14), ...OP.i32_const(-1), ...OP.i32_store(0),
                  ...OP.br(2),
                ...OP.end,

                ...OP.get(17), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(17),
                ...OP.i32_const(RAW_BASE), ...OP.get(11), ...OP.i32_add, ...OP.set(20),

                ...OP.get(15), ...OP.get(16),
                ...OP.get(15), ...OP.get(16), ...OP.i32_lt_s,
                ...OP.select, ...OP.set(18),

                ...OP.get(20), ...OP.get(6), ...OP.get(18), ...OP.get(5), ...OP.call(0),
                ...OP.tee(18),

                ...OP.get(21), ...OP.i32_gt_s,
                ...OP.if_(VOID),
                  ...OP.get(18), ...OP.set(21),
                  ...OP.i32_const(SCRATCH_PAIRS_BASE), ...OP.get(22), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                  ...OP.get(19), ...OP.i32_const(16), ...OP.i32_shl, ...OP.get(18), ...OP.i32_or,
                  ...OP.i32_store(0),
                  ...OP.get(22), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(22),
                ...OP.end,

                ...OP.get(11), ...OP.i32_const(32767), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl, ...OP.set(12),

                ...OP.get(18), ...OP.get(5), ...OP.i32_ge_s,
                ...OP.if_(VOID),
                  ...OP.get(13),
                  ...OP.i32_const(BT_LEFT_BASE), ...OP.get(12), ...OP.i32_add, ...OP.i32_load(0),
                  ...OP.i32_store(0),
                  ...OP.get(14),
                  ...OP.i32_const(BT_RIGHT_BASE), ...OP.get(12), ...OP.i32_add, ...OP.i32_load(0),
                  ...OP.i32_store(0),
                  ...OP.br(2),
                ...OP.end,

                ...OP.get(20), ...OP.get(18), ...OP.i32_add, ...OP.i32_load8_u(0),
                ...OP.get(6), ...OP.get(18), ...OP.i32_add, ...OP.i32_load8_u(0),
                ...OP.i32_lt_u,
                ...OP.if_(VOID),
                  ...OP.get(18), ...OP.set(15),
                  ...OP.get(13), ...OP.get(11), ...OP.i32_store(0),
                  ...OP.i32_const(BT_RIGHT_BASE), ...OP.get(12), ...OP.i32_add, ...OP.tee(13),
                  ...OP.i32_load(0), ...OP.set(11),
                ...OP.else_,
                  ...OP.get(18), ...OP.set(16),
                  ...OP.get(14), ...OP.get(11), ...OP.i32_store(0),
                  ...OP.i32_const(BT_LEFT_BASE), ...OP.get(12), ...OP.i32_add, ...OP.tee(14),
                  ...OP.i32_load(0), ...OP.set(11),
                ...OP.end,

                ...OP.br(0),
              ...OP.end,
            ...OP.end,

            // If this is a Run-Start (4 <= fRunLen < maxLen), ALSO probe & insert into HEAD_RUN and merge!
            ...OP.get(8), ...OP.i32_const(4), ...OP.i32_ge_s,
            ...OP.get(8), ...OP.get(5), ...OP.i32_lt_s,
            ...OP.i32_and,
            ...OP.if_(VOID),
              ...OP.i32_const(0), ...OP.set(23), // cntRun = 0
              ...OP.get(8), ...OP.set(30), // rBest = fRunLen

              ...OP.get(8), ...OP.i32_const(8), ...OP.i32_shl, ...OP.get(6), ...OP.i32_load8_u(0), ...OP.i32_or,
              ...OP.get(6), ...OP.get(8), ...OP.i32_add, ...OP.i32_load16_u(0, 0), ...OP.i32_const(0x27d4eb2d), ...OP.i32_mul,
              ...OP.i32_xor, ...OP.i32_const(0x1e35a7bd), ...OP.i32_mul,
              ...OP.i32_const(17), ...OP.i32_shr_u, ...OP.i32_const(2), ...OP.i32_shl,
              ...OP.i32_const(HEAD_RUN_BASE), ...OP.i32_add, ...OP.tee(10),
              ...OP.i32_load(0), ...OP.set(24),
              ...OP.get(10), ...OP.get(4), ...OP.i32_store(0),
              ...OP.get(4), ...OP.i32_const(32767), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
              ...OP.get(24), ...OP.i32_store(CHAIN_RUN_BASE),

              ...OP.get(2), ...OP.set(25),
              ...OP.block(VOID),
                ...OP.loop(VOID),
                  ...OP.get(24), ...OP.i32_const(0), ...OP.i32_lt_s, ...OP.br_if(1),
                  ...OP.get(4), ...OP.get(24), ...OP.i32_sub, ...OP.tee(19),
                  ...OP.i32_const(32768), ...OP.i32_gt_s, ...OP.br_if(1),
                  ...OP.get(25), ...OP.i32_const(0), ...OP.i32_le_s, ...OP.br_if(1),

                  ...OP.i32_const(RAW_BASE), ...OP.get(24), ...OP.i32_add, ...OP.tee(20),
                  ...OP.get(30), ...OP.i32_add, ...OP.i32_load8_u(0),
                  ...OP.get(6), ...OP.get(30), ...OP.i32_add, ...OP.i32_load8_u(0),
                  ...OP.i32_eq,
                  ...OP.if_(VOID),
                    ...OP.get(20), ...OP.get(6), ...OP.i32_const(0), ...OP.get(5), ...OP.call(0),
                    ...OP.tee(18),
                    ...OP.get(30), ...OP.i32_gt_s,
                    ...OP.if_(VOID),
                      ...OP.get(18), ...OP.set(30),
                      ...OP.i32_const(SCRATCH_RUN_BASE), ...OP.get(23), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                      ...OP.get(19), ...OP.i32_const(16), ...OP.i32_shl, ...OP.get(18), ...OP.i32_or,
                      ...OP.i32_store(0),
                      ...OP.get(23), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(23),
                      ...OP.get(18), ...OP.get(5), ...OP.i32_ge_s, ...OP.br_if(3),
                    ...OP.end,
                  ...OP.end,

                  ...OP.get(24), ...OP.i32_const(32767), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
                  ...OP.i32_load(CHAIN_RUN_BASE), ...OP.set(24),
                  ...OP.get(25), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(25),
                  ...OP.br(0),
                ...OP.end,
              ...OP.end,

              // Two-pointer Pareto merge of SCRATCH_PAIRS[0..cntBt-1] and SCRATCH_RUN[0..cntRun-1] by ascending (dist << 16 | len)!
              ...OP.i32_const(0), ...OP.set(26), // ia = 0
              ...OP.i32_const(0), ...OP.set(27), // ib = 0
              ...OP.i32_const(2), ...OP.set(30), // mergedBest = 2
              ...OP.block(VOID),
                ...OP.loop(VOID),
                  ...OP.get(26), ...OP.get(22), ...OP.i32_lt_s,
                  ...OP.get(27), ...OP.get(23), ...OP.i32_lt_s,
                  ...OP.i32_or,
                  ...OP.i32_eqz, ...OP.br_if(1),

                  ...OP.get(26), ...OP.get(22), ...OP.i32_lt_s,
                  ...OP.if_(I32),
                    ...OP.get(26), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(SCRATCH_PAIRS_BASE),
                  ...OP.else_,
                    ...OP.i32_const(-1), // 0xffffffff unsigned max
                  ...OP.end,
                  ...OP.set(28), // pa

                  ...OP.get(27), ...OP.get(23), ...OP.i32_lt_s,
                  ...OP.if_(I32),
                    ...OP.get(27), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(SCRATCH_RUN_BASE),
                  ...OP.else_,
                    ...OP.i32_const(-1),
                  ...OP.end,
                  ...OP.set(29), // pb

                  // Pick smaller unsigned (smaller dist first!)
                  ...OP.get(28), ...OP.get(29), ...OP.i32_lt_u,
                  ...OP.if_(I32),
                    ...OP.get(26), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(26),
                    ...OP.get(28),
                  ...OP.else_,
                    ...OP.get(27), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(27),
                    ...OP.get(29),
                  ...OP.end,
                  ...OP.tee(28), // chosen pair
                  ...OP.i32_const(0xffff), ...OP.i32_and, ...OP.tee(18),
                  ...OP.get(30), ...OP.i32_gt_s,
                  ...OP.if_(VOID),
                    ...OP.get(18), ...OP.set(30),
                    ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                    ...OP.get(28), ...OP.i32_store(0),
                    ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
                  ...OP.end,

                  ...OP.br(0),
                ...OP.end,
              ...OP.end,
            ...OP.else_,
              // Fast direct copy when not a 4..maxLen-1 run-start!
              ...OP.get(22), ...OP.i32_const(0), ...OP.i32_gt_s,
              ...OP.if_(VOID),
                ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                ...OP.i32_const(SCRATCH_PAIRS_BASE),
                ...OP.get(22), ...OP.i32_const(2), ...OP.i32_shl,
                ...OP.mem_copy,
                ...OP.get(3), ...OP.get(22), ...OP.i32_add, ...OP.set(3),
              ...OP.end,
            ...OP.end,
          ...OP.end,
        ...OP.end,

        ...OP.get(4), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(4),
        ...OP.br(0),
      ...OP.end,
    ...OP.end,

    ...OP.i32_const(MATCH_OFF_BASE), ...OP.get(0), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
    ...OP.get(3), ...OP.i32_store(0),
    ...OP.get(3),
  ]);

  // Function 4: optimalParseBackward(n: i32, numBlocks: i32) -> i32
  // Locals (2..33): 31 = nonPureRunPos, 32 = inFastRun, 33 = bfIdx
  const emitStRingUpdateAt = (idxLocal: number): number[] => [
    ...OP.get(6), ...OP.get(7), ...OP.i32_store(ST_RING_BASE),

    ...OP.get(6),
    ...OP.get(7),
    ...OP.get(idxLocal), ...OP.i32_const(1), ...OP.i32_add, ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
    ...OP.i32_load(ST_RING_BASE), ...OP.tee(25),
    ...OP.get(7), ...OP.get(25), ...OP.i32_lt_s, ...OP.select, ...OP.tee(24),
    ...OP.i32_store(ST_RING_BASE + 2048),

    ...OP.get(6),
    ...OP.get(24),
    ...OP.get(idxLocal), ...OP.i32_const(2), ...OP.i32_add, ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
    ...OP.i32_load(ST_RING_BASE + 2048), ...OP.tee(25),
    ...OP.get(24), ...OP.get(25), ...OP.i32_lt_s, ...OP.select, ...OP.tee(24),
    ...OP.i32_store(ST_RING_BASE + 4096),

    ...OP.get(6),
    ...OP.get(24),
    ...OP.get(idxLocal), ...OP.i32_const(4), ...OP.i32_add, ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
    ...OP.i32_load(ST_RING_BASE + 4096), ...OP.tee(25),
    ...OP.get(24), ...OP.get(25), ...OP.i32_lt_s, ...OP.select, ...OP.tee(24),
    ...OP.i32_store(ST_RING_BASE + 6144),

    ...OP.get(6),
    ...OP.get(24),
    ...OP.get(idxLocal), ...OP.i32_const(8), ...OP.i32_add, ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
    ...OP.i32_load(ST_RING_BASE + 6144), ...OP.tee(25),
    ...OP.get(24), ...OP.get(25), ...OP.i32_lt_s, ...OP.select, ...OP.tee(24),
    ...OP.i32_store(ST_RING_BASE + 8192),

    ...OP.get(6),
    ...OP.get(24),
    ...OP.get(idxLocal), ...OP.i32_const(16), ...OP.i32_add, ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
    ...OP.i32_load(ST_RING_BASE + 8192), ...OP.tee(25),
    ...OP.get(24), ...OP.get(25), ...OP.i32_lt_s, ...OP.select,
    ...OP.i32_store(ST_RING_BASE + 10240),
  ];

  const fnOptimalParseBackward = encodeFuncBody([[32, I32]], [
    ...OP.get(0), ...OP.i32_const(264), ...OP.i32_add, ...OP.set(2),
    ...OP.block(VOID),
      ...OP.loop(VOID),
        ...OP.get(2), ...OP.get(0), ...OP.i32_lt_s, ...OP.br_if(1),
        ...OP.get(2), ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl, ...OP.set(6),

        ...OP.i32_const(0),
        ...OP.i32_const(0x3fffffff),
        ...OP.get(2), ...OP.get(0), ...OP.i32_eq,
        ...OP.select,
        ...OP.set(7),

        ...emitStRingUpdateAt(2),

        ...OP.get(2), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(2),
        ...OP.br(0),
      ...OP.end,
    ...OP.end,

    ...OP.get(1), ...OP.i32_const(1), ...OP.i32_sub, ...OP.tee(3),
    ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(BLOCK_STARTS_BASE), ...OP.set(4),
    ...OP.get(3), ...OP.i32_const(1280), ...OP.i32_mul, ...OP.i32_const(COST_TABLES_BASE), ...OP.i32_add, ...OP.set(5),
    ...OP.get(0), ...OP.set(31), // nonPureRunPos = n
    ...OP.i32_const(0), ...OP.set(32), // inFastRun = 0

    ...OP.get(0), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(2),
    ...OP.block(VOID),
      ...OP.loop(VOID),
        ...OP.get(2), ...OP.i32_const(0), ...OP.i32_lt_s, ...OP.br_if(1),

        ...OP.block(VOID),
          ...OP.loop(VOID),
            ...OP.get(2), ...OP.get(4), ...OP.i32_ge_s, ...OP.br_if(1),
            ...OP.get(3), ...OP.i32_const(1), ...OP.i32_sub, ...OP.tee(3),
            ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(BLOCK_STARTS_BASE), ...OP.set(4),
            ...OP.get(3), ...OP.i32_const(1280), ...OP.i32_mul, ...OP.i32_const(COST_TABLES_BASE), ...OP.i32_add, ...OP.set(5),
            ...OP.get(2), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(31), // reset nonPureRunPos at block boundary
            ...OP.br(0),
          ...OP.end,
        ...OP.end,

        ...OP.get(5),
        ...OP.get(2), ...OP.i32_load8_u(RAW_BASE), ...OP.i32_const(2), ...OP.i32_shl,
        ...OP.i32_add, ...OP.i32_load(0),
        ...OP.get(2), ...OP.i32_const(1), ...OP.i32_add, ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
        ...OP.i32_load(ST_RING_BASE),
        ...OP.i32_add, ...OP.set(7),
        ...OP.i32_const(0), ...OP.set(26),
        ...OP.i32_const(0), ...OP.set(19), // fastHandled = 0

        ...OP.get(2), ...OP.i32_const(2), ...OP.i32_shl, ...OP.tee(22),
        ...OP.i32_load(MATCH_OFF_BASE), ...OP.set(9),
        ...OP.get(22), ...OP.i32_load(MATCH_OFF_BASE + 4), ...OP.set(10),

        ...OP.get(9), ...OP.i32_const(1), ...OP.i32_add, ...OP.get(10), ...OP.i32_eq,
        ...OP.if_(VOID),
          ...OP.get(9), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(MATCH_PAIRS_BASE),
          ...OP.i32_const(0x00010102), ...OP.i32_eq,
          ...OP.if_(VOID),
            ...OP.get(31), ...OP.get(2), ...OP.i32_sub, ...OP.i32_const(520), ...OP.i32_ge_s,
            ...OP.if_(VOID),
              ...OP.get(22), ...OP.i32_load(CHOICE_BASE + 4), ...OP.i32_const(0x00010102), ...OP.i32_eq,
              ...OP.get(22), ...OP.i32_load(CHOICE_BASE + 8), ...OP.i32_const(0x00010102), ...OP.i32_eq,
              ...OP.i32_and,
              ...OP.if_(VOID),
                ...OP.get(5), ...OP.i32_load(1152),
                ...OP.get(5), ...OP.i32_load(1024 + 28 * 4),
                ...OP.i32_add,
                ...OP.get(2), ...OP.i32_const(258), ...OP.i32_add, ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
                ...OP.i32_load(ST_RING_BASE),
                ...OP.i32_add, ...OP.tee(21),
                ...OP.get(7), ...OP.i32_lt_s,
                ...OP.if_(VOID),
                  ...OP.get(21), ...OP.set(7),
                  ...OP.get(22), ...OP.i32_const(0x00010102), ...OP.i32_store(CHOICE_BASE),
                ...OP.else_,
                  ...OP.get(22), ...OP.i32_const(1), ...OP.i32_store(CHOICE_BASE),
                ...OP.end,
                // Store Level 0 ONLY in ST_RING_BASE and jump straight to next i!
                ...OP.get(2), ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
                ...OP.get(7), ...OP.i32_store(ST_RING_BASE),
                ...OP.i32_const(1), ...OP.set(32), // inFastRun = 1
                ...OP.get(2), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(2),
                ...OP.br(4),
              ...OP.end,
            ...OP.end,
          ...OP.else_,
            ...OP.get(2), ...OP.set(31),
          ...OP.end,
        ...OP.else_,
          ...OP.get(2), ...OP.set(31),
        ...OP.end,

        // If exiting a fast pure run, backfill ST_RING Levels 1..5 for j = i+296 down to i+1 (100% exact!)
        ...OP.get(32),
        ...OP.if_(VOID),
          ...OP.get(7), ...OP.set(21), // save literal bestCost temporarily in local 21
          ...OP.get(2), ...OP.i32_const(296), ...OP.i32_add, ...OP.set(33), // bfIdx = i + 296
          ...OP.block(VOID),
            ...OP.loop(VOID),
              ...OP.get(33), ...OP.get(2), ...OP.i32_le_s, ...OP.br_if(1),
              ...OP.get(33), ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl, ...OP.tee(6),
              ...OP.i32_load(ST_RING_BASE), ...OP.set(7),
              ...emitStRingUpdateAt(33),
              ...OP.get(33), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(33),
              ...OP.br(0),
            ...OP.end,
          ...OP.end,
          ...OP.get(21), ...OP.set(7), // restore literal bestCost
          ...OP.i32_const(0), ...OP.set(32), // inFastRun = 0
        ...OP.end,

        ...OP.get(9), ...OP.get(10), ...OP.i32_lt_s,
        ...OP.if_(VOID),
          ...OP.i32_const(2), ...OP.set(11),
          ...OP.block(VOID),
            ...OP.loop(VOID),
              ...OP.get(9), ...OP.get(10), ...OP.i32_ge_s, ...OP.br_if(1),

              ...OP.get(9), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(MATCH_PAIRS_BASE), ...OP.tee(12),
              ...OP.i32_const(16), ...OP.i32_shr_u, ...OP.set(13),
              ...OP.get(12), ...OP.i32_const(0xffff), ...OP.i32_and, ...OP.set(14),

              ...OP.get(5),
              ...OP.get(13), ...OP.i32_load8_u(DIST_LUT_BASE), ...OP.i32_const(2), ...OP.i32_shl,
              ...OP.i32_add, ...OP.i32_load(1152), ...OP.set(15),

              ...OP.get(11), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(16),

              // Fast branchless 2-load loop for 1-element buckets curLen = 3..10 (LEN_EXTRA == 0)!
              ...OP.get(16), ...OP.i32_const(10), ...OP.i32_le_s,
              ...OP.if_(VOID),
                ...OP.get(14), ...OP.i32_const(10),
                ...OP.get(14), ...OP.i32_const(10), ...OP.i32_lt_s,
                ...OP.select, ...OP.set(19),
                ...OP.block(VOID),
                  ...OP.loop(VOID),
                    ...OP.get(16), ...OP.get(19), ...OP.i32_gt_s, ...OP.br_if(1),

                    ...OP.get(5), ...OP.get(16), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add, ...OP.i32_load(1012),
                    ...OP.get(15), ...OP.i32_add,
                    ...OP.get(2), ...OP.get(16), ...OP.i32_add, ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
                    ...OP.i32_load(ST_RING_BASE), ...OP.tee(23),
                    ...OP.i32_add, ...OP.tee(21),
                    ...OP.get(7), ...OP.i32_lt_s,
                    ...OP.if_(VOID),
                      ...OP.get(21), ...OP.set(7),
                      ...OP.get(13), ...OP.set(26),
                      ...OP.get(16), ...OP.set(27),
                      ...OP.get(16), ...OP.set(28),
                      ...OP.get(23), ...OP.set(29),
                    ...OP.end,

                    ...OP.get(16), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(16),
                    ...OP.br(0),
                  ...OP.end,
                ...OP.end,
              ...OP.end,

              // Sparse-Table RMQ loop for multi-length buckets curLen = 11..258 (lc = 8..28)
              ...OP.block(VOID),
                ...OP.loop(VOID),
                  ...OP.get(16), ...OP.get(14), ...OP.i32_gt_s, ...OP.br_if(1),

                  ...OP.get(16), ...OP.i32_load8_u(LEN_CODE_LUT_BASE), ...OP.tee(18),
                  ...OP.i32_const(2), ...OP.i32_shl, ...OP.tee(22),
                  ...OP.i32_load(LEN_END_LUT_BASE), ...OP.tee(30),
                  ...OP.get(14),
                  ...OP.get(30), ...OP.get(14), ...OP.i32_lt_s,
                  ...OP.select, ...OP.set(17),

                  ...OP.get(22), ...OP.i32_load(LEN_ST_OFF_LUT_BASE), ...OP.tee(20),
                  ...OP.i32_const(0), ...OP.i32_ge_s,
                  ...OP.get(16), ...OP.get(22), ...OP.i32_load(LEN_BASE_LUT_BASE), ...OP.i32_eq,
                  ...OP.i32_and,
                  ...OP.get(17), ...OP.get(30), ...OP.i32_eq,
                  ...OP.i32_and,
                  ...OP.if_(I32),
                    ...OP.get(20),
                    ...OP.get(2), ...OP.get(16), ...OP.i32_add, ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
                    ...OP.i32_add, ...OP.i32_load(0),
                  ...OP.else_,
                    ...OP.get(17), ...OP.get(16), ...OP.i32_sub, ...OP.i32_const(1), ...OP.i32_add, ...OP.set(19),
                    ...OP.i32_const(31), ...OP.get(19), ...OP.i32_clz, ...OP.i32_sub, ...OP.tee(20),
                    ...OP.i32_const(11), ...OP.i32_shl, ...OP.i32_const(ST_RING_BASE), ...OP.i32_add, ...OP.tee(22),

                    ...OP.get(2), ...OP.get(16), ...OP.i32_add, ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
                    ...OP.i32_add, ...OP.i32_load(0), ...OP.set(24),

                    ...OP.get(22),
                    ...OP.get(2), ...OP.get(17), ...OP.i32_add, ...OP.i32_const(1), ...OP.i32_add,
                    ...OP.i32_const(1), ...OP.get(20), ...OP.i32_shl, ...OP.i32_sub,
                    ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
                    ...OP.i32_add, ...OP.i32_load(0), ...OP.set(25),

                    ...OP.get(24), ...OP.get(25),
                    ...OP.get(24), ...OP.get(25), ...OP.i32_lt_s,
                    ...OP.select,
                  ...OP.end,
                  ...OP.tee(23),

                  ...OP.get(15), ...OP.i32_add,
                  ...OP.get(5), ...OP.get(18), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add, ...OP.i32_load(1024),
                  ...OP.i32_add, ...OP.tee(21),

                  ...OP.get(7), ...OP.i32_lt_s,
                  ...OP.if_(VOID),
                    ...OP.get(21), ...OP.set(7),
                    ...OP.get(13), ...OP.set(26),
                    ...OP.get(16), ...OP.set(27),
                    ...OP.get(17), ...OP.set(28),
                    ...OP.get(23), ...OP.set(29),
                  ...OP.end,

                  ...OP.get(17), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(16),
                  ...OP.br(0),
                ...OP.end,
              ...OP.end,

              ...OP.get(14), ...OP.set(11),
              ...OP.get(9), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(9),
              ...OP.br(0),
            ...OP.end,
          ...OP.end,
        ...OP.end,

        ...OP.get(26), ...OP.i32_eqz,
        ...OP.if_(I32),
          ...OP.i32_const(1),
        ...OP.else_,
          ...OP.get(27), ...OP.set(16),
          ...OP.block(VOID),
            ...OP.loop(VOID),
              ...OP.get(16), ...OP.get(28), ...OP.i32_ge_s, ...OP.br_if(1),
              ...OP.get(2), ...OP.get(16), ...OP.i32_add, ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
              ...OP.i32_load(ST_RING_BASE),
              ...OP.get(29), ...OP.i32_eq, ...OP.br_if(1),
              ...OP.get(16), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(16),
              ...OP.br(0),
            ...OP.end,
          ...OP.end,
          ...OP.get(26), ...OP.i32_const(16), ...OP.i32_shl, ...OP.get(16), ...OP.i32_or,
        ...OP.end,
        ...OP.set(8),

        ...OP.get(2), ...OP.i32_const(2), ...OP.i32_shl,
        ...OP.get(8),
        ...OP.i32_store(CHOICE_BASE),

        ...OP.get(2), ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl, ...OP.set(6),
        ...emitStRingUpdateAt(2),

        ...OP.get(2), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(2),
        ...OP.br(0),
      ...OP.end,
    ...OP.end,

    ...OP.get(7),
  ]);

  const typeSec = section(1, [
    5,
    0x60, 4, I32, I32, I32, I32, 1, I32, // 0: matchLen
    0x60, 3, I32, I32, I32, 0,           // 1: precomputeFilters
    0x60, 2, I32, I32, 0,                // 2: assembleRaw
    0x60, 3, I32, I32, I32, 1, I32,      // 3: findAllMatches(n, maxBtSteps, maxRunSteps)
    0x60, 2, I32, I32, 1, I32,           // 4: optimalParseBackward(n, numBlocks)
  ]);

  const importSec = section(2, [
    1,
    ...strBytes('env'),
    ...strBytes('memory'),
    0x02, 0x00, ...uleb(WASM_PAGES),
  ]);

  const funcSec = section(3, [5, 0, 1, 2, 3, 4]);

  const exportSec = section(7, [
    4,
    ...strBytes('precomputeFilters'), 0x00, 1,
    ...strBytes('assembleRaw'), 0x00, 2,
    ...strBytes('findAllMatches'), 0x00, 3,
    ...strBytes('optimalParseBackward'), 0x00, 4,
  ]);

  const codeSec = section(10, [
    5,
    ...fnMatchLen,
    ...fnPrecomputeFilters,
    ...fnAssembleRaw,
    ...fnFindAllMatches,
    ...fnOptimalParseBackward,
  ]);

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d,
    0x01, 0x00, 0x00, 0x00,
    ...typeSec,
    ...importSec,
    ...funcSec,
    ...exportSec,
    ...codeSec,
  ]);
}

export interface WasmKernels {
  memory: WebAssembly.Memory;
  u8: Uint8Array;
  i32: Int32Array;
  u32: Uint32Array;
  precomputeFilters(width: number, height: number, bpp: number): void;
  assembleRaw(height: number, rowLen: number): void;
  findAllMatches(n: number, maxBtSteps: number, maxRunSteps: number): number;
  optimalParseBackward(n: number, numBlocks: number): number;
}

let cachedKernels: WasmKernels | null = null;

export function getWasmKernels(): WasmKernels {
  if (cachedKernels !== null) return cachedKernels;

  const memory = new WebAssembly.Memory({ initial: WASM_PAGES, maximum: WASM_PAGES });
  const wasmBytes = buildWasmBytes();
  const mod = new WebAssembly.Module(wasmBytes);
  const inst = new WebAssembly.Instance(mod, { env: { memory } });
  const exp = inst.exports as unknown as {
    precomputeFilters(w: number, h: number, bpp: number): void;
    assembleRaw(h: number, rowLen: number): void;
    findAllMatches(n: number, btSteps: number, runSteps: number): number;
    optimalParseBackward(n: number, numBlocks: number): number;
  };

  const u8 = new Uint8Array(memory.buffer);
  const i32 = new Int32Array(memory.buffer);
  const u32 = new Uint32Array(memory.buffer);

  u8.set(DIST_CODE, DIST_LUT_BASE);
  u8.set(LEN_CODE, LEN_CODE_LUT_BASE);
  for (let lc = 0; lc < 29; lc++) {
    i32[(LEN_BASE_LUT_BASE >> 2) + lc] = LEN_BASE[lc];
    i32[(LEN_END_LUT_BASE >> 2) + lc] = lc < 28 ? (lc === 27 ? 257 : LEN_BASE[lc + 1] - 1) : 258;
    i32[(LEN_ST_OFF_LUT_BASE >> 2) + lc] = lc === 27 ? -1 : ST_RING_BASE + LEN_EXTRA[lc] * 2048;
  }

  cachedKernels = {
    memory,
    u8,
    i32,
    u32,
    precomputeFilters: exp.precomputeFilters,
    assembleRaw: exp.assembleRaw,
    findAllMatches: exp.findAllMatches,
    optimalParseBackward: exp.optimalParseBackward,
  };
  return cachedKernels;
}
