import { DIST_CODE, LEN_BASE, LEN_CODE, LEN_EXTRA } from './huffman.ts';

// WASM Linear Memory Map (2944 pages = 192,937,984 bytes = 184.0 MiB, well within 512 MB cap)
export const WASM_PAGES = 2944;
export const MAX_WASM_RAW_BYTES = 4320000;
export const MAX_WASM_HEIGHT = 65535;

export const SAMPLES_BASE = 0x0000000;        // 4.25 MiB (4,456,448 B): raw samples
export const FILT_BASE = 0x0440000;           // 21.25 MiB (22,282,240 B = 5 * 4.25 MiB): 5 pre-filtered planes (zero overlap!)
export const RAW_BASE = 0x1980000;            // 4.25 MiB (4,456,448 B): active filtered stream + 512 zero guard bytes
export const HEAD3_BASE = 0x1dc0000;          // 1.0 MiB: 262,144 * i32 (Unified 18-bit BT3 roots for len 3..258)
export const BT_LEFT_BASE = 0x1ec0000;        // 256 KiB: 65,536 * i32 (alias-free ring for dist 1..32,768)
export const BT_RIGHT_BASE = 0x1f00000;       // 256 KiB: 65,536 * i32 (alias-free ring for dist 1..32,768)
export const CHAIN_RUN_BASE = 0x1f60000;      // 256 KiB: 65,536 * i32 (alias-free Run+Transition hash chains)

// Static LUTs + Cost tables in 0x1fa0000 .. 0x1ffffff
export const DIST_LUT_BASE = 0x1fa0000;       // 32,769 bytes
export const LEN_CODE_LUT_BASE = 0x1fa8100;   // 260 bytes
export const LEN_END_LUT_BASE = 0x1fa8220;    // 32 * i32
export const LEN_BASE_LUT_BASE = 0x1fa82a0;   // 32 * i32
export const BLOCK_STARTS_BASE = 0x1fa8320;   // 128 * i32
export const BPP_PARAM_BASE = 0x1fa85f8;      // 1 * i32 (bpp parameter for dual d=1/d=bpp & bpp-streak handling)
export const ROW_LEN_PARAM_BASE = 0x1fa85fc;  // 1 * i32 (rowLen parameter for findAllMatches vertical probing)
export const LEN_ST_OFF_LUT_BASE = 0x1fa8600; // 32 * i32
export const FILTER_PLAN_BASE = 0x1fa9000;    // 65,536 bytes (supports height up to 65,535)
export const COST_TABLES_BASE = 0x1fba000;    // 64 blocks * 1280 bytes = 81,920 bytes (ends 0x1fce000)

export const ST_RING_BASE = 0x1fd0000;        // 20 KiB: 5 levels * 1024 * i32 Double-Mirrored Sparse Table RMQ
export const SCRATCH_PAIRS_BASE = 0x1fd6000;  // 512 * i32 (BT3 + HEAD4 + rowLen candidates)
export const SCRATCH_RUN_BASE = 0x1fd6800;    // 512 * i32 (Run-hash candidates for run-start merge)
export const BLK_END_TOK_BASE = 0x1fd7000;    // 128 * i32 (block end token indices for reselectDistances)
export const BLK_DCOST_BASE = 0x1fd7200;      // 64 * 32 * i32 (per-block distance code bit costs)
export const BLK_DFREQ_BASE = 0x1fd9200;      // 64 * 32 * i32 (per-block distance code frequencies)
export const LIT_FREQ_OUT_BASE = 0x1fdb200;   // 288 * i32 (token extractor literal/len frequencies)
export const DIST_FREQ_OUT_BASE = 0x1fdb700;  // 32 * i32 (token extractor distance frequencies)

export const CHOICE_BASE = 0x2000000;         // 4,325,376 * u32 (~16.5 MiB)
export const MATCH_OFF_BASE = 0x3080000;      // 4,325,376 * u32 (~16.5 MiB)
export const MATCH_PAIRS_BASE = 0x4100000;    // 13,107,200 * u32 (50.0 MiB)
export const MAX_MATCH_PAIRS = 13106000;

export const TOKENS_BASE = 0x7300000;         // 4,325,376 * u32 (~16.5 MiB packed tokens)
export const TOK_OFF_BASE = 0x8380000;        // 4,325,376 * u32 (~16.5 MiB token byte offsets)
export const HEAD4_BASE = 0x9400000;          // 1.0 MiB: 262,144 * i32 (18-bit 4-byte hash heads)
export const PREV3_BASE = 0x9500000;          // 4,325,376 * i32 (~16.5 MiB flat 3-byte backward chain)
export const PREV4_BASE = 0xa580000;          // 4,325,376 * i32 (~16.5 MiB flat 4-byte backward chain, ends 0xb600000)
export const HEAD_RUN_BASE = 0xb600000;       // 1.0 MiB: 262,144 * i32 (18-bit 2-byte-transition Run hash heads, ends 0xb700000)
export const HEAD_RUN1_BASE = 0xb700000;      // 1.0 MiB: 262,144 * i32 (18-bit O(1) 1-byte-transition Run heads, ends 0xb800000)

const I32 = 0x7f;
const I64 = 0x7e;
const V128 = 0x7b;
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
  i32_div_u: [0x6e],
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

  v128_load: (off = 0, align = 2) => [0xfd, 0x00, ...uleb(align), ...uleb(off)],
  i32x4_splat: [0xfd, ...uleb(17)],
  i32x4_extract_lane: (lane: number) => [0xfd, ...uleb(27), lane],
  i32x4_lt_s: [0xfd, ...uleb(57)],
  v128_any_true: [0xfd, ...uleb(83)],
  i32x4_add: [0xfd, ...uleb(174)],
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
  // Alias-free 64K-ring 256K-bucket BT3 + HEAD4 + Dual-Stride (d=1 & d=bpp) + bpp-Streak Skip + 18-bit 1-Byte-Transition HEAD_RUN
  const fnFindAllMatches = encodeFuncBody([[38, I32]], [
    // Initialize HEAD3 (1,048,576 B), HEAD4 (1,048,576 B), HEAD_RUN (1,048,576 B), and HEAD_RUN1 (1,048,576 B) with -1 (0xff)
    ...OP.i32_const(HEAD3_BASE), ...OP.i32_const(0xff), ...OP.i32_const(1048576), ...OP.mem_fill,
    ...OP.i32_const(HEAD4_BASE), ...OP.i32_const(0xff), ...OP.i32_const(1048576), ...OP.mem_fill,
    ...OP.i32_const(HEAD_RUN_BASE), ...OP.i32_const(0xff), ...OP.i32_const(1048576), ...OP.mem_fill,
    ...OP.i32_const(HEAD_RUN1_BASE), ...OP.i32_const(0xff), ...OP.i32_const(1048576), ...OP.mem_fill,

    ...OP.i32_const(0), ...OP.set(3),  // pairIdx = 0
    ...OP.i32_const(0), ...OP.set(4),  // i = 0
    ...OP.i32_const(0), ...OP.set(7),  // runEnd = 0
    ...OP.i32_const(0), ...OP.set(38), // runStart = 0
    ...OP.i32_const(0), ...OP.set(39), // bppRunStart = 0
    ...OP.i32_const(0), ...OP.set(40), // bppRunEnd = 0
    ...OP.i32_const(ROW_LEN_PARAM_BASE), ...OP.i32_load(0), ...OP.set(35), // rowLen
    ...OP.i32_const(BPP_PARAM_BASE), ...OP.i32_load(0), ...OP.set(37),     // bpp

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

          // Maintain O(1) amortized runStart (38) & runEnd (7)
          ...OP.get(4), ...OP.get(7), ...OP.i32_ge_s,
          ...OP.if_(VOID),
            ...OP.get(4), ...OP.set(38),
            ...OP.get(4), ...OP.i32_const(1), ...OP.i32_add,
            ...OP.get(6), ...OP.get(6), ...OP.i32_const(1), ...OP.i32_add,
            ...OP.i32_const(0),
            ...OP.get(0), ...OP.get(4), ...OP.i32_sub, ...OP.i32_const(1), ...OP.i32_sub,
            ...OP.call(0),
            ...OP.i32_add, ...OP.set(7),
          ...OP.end,

          // fRunLen = min(maxLen, runEnd - i)
          ...OP.get(7), ...OP.get(4), ...OP.i32_sub, ...OP.tee(8),
          ...OP.get(5),
          ...OP.get(8), ...OP.get(5), ...OP.i32_lt_s,
          ...OP.select, ...OP.set(8),

          // isRunInterior = (i > runStart && fRunLen >= 4)
          ...OP.get(4), ...OP.get(38), ...OP.i32_gt_s,
          ...OP.get(8), ...OP.i32_const(4), ...OP.i32_ge_s,
          ...OP.i32_and, ...OP.set(9),

          ...OP.get(9),
          ...OP.if_(VOID),
            // === CASE 1: RUN INTERIOR (dist=1 and optional dist=bpp give fRunLen immediately; do NOT pollute BT3!) ===
            ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
            ...OP.i32_const(1 << 16), ...OP.get(8), ...OP.i32_or,
            ...OP.i32_store(0),
            ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),

            // Emit equal-length (bpp, fRunLen) pair when bpp > 1 && i - runStart >= bpp
            ...OP.get(37), ...OP.i32_const(1), ...OP.i32_gt_s,
            ...OP.get(4), ...OP.get(38), ...OP.i32_sub, ...OP.get(37), ...OP.i32_ge_s,
            ...OP.i32_and,
            ...OP.if_(VOID),
              ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
              ...OP.get(37), ...OP.i32_const(16), ...OP.i32_shl, ...OP.get(8), ...OP.i32_or,
              ...OP.i32_store(0),
              ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
            ...OP.end,

            // If fRunLen < maxLen, probe O(1) HEAD_RUN1 (+1 byte) then 256K-bucket 2-byte HEAD_RUN chain (>= +2 bytes)
            ...OP.get(8), ...OP.get(5), ...OP.i32_lt_s,
            ...OP.if_(VOID),
              ...OP.get(8), ...OP.set(21), // bestLen = fRunLen
              ...OP.i32_const(0), ...OP.set(26), // lastRunDist = 0

              // 1. O(1) direct head lookup in HEAD_RUN1 for closest (fRunLen + 1) match
              ...OP.get(8), ...OP.i32_const(16), ...OP.i32_shl,
              ...OP.get(6), ...OP.i32_load8_u(0), ...OP.i32_const(8), ...OP.i32_shl, ...OP.i32_or,
              ...OP.get(6), ...OP.get(8), ...OP.i32_add, ...OP.i32_load8_u(0), ...OP.i32_or,
              ...OP.i32_const(0x1e35a7bd), ...OP.i32_mul,
              ...OP.i32_const(14), ...OP.i32_shr_u, ...OP.i32_const(2), ...OP.i32_shl,
              ...OP.i32_const(HEAD_RUN1_BASE), ...OP.i32_add, ...OP.tee(10),
              ...OP.i32_load(0), ...OP.set(24), // q1 = *hRun1Off
              ...OP.get(10), ...OP.get(4), ...OP.i32_store(0), // *hRun1Off = i
              ...OP.get(24), ...OP.i32_const(0), ...OP.i32_ge_s,
              ...OP.if_(VOID),
                ...OP.get(4), ...OP.get(24), ...OP.i32_sub, ...OP.tee(19),
                ...OP.i32_const(32768), ...OP.i32_le_s,
                ...OP.if_(VOID),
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
                      ...OP.get(19), ...OP.set(26),
                      ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                      ...OP.get(19), ...OP.i32_const(16), ...OP.i32_shl, ...OP.get(18), ...OP.i32_or,
                      ...OP.i32_store(0),
                      ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
                    ...OP.end,
                  ...OP.end,
                ...OP.end,
              ...OP.end,

              // 2. 256K-bucket 2-byte-transition HEAD_RUN chain for deep 32K matches >= fRunLen + 2
              ...OP.get(8), ...OP.i32_const(8), ...OP.i32_shl, ...OP.get(6), ...OP.i32_load8_u(0), ...OP.i32_or,
              ...OP.get(6), ...OP.get(8), ...OP.i32_add, ...OP.i32_load16_u(0, 0), ...OP.i32_const(0x27d4eb2d), ...OP.i32_mul,
              ...OP.i32_xor, ...OP.i32_const(0x1e35a7bd), ...OP.i32_mul,
              ...OP.i32_const(14), ...OP.i32_shr_u, ...OP.i32_const(2), ...OP.i32_shl,
              ...OP.i32_const(HEAD_RUN_BASE), ...OP.i32_add, ...OP.tee(10),
              ...OP.i32_load(0), ...OP.set(24), // q = *hRunOff
              ...OP.get(10), ...OP.get(4), ...OP.i32_store(0), // *hRunOff = i
              ...OP.get(4), ...OP.i32_const(65535), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
              ...OP.get(24), ...OP.i32_store(CHAIN_RUN_BASE),

              ...OP.get(21), ...OP.get(5), ...OP.i32_lt_s,
              ...OP.if_(VOID),
                ...OP.get(2), ...OP.set(25), // rSteps = maxRunSteps
                ...OP.block(VOID),
                  ...OP.loop(VOID),
                    ...OP.get(24), ...OP.i32_const(0), ...OP.i32_lt_s, ...OP.br_if(1),
                    ...OP.get(4), ...OP.get(24), ...OP.i32_sub, ...OP.tee(19),
                    ...OP.i32_const(32768), ...OP.i32_gt_s, ...OP.br_if(1),
                    ...OP.get(25), ...OP.i32_const(0), ...OP.i32_le_s, ...OP.br_if(1),

                    ...OP.get(19), ...OP.get(26), ...OP.i32_gt_s,
                    ...OP.if_(VOID),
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
                          ...OP.get(19), ...OP.set(26),
                          ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                          ...OP.get(19), ...OP.i32_const(16), ...OP.i32_shl, ...OP.get(18), ...OP.i32_or,
                          ...OP.i32_store(0),
                          ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
                          ...OP.get(18), ...OP.get(5), ...OP.i32_ge_s, ...OP.br_if(4),
                        ...OP.end,
                      ...OP.end,
                    ...OP.end,

                    ...OP.get(24), ...OP.i32_const(65535), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
                    ...OP.i32_load(CHAIN_RUN_BASE), ...OP.set(24),
                    ...OP.get(25), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(25),
                    ...OP.br(0),
                  ...OP.end,
                ...OP.end,
              ...OP.end,
            ...OP.end,
          ...OP.else_,
            // Maintain O(1) amortized bppRunStart (39) & bppRunEnd (40) for period-bpp flat runs when bpp > 1
            ...OP.i32_const(0), ...OP.set(9), // isBpp258Interior = 0
            ...OP.get(37), ...OP.i32_const(1), ...OP.i32_gt_s,
            ...OP.if_(VOID),
              ...OP.get(4), ...OP.get(40), ...OP.i32_ge_s,
              ...OP.if_(VOID),
                ...OP.get(4), ...OP.get(37), ...OP.i32_add, ...OP.i32_const(3), ...OP.i32_add, ...OP.get(0), ...OP.i32_le_s,
                ...OP.if_(VOID),
                  ...OP.get(6), ...OP.get(37), ...OP.i32_add, ...OP.tee(20),
                  ...OP.i32_load16_u(0, 0), ...OP.get(6), ...OP.i32_load16_u(0, 0), ...OP.i32_eq,
                  ...OP.if_(VOID),
                    ...OP.get(20), ...OP.i32_load8_u(2), ...OP.get(6), ...OP.i32_load8_u(2), ...OP.i32_eq,
                    ...OP.if_(VOID),
                      ...OP.get(4), ...OP.set(39),
                      ...OP.get(4), ...OP.get(37), ...OP.i32_add,
                      ...OP.get(6), ...OP.get(20), ...OP.i32_const(3),
                      ...OP.get(0), ...OP.get(4), ...OP.i32_sub, ...OP.get(37), ...OP.i32_sub,
                      ...OP.call(0),
                      ...OP.i32_add, ...OP.set(40),
                    ...OP.end,
                  ...OP.end,
                ...OP.end,
              ...OP.end,
              // Skip BT3 on deep period-bpp 258-streak interiors while leaving the last 4 positions >= 258 to seed BT3/HEAD4
              ...OP.get(4), ...OP.get(39), ...OP.i32_sub, ...OP.get(37), ...OP.i32_ge_s,
              ...OP.get(40), ...OP.get(4), ...OP.i32_sub, ...OP.i32_const(262), ...OP.i32_ge_s,
              ...OP.i32_and, ...OP.set(9),
            ...OP.end,

            ...OP.get(9),
            ...OP.if_(VOID),
              ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
              ...OP.get(37), ...OP.i32_const(16), ...OP.i32_shl, ...OP.i32_const(258), ...OP.i32_or,
              ...OP.i32_store(0),
              ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
            ...OP.else_,
            // === CASE 2: NORMAL POSITION OR RUN-START -> Alias-Free 64K-Ring BT3 + HEAD4 + rowLen (+ symmetric HEAD_RUN if 4 <= fRunLen < maxLen) ===
            ...OP.i32_const(0), ...OP.set(22), // cntBt = 0
            ...OP.i32_const(2), ...OP.set(21), // bestLen = 2
            ...OP.i32_const(0), ...OP.set(19), // lastDist = 0
            ...OP.i32_const(-1), ...OP.set(33), // q4 = -1

            // Maintain 18-bit 4-byte hash chain when maxLen >= 4
            ...OP.get(5), ...OP.i32_const(4), ...OP.i32_ge_s,
            ...OP.if_(VOID),
              ...OP.get(6), ...OP.i32_load(0, 0),
              ...OP.i32_const(0x1e35a7bd), ...OP.i32_mul, ...OP.i32_const(14), ...OP.i32_shr_u,
              ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_const(HEAD4_BASE), ...OP.i32_add, ...OP.tee(32),
              ...OP.i32_load(0), ...OP.set(33), // q4 = *h4Off
              ...OP.get(32), ...OP.get(4), ...OP.i32_store(0), // *h4Off = i
              ...OP.get(4), ...OP.i32_const(65535), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
              ...OP.get(33), ...OP.i32_store(PREV4_BASE),
            ...OP.end,

            // 18-bit 3-byte hash
            ...OP.get(6), ...OP.i32_load16_u(0, 0),
            ...OP.get(6), ...OP.i32_load8_u(2), ...OP.i32_const(16), ...OP.i32_shl, ...OP.i32_or,
            ...OP.i32_const(0x1e35a7bd), ...OP.i32_mul, ...OP.i32_const(14), ...OP.i32_shr_u,
            ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_const(HEAD3_BASE), ...OP.i32_add, ...OP.tee(10),
            ...OP.i32_load(0), ...OP.set(11), // cur = *hOff
            ...OP.get(10), ...OP.get(4), ...OP.i32_store(0), // *hOff = i

            ...OP.get(4), ...OP.i32_const(65535), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl, ...OP.tee(12),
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

                ...OP.get(11), ...OP.i32_const(65535), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl, ...OP.set(12),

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

            // If BT3 exhausted maxBtSteps before window end and bestLen < maxLen, probe HEAD4 beyond last BT3 dist!
            ...OP.get(17), ...OP.i32_const(0), ...OP.i32_le_s,
            ...OP.get(11), ...OP.i32_const(0), ...OP.i32_ge_s, ...OP.i32_and,
            ...OP.get(19), ...OP.i32_const(32768), ...OP.i32_le_s, ...OP.i32_and,
            ...OP.get(21), ...OP.get(5), ...OP.i32_lt_s, ...OP.i32_and,
            ...OP.get(5), ...OP.i32_const(4), ...OP.i32_ge_s, ...OP.i32_and,
            ...OP.if_(VOID),
              ...OP.i32_const(96), ...OP.set(34),
              ...OP.block(VOID),
                ...OP.loop(VOID),
                  ...OP.get(33), ...OP.i32_const(0), ...OP.i32_lt_s, ...OP.br_if(1),
                  ...OP.get(4), ...OP.get(33), ...OP.i32_sub, ...OP.tee(32),
                  ...OP.i32_const(32768), ...OP.i32_gt_s, ...OP.br_if(1),
                  ...OP.get(34), ...OP.i32_const(0), ...OP.i32_le_s, ...OP.br_if(1),

                  ...OP.get(32), ...OP.get(19), ...OP.i32_gt_s,
                  ...OP.if_(VOID),
                    ...OP.get(34), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(34),
                    ...OP.i32_const(RAW_BASE), ...OP.get(33), ...OP.i32_add, ...OP.tee(20),
                    ...OP.get(21), ...OP.i32_add, ...OP.i32_load8_u(0),
                    ...OP.get(6), ...OP.get(21), ...OP.i32_add, ...OP.i32_load8_u(0),
                    ...OP.i32_eq,
                    ...OP.if_(VOID),
                      ...OP.get(20), ...OP.get(6), ...OP.i32_const(0), ...OP.get(5), ...OP.call(0),
                      ...OP.tee(18),
                      ...OP.get(21), ...OP.i32_gt_s,
                      ...OP.if_(VOID),
                        ...OP.get(18), ...OP.set(21),
                        ...OP.get(32), ...OP.set(19),
                        ...OP.i32_const(SCRATCH_PAIRS_BASE), ...OP.get(22), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                        ...OP.get(32), ...OP.i32_const(16), ...OP.i32_shl, ...OP.get(18), ...OP.i32_or,
                        ...OP.i32_store(0),
                        ...OP.get(22), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(22),
                        ...OP.get(18), ...OP.get(5), ...OP.i32_ge_s, ...OP.br_if(4),
                      ...OP.end,
                    ...OP.end,
                  ...OP.end,

                  ...OP.get(33), ...OP.i32_const(65535), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
                  ...OP.i32_load(PREV4_BASE), ...OP.set(33),
                  ...OP.br(0),
                ...OP.end,
              ...OP.end,
            ...OP.end,

            // Probe exact vertical multiples candD = k * rowLen beyond lastDist when BT3 exhausted maxBtSteps
            ...OP.get(17), ...OP.i32_const(0), ...OP.i32_le_s,
            ...OP.get(11), ...OP.i32_const(0), ...OP.i32_ge_s, ...OP.i32_and,
            ...OP.get(19), ...OP.i32_const(32768), ...OP.i32_lt_s, ...OP.i32_and,
            ...OP.get(21), ...OP.get(5), ...OP.i32_lt_s, ...OP.i32_and,
            ...OP.get(35), ...OP.i32_const(0), ...OP.i32_gt_s, ...OP.i32_and,
            ...OP.if_(VOID),
              ...OP.get(19), ...OP.get(35), ...OP.i32_div_u, ...OP.i32_const(1), ...OP.i32_add,
              ...OP.get(35), ...OP.i32_mul, ...OP.set(36),
              ...OP.block(VOID),
                ...OP.loop(VOID),
                  ...OP.get(36), ...OP.i32_const(32768), ...OP.i32_gt_s, ...OP.br_if(1),
                  ...OP.get(36), ...OP.get(4), ...OP.i32_gt_s, ...OP.br_if(1),
                  ...OP.get(6), ...OP.get(36), ...OP.i32_sub, ...OP.tee(20),
                  ...OP.get(21), ...OP.i32_add, ...OP.i32_load8_u(0),
                  ...OP.get(6), ...OP.get(21), ...OP.i32_add, ...OP.i32_load8_u(0),
                  ...OP.i32_eq,
                  ...OP.if_(VOID),
                    ...OP.get(20), ...OP.get(6), ...OP.i32_const(0), ...OP.get(5), ...OP.call(0),
                    ...OP.tee(18),
                    ...OP.get(21), ...OP.i32_gt_s,
                    ...OP.if_(VOID),
                      ...OP.get(18), ...OP.set(21),
                      ...OP.get(36), ...OP.set(19),
                      ...OP.i32_const(SCRATCH_PAIRS_BASE), ...OP.get(22), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                      ...OP.get(36), ...OP.i32_const(16), ...OP.i32_shl, ...OP.get(18), ...OP.i32_or,
                      ...OP.i32_store(0),
                      ...OP.get(22), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(22),
                      ...OP.get(18), ...OP.get(5), ...OP.i32_ge_s, ...OP.br_if(3),
                    ...OP.end,
                  ...OP.end,
                  ...OP.get(36), ...OP.get(35), ...OP.i32_add, ...OP.set(36),
                  ...OP.br(0),
                ...OP.end,
              ...OP.end,
            ...OP.end,

            // If this is a Run-Start (4 <= fRunLen < maxLen), probe HEAD_RUN1 (+1 byte) + 256K-bucket 2-byte HEAD_RUN and merge
            ...OP.get(8), ...OP.i32_const(4), ...OP.i32_ge_s,
            ...OP.get(8), ...OP.get(5), ...OP.i32_lt_s,
            ...OP.i32_and,
            ...OP.if_(VOID),
              ...OP.i32_const(0), ...OP.set(23), // cntRun = 0
              ...OP.get(8), ...OP.set(30), // rBest = fRunLen
              ...OP.i32_const(0), ...OP.set(26), // lastRunDist = 0

              // 1. O(1) direct head lookup in HEAD_RUN1 for closest (fRunLen + 1) match
              ...OP.get(8), ...OP.i32_const(16), ...OP.i32_shl,
              ...OP.get(6), ...OP.i32_load8_u(0), ...OP.i32_const(8), ...OP.i32_shl, ...OP.i32_or,
              ...OP.get(6), ...OP.get(8), ...OP.i32_add, ...OP.i32_load8_u(0), ...OP.i32_or,
              ...OP.i32_const(0x1e35a7bd), ...OP.i32_mul,
              ...OP.i32_const(14), ...OP.i32_shr_u, ...OP.i32_const(2), ...OP.i32_shl,
              ...OP.i32_const(HEAD_RUN1_BASE), ...OP.i32_add, ...OP.tee(10),
              ...OP.i32_load(0), ...OP.set(24),
              ...OP.get(10), ...OP.get(4), ...OP.i32_store(0),
              ...OP.get(24), ...OP.i32_const(0), ...OP.i32_ge_s,
              ...OP.if_(VOID),
                ...OP.get(4), ...OP.get(24), ...OP.i32_sub, ...OP.tee(19),
                ...OP.i32_const(32768), ...OP.i32_le_s,
                ...OP.if_(VOID),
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
                      ...OP.get(19), ...OP.set(26),
                      ...OP.i32_const(SCRATCH_RUN_BASE), ...OP.get(23), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                      ...OP.get(19), ...OP.i32_const(16), ...OP.i32_shl, ...OP.get(18), ...OP.i32_or,
                      ...OP.i32_store(0),
                      ...OP.get(23), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(23),
                    ...OP.end,
                  ...OP.end,
                ...OP.end,
              ...OP.end,

              // 2. 256K-bucket 2-byte-transition HEAD_RUN chain
              ...OP.get(8), ...OP.i32_const(8), ...OP.i32_shl, ...OP.get(6), ...OP.i32_load8_u(0), ...OP.i32_or,
              ...OP.get(6), ...OP.get(8), ...OP.i32_add, ...OP.i32_load16_u(0, 0), ...OP.i32_const(0x27d4eb2d), ...OP.i32_mul,
              ...OP.i32_xor, ...OP.i32_const(0x1e35a7bd), ...OP.i32_mul,
              ...OP.i32_const(14), ...OP.i32_shr_u, ...OP.i32_const(2), ...OP.i32_shl,
              ...OP.i32_const(HEAD_RUN_BASE), ...OP.i32_add, ...OP.tee(10),
              ...OP.i32_load(0), ...OP.set(24),
              ...OP.get(10), ...OP.get(4), ...OP.i32_store(0),
              ...OP.get(4), ...OP.i32_const(65535), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
              ...OP.get(24), ...OP.i32_store(CHAIN_RUN_BASE),

              ...OP.get(30), ...OP.get(5), ...OP.i32_lt_s,
              ...OP.if_(VOID),
                ...OP.get(2), ...OP.set(25),
                ...OP.block(VOID),
                  ...OP.loop(VOID),
                    ...OP.get(24), ...OP.i32_const(0), ...OP.i32_lt_s, ...OP.br_if(1),
                    ...OP.get(4), ...OP.get(24), ...OP.i32_sub, ...OP.tee(19),
                    ...OP.i32_const(32768), ...OP.i32_gt_s, ...OP.br_if(1),
                    ...OP.get(25), ...OP.i32_const(0), ...OP.i32_le_s, ...OP.br_if(1),

                    ...OP.get(19), ...OP.get(26), ...OP.i32_gt_s,
                    ...OP.if_(VOID),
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
                          ...OP.get(19), ...OP.set(26),
                          ...OP.i32_const(SCRATCH_RUN_BASE), ...OP.get(23), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                          ...OP.get(19), ...OP.i32_const(16), ...OP.i32_shl, ...OP.get(18), ...OP.i32_or,
                          ...OP.i32_store(0),
                          ...OP.get(23), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(23),
                          ...OP.get(18), ...OP.get(5), ...OP.i32_ge_s, ...OP.br_if(4),
                        ...OP.end,
                      ...OP.end,
                    ...OP.end,

                    ...OP.get(24), ...OP.i32_const(65535), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl,
                    ...OP.i32_load(CHAIN_RUN_BASE), ...OP.set(24),
                    ...OP.get(25), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(25),
                    ...OP.br(0),
                  ...OP.end,
                ...OP.end,
              ...OP.end,

              // Two-pointer Pareto merge of SCRATCH_PAIRS[0..cntBt-1] and SCRATCH_RUN[0..cntRun-1]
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
                    ...OP.i32_const(-1),
                  ...OP.end,
                  ...OP.set(28), // pa

                  ...OP.get(27), ...OP.get(23), ...OP.i32_lt_s,
                  ...OP.if_(I32),
                    ...OP.get(27), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(SCRATCH_RUN_BASE),
                  ...OP.else_,
                    ...OP.i32_const(-1),
                  ...OP.end,
                  ...OP.set(29), // pb

                  ...OP.get(28), ...OP.get(29), ...OP.i32_lt_u,
                  ...OP.if_(I32),
                    ...OP.get(26), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(26),
                    ...OP.get(28),
                  ...OP.else_,
                    ...OP.get(27), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(27),
                    ...OP.get(29),
                  ...OP.end,
                  ...OP.tee(28),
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
              ...OP.get(22), ...OP.i32_const(0), ...OP.i32_gt_s,
              ...OP.if_(VOID),
                ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                ...OP.i32_const(SCRATCH_PAIRS_BASE),
                ...OP.get(22), ...OP.i32_const(2), ...OP.i32_shl,
                ...OP.mem_copy,
                ...OP.get(3), ...OP.get(22), ...OP.i32_add, ...OP.set(3),
              ...OP.end,
            ...OP.end,

            // 2D Pareto Augmentation: pair horizontal matches (16 < d < rowLen) with exact 1-row vertical match (dist = rowLen)
            ...OP.get(35), ...OP.i32_const(0), ...OP.i32_gt_s,
            ...OP.get(4), ...OP.get(35), ...OP.i32_ge_s, ...OP.i32_and,
            ...OP.get(3), ...OP.i32_const(MAX_MATCH_PAIRS - 512), ...OP.i32_lt_s, ...OP.i32_and,
            ...OP.if_(VOID),
              ...OP.get(4), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(MATCH_OFF_BASE), ...OP.set(26), // mStart
              ...OP.get(3), ...OP.get(26), ...OP.i32_sub, ...OP.set(29), // cnt
              // Fast skip if cnt == 1 and first match already reaches maxLen with d <= 16 or d == rowLen!
              ...OP.i32_const(1), ...OP.set(34),
              ...OP.get(29), ...OP.i32_const(1), ...OP.i32_eq,
              ...OP.if_(VOID),
                ...OP.get(26), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(MATCH_PAIRS_BASE), ...OP.tee(27),
                ...OP.i32_const(0xffff), ...OP.i32_and, ...OP.get(5), ...OP.i32_eq,
                ...OP.if_(VOID),
                  ...OP.get(27), ...OP.i32_const(16), ...OP.i32_shr_u, ...OP.tee(19),
                  ...OP.i32_const(16), ...OP.i32_le_s,
                  ...OP.get(19), ...OP.get(35), ...OP.i32_eq,
                  ...OP.i32_or,
                  ...OP.if_(VOID),
                    ...OP.i32_const(0), ...OP.set(34),
                  ...OP.end,
                ...OP.end,
              ...OP.end,
              ...OP.get(34),
              ...OP.if_(VOID),
              ...OP.get(6), ...OP.get(35), ...OP.i32_sub, ...OP.tee(20),
              ...OP.i32_load16_u(0, 0), ...OP.get(6), ...OP.i32_load16_u(0, 0), ...OP.i32_eq,
              ...OP.if_(VOID),
                ...OP.get(20), ...OP.i32_load8_u(2), ...OP.get(6), ...OP.i32_load8_u(2), ...OP.i32_eq,
                ...OP.if_(VOID),
                  ...OP.get(20), ...OP.get(6), ...OP.i32_const(3), ...OP.get(5), ...OP.call(0), ...OP.set(21), // vLen
                  ...OP.get(29), ...OP.i32_const(0), ...OP.i32_gt_s,
                  ...OP.if_(VOID),
                    ...OP.i32_const(SCRATCH_PAIRS_BASE),
                    ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(26), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                    ...OP.get(29), ...OP.i32_const(2), ...OP.i32_shl,
                    ...OP.mem_copy,
                  ...OP.end,
                  ...OP.get(26), ...OP.set(3),
                  ...OP.i32_const(2), ...OP.set(30), // prevL = 2
                  ...OP.i32_const(0), ...OP.set(34), // emittedV = 0
                  ...OP.i32_const(0), ...OP.set(28), // idx = 0

                  ...OP.block(VOID),
                    ...OP.loop(VOID),
                      ...OP.get(28), ...OP.get(29), ...OP.i32_ge_s, ...OP.br_if(1),
                      ...OP.get(28), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(SCRATCH_PAIRS_BASE), ...OP.tee(27),
                      ...OP.i32_const(16), ...OP.i32_shr_u, ...OP.set(19), // d
                      ...OP.get(27), ...OP.i32_const(0xffff), ...OP.i32_and, ...OP.set(18), // l

                      ...OP.get(19), ...OP.get(35), ...OP.i32_lt_s,
                      ...OP.if_(VOID),
                        ...OP.get(19), ...OP.i32_const(12), ...OP.i32_gt_s,
                        ...OP.get(30), ...OP.get(21), ...OP.i32_lt_s, ...OP.i32_and,
                        ...OP.if_(VOID),
                          ...OP.get(18), ...OP.get(21), ...OP.i32_le_s,
                          ...OP.if_(VOID),
                            ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                            ...OP.get(27), ...OP.i32_store(0),
                            ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
                            ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                            ...OP.get(35), ...OP.i32_const(16), ...OP.i32_shl, ...OP.get(18), ...OP.i32_or, ...OP.i32_store(0),
                            ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
                            ...OP.get(18), ...OP.set(30),
                            ...OP.get(18), ...OP.get(21), ...OP.i32_eq, ...OP.if_(VOID), ...OP.i32_const(1), ...OP.set(34), ...OP.end,
                          ...OP.else_,
                            ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                            ...OP.get(19), ...OP.i32_const(16), ...OP.i32_shl, ...OP.get(21), ...OP.i32_or, ...OP.i32_store(0),
                            ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
                            ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                            ...OP.get(35), ...OP.i32_const(16), ...OP.i32_shl, ...OP.get(21), ...OP.i32_or, ...OP.i32_store(0),
                            ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
                            ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                            ...OP.get(27), ...OP.i32_store(0),
                            ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
                            ...OP.get(18), ...OP.set(30),
                            ...OP.i32_const(1), ...OP.set(34),
                          ...OP.end,
                        ...OP.else_,
                          ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                          ...OP.get(27), ...OP.i32_store(0),
                          ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
                          ...OP.get(18), ...OP.set(30),
                          ...OP.get(18), ...OP.get(21), ...OP.i32_ge_s, ...OP.if_(VOID), ...OP.i32_const(1), ...OP.set(34), ...OP.end,
                        ...OP.end,
                      ...OP.else_,
                        ...OP.get(19), ...OP.get(35), ...OP.i32_eq,
                        ...OP.if_(VOID),
                          ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                          ...OP.get(27), ...OP.i32_store(0),
                          ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
                          ...OP.get(18), ...OP.set(30),
                          ...OP.i32_const(1), ...OP.set(34),
                        ...OP.else_,
                          ...OP.get(34), ...OP.i32_eqz,
                          ...OP.if_(VOID),
                            ...OP.get(21), ...OP.get(18), ...OP.i32_le_s,
                            ...OP.if_(VOID),
                              ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                              ...OP.get(35), ...OP.i32_const(16), ...OP.i32_shl, ...OP.get(21), ...OP.i32_or, ...OP.i32_store(0),
                              ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
                              ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                              ...OP.get(27), ...OP.i32_store(0),
                              ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
                              ...OP.get(18), ...OP.set(30),
                              ...OP.i32_const(1), ...OP.set(34),
                            ...OP.end,
                          ...OP.else_,
                            ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                            ...OP.get(27), ...OP.i32_store(0),
                            ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
                            ...OP.get(18), ...OP.set(30),
                          ...OP.end,
                        ...OP.end,
                      ...OP.end,

                      ...OP.get(28), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(28),
                      ...OP.br(0),
                    ...OP.end,
                  ...OP.end,

                  ...OP.get(34), ...OP.i32_eqz,
                  ...OP.get(30), ...OP.get(21), ...OP.i32_lt_s, ...OP.i32_and,
                  ...OP.if_(VOID),
                    ...OP.i32_const(MATCH_PAIRS_BASE), ...OP.get(3), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                    ...OP.get(35), ...OP.i32_const(16), ...OP.i32_shl, ...OP.get(21), ...OP.i32_or, ...OP.i32_store(0),
                    ...OP.get(3), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(3),
                  ...OP.end,
                ...OP.end,
              ...OP.end,
              ...OP.end,
            ...OP.end,
            ...OP.end, // end isBpp258Interior else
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
  // Double-Mirrored 5-Level Sparse Table RMQ (zero `& 511` inner-loop masking) + WASM SIMD128 short-match vectorization!
  // Assumes local 6 holds (idx & 511) << 2
  const emitStRingUpdateAt = (): number[] => [
    ...OP.get(6), ...OP.get(7), ...OP.i32_store(ST_RING_BASE),
    ...OP.get(6), ...OP.get(7), ...OP.i32_store(ST_RING_BASE + 2048),

    ...OP.get(6),
    ...OP.get(7),
    ...OP.get(6), ...OP.i32_load(ST_RING_BASE + 4), ...OP.tee(25),
    ...OP.get(7), ...OP.get(25), ...OP.i32_lt_s, ...OP.select, ...OP.tee(24),
    ...OP.i32_store(ST_RING_BASE + 4096),
    ...OP.get(6), ...OP.get(24), ...OP.i32_store(ST_RING_BASE + 6144),

    ...OP.get(6),
    ...OP.get(24),
    ...OP.get(6), ...OP.i32_load(ST_RING_BASE + 4096 + 8), ...OP.tee(25),
    ...OP.get(24), ...OP.get(25), ...OP.i32_lt_s, ...OP.select, ...OP.tee(24),
    ...OP.i32_store(ST_RING_BASE + 8192),
    ...OP.get(6), ...OP.get(24), ...OP.i32_store(ST_RING_BASE + 10240),

    ...OP.get(6),
    ...OP.get(24),
    ...OP.get(6), ...OP.i32_load(ST_RING_BASE + 8192 + 16), ...OP.tee(25),
    ...OP.get(24), ...OP.get(25), ...OP.i32_lt_s, ...OP.select, ...OP.tee(24),
    ...OP.i32_store(ST_RING_BASE + 12288),
    ...OP.get(6), ...OP.get(24), ...OP.i32_store(ST_RING_BASE + 14336),

    ...OP.get(6),
    ...OP.get(24),
    ...OP.get(6), ...OP.i32_load(ST_RING_BASE + 12288 + 32), ...OP.tee(25),
    ...OP.get(24), ...OP.get(25), ...OP.i32_lt_s, ...OP.select, ...OP.tee(24),
    ...OP.i32_store(ST_RING_BASE + 16384),
    ...OP.get(6), ...OP.get(24), ...OP.i32_store(ST_RING_BASE + 18432),
  ];

  const emitSimdQuadLanes = (baseLen: number): number[] => {
    const out: number[] = [];
    for (let lane = 0; lane < 4; lane++) {
      out.push(
        ...OP.get(36), ...OP.i32x4_extract_lane(lane), ...OP.get(15), ...OP.i32_add, ...OP.tee(21),
        ...OP.get(7), ...OP.i32_lt_s,
        ...OP.if_(VOID),
          ...OP.get(21), ...OP.set(7),
          ...OP.get(13), ...OP.set(26),
          ...OP.i32_const(baseLen + lane), ...OP.set(27),
          ...OP.i32_const(baseLen + lane), ...OP.set(28),
        ...OP.end,
      );
    }
    return out;
  };

  const fnOptimalParseBackward = encodeFuncBody([[34, I32], [1, V128]], [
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

        ...emitStRingUpdateAt(),

        ...OP.get(2), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(2),
        ...OP.br(0),
      ...OP.end,
    ...OP.end,

    ...OP.get(1), ...OP.i32_const(1), ...OP.i32_sub, ...OP.tee(3),
    ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(BLOCK_STARTS_BASE), ...OP.set(4),
    ...OP.get(3), ...OP.i32_const(1280), ...OP.i32_mul, ...OP.i32_const(COST_TABLES_BASE), ...OP.i32_add, ...OP.set(5),
    ...OP.get(0), ...OP.set(31),
    ...OP.i32_const(0), ...OP.set(32),
    ...OP.i32_const(0), ...OP.set(34),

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
            ...OP.get(2), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(31),
            ...OP.i32_const(0), ...OP.set(34),
            ...OP.br(0),
          ...OP.end,
        ...OP.end,

        ...OP.get(2), ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl, ...OP.set(6),

        ...OP.get(5),
        ...OP.get(2), ...OP.i32_load8_u(RAW_BASE), ...OP.i32_const(2), ...OP.i32_shl,
        ...OP.i32_add, ...OP.i32_load(0),
        ...OP.get(6), ...OP.i32_load(ST_RING_BASE + 4),
        ...OP.i32_add, ...OP.set(7),
        ...OP.i32_const(0), ...OP.set(26),
        ...OP.i32_const(0), ...OP.set(19),

        ...OP.get(2), ...OP.i32_const(2), ...OP.i32_shl, ...OP.tee(22),
        ...OP.i32_load(MATCH_OFF_BASE), ...OP.set(9),
        ...OP.get(22), ...OP.i32_load(MATCH_OFF_BASE + 4), ...OP.set(10),

        // Generalized O(1) periodic-run fast skip for dist in 1..4, len == 258 (supports single or dual d=1/d=bpp pair!)
        ...OP.i32_const(0), ...OP.set(12),
        ...OP.get(9), ...OP.i32_const(1), ...OP.i32_add, ...OP.get(10), ...OP.i32_eq,
        ...OP.if_(VOID),
          ...OP.get(9), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(MATCH_PAIRS_BASE), ...OP.set(12),
        ...OP.else_,
          ...OP.get(9), ...OP.i32_const(2), ...OP.i32_add, ...OP.get(10), ...OP.i32_eq,
          ...OP.if_(VOID),
            ...OP.get(9), ...OP.i32_const(2), ...OP.i32_shl, ...OP.tee(24),
            ...OP.i32_load(MATCH_PAIRS_BASE), ...OP.set(20),
            ...OP.get(24), ...OP.i32_load(MATCH_PAIRS_BASE + 4), ...OP.set(21),
            ...OP.get(20), ...OP.i32_const(0xffff), ...OP.i32_and, ...OP.i32_const(258), ...OP.i32_eq,
            ...OP.get(21), ...OP.i32_const(0xffff), ...OP.i32_and, ...OP.i32_const(258), ...OP.i32_eq, ...OP.i32_and,
            ...OP.get(20), ...OP.i32_const(16), ...OP.i32_shr_u, ...OP.tee(23), ...OP.i32_const(4), ...OP.i32_le_s, ...OP.i32_and,
            ...OP.get(21), ...OP.i32_const(16), ...OP.i32_shr_u, ...OP.tee(25), ...OP.i32_const(4), ...OP.i32_le_s, ...OP.i32_and,
            ...OP.if_(VOID),
              ...OP.get(21), ...OP.get(20),
              ...OP.get(5), ...OP.get(25), ...OP.i32_const(1), ...OP.i32_sub, ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add, ...OP.i32_load(1152),
              ...OP.get(5), ...OP.get(23), ...OP.i32_const(1), ...OP.i32_sub, ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add, ...OP.i32_load(1152),
              ...OP.i32_le_s,
              ...OP.select, ...OP.set(12),
            ...OP.end,
          ...OP.end,
        ...OP.end,

        ...OP.get(12),
        ...OP.if_(VOID),
          ...OP.get(12), ...OP.i32_const(0xffff), ...OP.i32_and, ...OP.i32_const(258), ...OP.i32_eq,
          ...OP.get(12), ...OP.i32_const(16), ...OP.i32_shr_u, ...OP.tee(35),
          ...OP.i32_const(4), ...OP.i32_le_s,
          ...OP.i32_and,
          ...OP.if_(VOID),
            ...OP.get(12), ...OP.get(34), ...OP.i32_eq,
            ...OP.if_(VOID),
              ...OP.get(31), ...OP.get(2), ...OP.i32_sub, ...OP.i32_const(276), ...OP.i32_ge_s,
              ...OP.if_(VOID),
                ...OP.get(2), ...OP.get(35), ...OP.i32_add, ...OP.i32_const(2), ...OP.i32_shl,
                ...OP.i32_load(CHOICE_BASE), ...OP.get(12), ...OP.i32_eq,
                ...OP.get(2), ...OP.get(35), ...OP.i32_const(1), ...OP.i32_shl, ...OP.i32_add, ...OP.i32_const(2), ...OP.i32_shl,
                ...OP.i32_load(CHOICE_BASE), ...OP.get(12), ...OP.i32_eq,
                ...OP.i32_and,
                ...OP.if_(VOID),
                  ...OP.get(5), ...OP.get(35), ...OP.i32_const(1), ...OP.i32_sub, ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                  ...OP.i32_load(1152),
                  ...OP.get(5), ...OP.i32_load(1024 + 28 * 4),
                  ...OP.i32_add,
                  ...OP.get(6), ...OP.i32_load(ST_RING_BASE + 1032),
                  ...OP.i32_add, ...OP.tee(21),
                  ...OP.get(7), ...OP.i32_lt_s,
                  ...OP.if_(VOID),
                    ...OP.get(21), ...OP.set(7),
                    ...OP.get(22), ...OP.get(12), ...OP.i32_store(CHOICE_BASE),
                  ...OP.else_,
                    ...OP.get(22), ...OP.i32_const(1), ...OP.i32_store(CHOICE_BASE),
                  ...OP.end,
                  ...OP.get(6), ...OP.get(7), ...OP.i32_store(ST_RING_BASE),
                  ...OP.get(6), ...OP.get(7), ...OP.i32_store(ST_RING_BASE + 2048),
                  ...OP.i32_const(1), ...OP.set(32),
                  ...OP.get(2), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(2),
                  ...OP.br(5),
                ...OP.end,
              ...OP.end,
            ...OP.else_,
              ...OP.get(12), ...OP.set(34),
              ...OP.get(2), ...OP.set(31),
            ...OP.end,
          ...OP.else_,
            ...OP.i32_const(0), ...OP.set(34),
            ...OP.get(2), ...OP.set(31),
          ...OP.end,
        ...OP.else_,
          ...OP.i32_const(0), ...OP.set(34),
          ...OP.get(2), ...OP.set(31),
        ...OP.end,

        ...OP.get(32),
        ...OP.if_(VOID),
          ...OP.get(7), ...OP.set(21),
          ...OP.get(2), ...OP.i32_const(296), ...OP.i32_add, ...OP.set(33),
          ...OP.block(VOID),
            ...OP.loop(VOID),
              ...OP.get(33), ...OP.get(2), ...OP.i32_le_s, ...OP.br_if(1),
              ...OP.get(33), ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl, ...OP.tee(6),
              ...OP.i32_load(ST_RING_BASE), ...OP.set(7),
              ...emitStRingUpdateAt(),
              ...OP.get(33), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(33),
              ...OP.br(0),
            ...OP.end,
          ...OP.end,
          ...OP.get(2), ...OP.i32_const(511), ...OP.i32_and, ...OP.i32_const(2), ...OP.i32_shl, ...OP.set(6),
          ...OP.get(21), ...OP.set(7),
          ...OP.i32_const(0), ...OP.set(32),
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

              // Equal-length pair selection: choose cheaper block-Huffman distance (tie-break d2 <= 4 for d1->d_bpp collapse!)
              ...OP.get(9), ...OP.i32_const(1), ...OP.i32_add, ...OP.tee(20),
              ...OP.get(10), ...OP.i32_lt_s,
              ...OP.if_(VOID),
                ...OP.get(20), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(MATCH_PAIRS_BASE), ...OP.tee(21),
                ...OP.i32_const(0xffff), ...OP.i32_and, ...OP.get(14), ...OP.i32_eq,
                ...OP.if_(VOID),
                  ...OP.get(20), ...OP.set(9),
                  ...OP.get(21), ...OP.i32_const(16), ...OP.i32_shr_u, ...OP.tee(22),
                  ...OP.i32_load8_u(DIST_LUT_BASE), ...OP.i32_const(2), ...OP.i32_shl,
                  ...OP.get(5), ...OP.i32_add, ...OP.i32_load(1152), ...OP.tee(23),
                  ...OP.get(15), ...OP.i32_lt_s,
                  ...OP.get(23), ...OP.get(15), ...OP.i32_eq,
                  ...OP.get(22), ...OP.i32_const(4), ...OP.i32_le_s, ...OP.i32_and,
                  ...OP.i32_or,
                  ...OP.if_(VOID),
                    ...OP.get(22), ...OP.set(13),
                    ...OP.get(23), ...OP.set(15),
                  ...OP.end,
                ...OP.end,
              ...OP.end,

              ...OP.get(11), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(16),

              // SIMD128 fast quad 1: lengths 3, 4, 5, 6 in one vector op
              ...OP.get(16), ...OP.i32_const(3), ...OP.i32_eq,
              ...OP.get(14), ...OP.i32_const(6), ...OP.i32_ge_s, ...OP.i32_and,
              ...OP.if_(VOID),
                ...OP.get(5), ...OP.v128_load(1024, 2),
                ...OP.get(6), ...OP.v128_load(ST_RING_BASE + 12, 2),
                ...OP.i32x4_add, ...OP.tee(36),
                ...OP.get(7), ...OP.get(15), ...OP.i32_sub, ...OP.i32x4_splat,
                ...OP.i32x4_lt_s, ...OP.v128_any_true,
                ...OP.if_(VOID),
                  ...emitSimdQuadLanes(3),
                ...OP.end,
                ...OP.i32_const(7), ...OP.set(16),
              ...OP.end,

              // SIMD128 fast quad 2: lengths 7, 8, 9, 10 in one vector op
              ...OP.get(16), ...OP.i32_const(7), ...OP.i32_eq,
              ...OP.get(14), ...OP.i32_const(10), ...OP.i32_ge_s, ...OP.i32_and,
              ...OP.if_(VOID),
                ...OP.get(5), ...OP.v128_load(1040, 2),
                ...OP.get(6), ...OP.v128_load(ST_RING_BASE + 28, 2),
                ...OP.i32x4_add, ...OP.tee(36),
                ...OP.get(7), ...OP.get(15), ...OP.i32_sub, ...OP.i32x4_splat,
                ...OP.i32x4_lt_s, ...OP.v128_any_true,
                ...OP.if_(VOID),
                  ...emitSimdQuadLanes(7),
                ...OP.end,
                ...OP.i32_const(11), ...OP.set(16),
              ...OP.end,

              // Scalar remainder for partial short lengths <= 10 (at most 3 iterations, zero `& 511`)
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
                    ...OP.get(6), ...OP.get(16), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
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

              // Length buckets 11..258 via Double-Mirrored Sparse Table (zero `& 511`)
              ...OP.block(VOID),
                ...OP.loop(VOID),
                  ...OP.get(16), ...OP.get(14), ...OP.i32_gt_s, ...OP.br_if(1),

                  ...OP.get(16), ...OP.i32_load8_u(LEN_CODE_LUT_BASE), ...OP.tee(18),
                  ...OP.i32_const(2), ...OP.i32_shl, ...OP.tee(22),
                  ...OP.i32_load(LEN_END_LUT_BASE), ...OP.tee(30),
                  ...OP.get(14),
                  ...OP.get(30), ...OP.get(14), ...OP.i32_lt_s,
                  ...OP.select, ...OP.set(17),

                  ...OP.get(16), ...OP.get(22), ...OP.i32_load(LEN_BASE_LUT_BASE), ...OP.i32_eq,
                  ...OP.get(17), ...OP.get(30), ...OP.i32_eq,
                  ...OP.i32_and,
                  ...OP.if_(I32),
                    ...OP.get(22), ...OP.i32_load(LEN_ST_OFF_LUT_BASE), ...OP.tee(20),
                    ...OP.i32_const(0), ...OP.i32_ge_s,
                    ...OP.if_(I32),
                      ...OP.get(6), ...OP.get(16), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                      ...OP.get(20), ...OP.i32_add, ...OP.i32_load(ST_RING_BASE),
                    ...OP.else_,
                      // Exact width-32 (lc in 24..26 -> +64) or width-31 (lc == 27 -> +60) bucket
                      ...OP.get(6), ...OP.get(16), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add, ...OP.tee(24),
                      ...OP.i32_load(ST_RING_BASE + 16384), ...OP.set(25),
                      ...OP.get(24),
                      ...OP.i32_const(60), ...OP.i32_const(64),
                      ...OP.get(18), ...OP.i32_const(27), ...OP.i32_eq, ...OP.select,
                      ...OP.i32_add, ...OP.i32_load(ST_RING_BASE + 16384), ...OP.set(24),
                      ...OP.get(25), ...OP.get(24),
                      ...OP.get(25), ...OP.get(24), ...OP.i32_lt_s, ...OP.select,
                    ...OP.end,
                  ...OP.else_,
                    ...OP.get(17), ...OP.get(16), ...OP.i32_sub, ...OP.i32_const(1), ...OP.i32_add, ...OP.set(19),
                    ...OP.i32_const(31), ...OP.get(19), ...OP.i32_clz, ...OP.i32_sub, ...OP.set(20),
                    ...OP.i32_const(4), ...OP.get(20), ...OP.get(20), ...OP.i32_const(4), ...OP.i32_gt_s, ...OP.select, ...OP.tee(20),
                    ...OP.i32_const(12), ...OP.i32_shl, ...OP.get(6), ...OP.i32_add, ...OP.tee(22),

                    ...OP.get(16), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
                    ...OP.i32_load(ST_RING_BASE), ...OP.set(24),

                    ...OP.get(22),
                    ...OP.get(17), ...OP.i32_const(1), ...OP.i32_add,
                    ...OP.i32_const(1), ...OP.get(20), ...OP.i32_shl, ...OP.i32_sub,
                    ...OP.i32_const(2), ...OP.i32_shl,
                    ...OP.i32_add, ...OP.i32_load(ST_RING_BASE), ...OP.set(25),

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
              ...OP.get(6), ...OP.get(16), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_add,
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

        ...emitStRingUpdateAt(),

        ...OP.get(2), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(2),
        ...OP.br(0),
      ...OP.end,
    ...OP.end,

    ...OP.get(7),
  ]);

  // Function 5: extractTokens(n: i32) -> i32
  // Packs CHOICE_BASE[0..n-1] into TOKENS_BASE / TOK_OFF_BASE and computes LIT_FREQ_OUT_BASE / DIST_FREQ_OUT_BASE in WASM
  const fnExtractTokens = encodeFuncBody([[5, I32]], [
    ...OP.i32_const(LIT_FREQ_OUT_BASE), ...OP.i32_const(0), ...OP.i32_const(1152), ...OP.mem_fill,
    ...OP.i32_const(DIST_FREQ_OUT_BASE), ...OP.i32_const(0), ...OP.i32_const(128), ...OP.mem_fill,
    ...OP.i32_const(0), ...OP.set(1), // pos = 0
    ...OP.i32_const(0), ...OP.set(2), // cnt = 0
    ...OP.block(VOID),
      ...OP.loop(VOID),
        ...OP.get(1), ...OP.get(0), ...OP.i32_ge_s, ...OP.br_if(1),
        ...OP.get(1), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(CHOICE_BASE), ...OP.set(3), // c
        ...OP.get(2), ...OP.i32_const(2), ...OP.i32_shl, ...OP.tee(5),
        ...OP.get(3), ...OP.i32_store(TOKENS_BASE),
        ...OP.get(5), ...OP.get(1), ...OP.i32_store(TOK_OFF_BASE),
        ...OP.get(2), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(2),

        ...OP.get(3), ...OP.i32_const(16), ...OP.i32_shr_u, ...OP.tee(4),
        ...OP.i32_eqz,
        ...OP.if_(VOID),
          ...OP.get(1), ...OP.i32_load8_u(RAW_BASE), ...OP.i32_const(2), ...OP.i32_shl,
          ...OP.i32_const(LIT_FREQ_OUT_BASE), ...OP.i32_add, ...OP.tee(5),
          ...OP.get(5), ...OP.i32_load(0), ...OP.i32_const(1), ...OP.i32_add, ...OP.i32_store(0),
          ...OP.get(1), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(1),
        ...OP.else_,
          ...OP.get(3), ...OP.i32_const(0xffff), ...OP.i32_and, ...OP.tee(5),
          ...OP.i32_load8_u(LEN_CODE_LUT_BASE), ...OP.i32_const(257), ...OP.i32_add, ...OP.i32_const(2), ...OP.i32_shl,
          ...OP.i32_const(LIT_FREQ_OUT_BASE), ...OP.i32_add, ...OP.tee(3),
          ...OP.get(3), ...OP.i32_load(0), ...OP.i32_const(1), ...OP.i32_add, ...OP.i32_store(0),

          ...OP.get(4), ...OP.i32_load8_u(DIST_LUT_BASE), ...OP.i32_const(2), ...OP.i32_shl,
          ...OP.i32_const(DIST_FREQ_OUT_BASE), ...OP.i32_add, ...OP.tee(3),
          ...OP.get(3), ...OP.i32_load(0), ...OP.i32_const(1), ...OP.i32_add, ...OP.i32_store(0),

          ...OP.get(1), ...OP.get(5), ...OP.i32_add, ...OP.set(1),
        ...OP.end,
        ...OP.br(0),
      ...OP.end,
    ...OP.end,
    ...OP.get(2), ...OP.i32_const(2), ...OP.i32_shl, ...OP.get(0), ...OP.i32_store(TOK_OFF_BASE),
    ...OP.i32_const(LIT_FREQ_OUT_BASE + 256 * 4), ...OP.i32_const(1), ...OP.i32_store(0),
    ...OP.get(2),
  ]);

  // Function 6: buildDistanceChains(n: i32) -> void
  // Precomputes flat PREV3_BASE[0..n-1] and PREV4_BASE[0..n-1] for O(1) distance concentration passes
  const fnBuildDistanceChains = encodeFuncBody([[5, I32]], [
    ...OP.i32_const(HEAD3_BASE), ...OP.i32_const(0xff), ...OP.i32_const(1048576), ...OP.mem_fill,
    ...OP.i32_const(HEAD4_BASE), ...OP.i32_const(0xff), ...OP.i32_const(1048576), ...OP.mem_fill,
    ...OP.i32_const(0), ...OP.set(1), // i = 0
    ...OP.block(VOID),
      ...OP.loop(VOID),
        ...OP.get(1), ...OP.get(0), ...OP.i32_ge_s, ...OP.br_if(1),
        ...OP.i32_const(RAW_BASE), ...OP.get(1), ...OP.i32_add, ...OP.tee(2),

        ...OP.i32_load16_u(0, 0),
        ...OP.get(2), ...OP.i32_load8_u(2), ...OP.i32_const(16), ...OP.i32_shl, ...OP.i32_or,
        ...OP.i32_const(0x1e35a7bd), ...OP.i32_mul, ...OP.i32_const(14), ...OP.i32_shr_u,
        ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_const(HEAD3_BASE), ...OP.i32_add, ...OP.tee(3),
        ...OP.i32_load(0), ...OP.set(4),
        ...OP.get(3), ...OP.get(1), ...OP.i32_store(0),
        ...OP.get(1), ...OP.i32_const(2), ...OP.i32_shl, ...OP.tee(5),
        ...OP.get(4), ...OP.i32_store(PREV3_BASE),

        ...OP.get(2), ...OP.i32_load(0, 0),
        ...OP.i32_const(0x1e35a7bd), ...OP.i32_mul, ...OP.i32_const(14), ...OP.i32_shr_u,
        ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_const(HEAD4_BASE), ...OP.i32_add, ...OP.tee(3),
        ...OP.i32_load(0), ...OP.set(4),
        ...OP.get(3), ...OP.get(1), ...OP.i32_store(0),
        ...OP.get(5), ...OP.get(4), ...OP.i32_store(PREV4_BASE),

        ...OP.get(1), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(1),
        ...OP.br(0),
      ...OP.end,
    ...OP.end,
  ]);

  // Function 7: reselectDistances(n: i32, tokCount: i32, numBlocks: i32, rowLen: i32) -> i32
  const emitBetterDistCond = (): number[] => [
    ...OP.get(14), ...OP.i32_lt_s,
    ...OP.get(21), ...OP.get(14), ...OP.i32_eq,
    ...OP.get(20), ...OP.get(13), ...OP.i32_eq, ...OP.i32_eqz, ...OP.i32_and,
    ...OP.get(24), ...OP.get(23), ...OP.i32_add, ...OP.i32_load(0),
    ...OP.get(15), ...OP.i32_const(1), ...OP.i32_shl, ...OP.i32_gt_s, ...OP.i32_and,
    ...OP.i32_or,
  ];

  const fnReselectDistances = encodeFuncBody([[24, I32]], [
    ...OP.i32_const(0), ...OP.set(5), // b = 0
    ...OP.i32_const(0), ...OP.set(6), // t = 0
    ...OP.i32_const(0), ...OP.set(7), // changed = 0
    ...OP.i32_const(BLK_DCOST_BASE), ...OP.set(22),
    ...OP.i32_const(BLK_DFREQ_BASE), ...OP.set(23),

    ...OP.block(VOID),
      ...OP.loop(VOID),
        ...OP.get(6), ...OP.get(1), ...OP.i32_ge_s, ...OP.br_if(1),

        // Advance block index b while b + 1 < numBlocks && t >= BLK_END_TOK[b]
        ...OP.block(VOID),
          ...OP.loop(VOID),
            ...OP.get(5), ...OP.i32_const(1), ...OP.i32_add, ...OP.get(2), ...OP.i32_ge_s, ...OP.br_if(1),
            ...OP.get(6),
            ...OP.get(5), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(BLK_END_TOK_BASE),
            ...OP.i32_lt_s, ...OP.br_if(1),
            ...OP.get(5), ...OP.i32_const(1), ...OP.i32_add, ...OP.tee(5),
            ...OP.i32_const(7), ...OP.i32_shl, ...OP.tee(24),
            ...OP.i32_const(BLK_DCOST_BASE), ...OP.i32_add, ...OP.set(22),
            ...OP.get(24), ...OP.i32_const(BLK_DFREQ_BASE), ...OP.i32_add, ...OP.set(23),
            ...OP.br(0),
          ...OP.end,
        ...OP.end,

        // Check if match token in active Dynamic block and its distance bucket can possibly improve (`canImpMask`)
        ...OP.get(6), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(TOKENS_BASE), ...OP.tee(9),
        ...OP.i32_const(16), ...OP.i32_shr_u, ...OP.tee(10),
        ...OP.i32_const(0), ...OP.i32_gt_s,
        ...OP.get(22), ...OP.i32_load(0), ...OP.i32_const(0), ...OP.i32_ge_s,
        ...OP.i32_and,
        ...OP.if_(VOID),
          ...OP.get(10), ...OP.i32_load8_u(DIST_LUT_BASE), ...OP.set(13), // bestDc
          ...OP.get(22), ...OP.i32_load(120), ...OP.get(13), ...OP.i32_shr_u, ...OP.i32_const(1), ...OP.i32_and,
          ...OP.if_(VOID),
          ...OP.get(6), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(TOK_OFF_BASE), ...OP.set(8), // pPos
          ...OP.get(9), ...OP.i32_const(0xffff), ...OP.i32_and, ...OP.set(11), // len
          ...OP.get(10), ...OP.set(12), // bestD = d
          ...OP.get(13), ...OP.i32_const(2), ...OP.i32_shl, ...OP.tee(24),
          ...OP.get(22), ...OP.i32_add, ...OP.i32_load(0), ...OP.set(14), // bestC
          ...OP.get(24), ...OP.get(23), ...OP.i32_add, ...OP.i32_load(0), ...OP.set(15), // bestF

          // 1. Probe exact vertical row multiples candD = k * rowLen (guaranteed no chain overflow!)
          ...OP.get(3), ...OP.i32_const(0), ...OP.i32_gt_s,
          ...OP.if_(VOID),
            ...OP.get(3), ...OP.set(16), // candD = rowLen
            ...OP.block(VOID),
              ...OP.loop(VOID),
                ...OP.get(16), ...OP.i32_const(32768), ...OP.i32_gt_s, ...OP.br_if(1),
                ...OP.get(16), ...OP.get(8), ...OP.i32_gt_s, ...OP.br_if(1),

                ...OP.get(16), ...OP.i32_load8_u(DIST_LUT_BASE), ...OP.tee(20),
                ...OP.i32_const(2), ...OP.i32_shl, ...OP.tee(24),
                ...OP.get(22), ...OP.i32_add, ...OP.i32_load(0), ...OP.tee(21),
                ...emitBetterDistCond(),
                ...OP.if_(VOID),
                  ...OP.get(8), ...OP.get(16), ...OP.i32_sub, ...OP.set(17), // q
                  ...OP.i32_const(RAW_BASE), ...OP.get(17), ...OP.i32_add, ...OP.get(11), ...OP.i32_add, ...OP.i32_const(1), ...OP.i32_sub, ...OP.i32_load8_u(0),
                  ...OP.i32_const(RAW_BASE), ...OP.get(8), ...OP.i32_add, ...OP.get(11), ...OP.i32_add, ...OP.i32_const(1), ...OP.i32_sub, ...OP.i32_load8_u(0),
                  ...OP.i32_eq,
                  ...OP.if_(VOID),
                    ...OP.i32_const(RAW_BASE), ...OP.get(17), ...OP.i32_add,
                    ...OP.i32_const(RAW_BASE), ...OP.get(8), ...OP.i32_add,
                    ...OP.i32_const(0), ...OP.get(11), ...OP.call(0),
                    ...OP.get(11), ...OP.i32_eq,
                    ...OP.if_(VOID),
                      ...OP.get(16), ...OP.set(12),
                      ...OP.get(20), ...OP.set(13),
                      ...OP.get(21), ...OP.set(14),
                      ...OP.get(20), ...OP.i32_const(2), ...OP.i32_shl, ...OP.get(23), ...OP.i32_add, ...OP.i32_load(0), ...OP.set(15),
                    ...OP.end,
                  ...OP.end,
                ...OP.end,

                ...OP.get(16), ...OP.get(3), ...OP.i32_add, ...OP.set(16),
                ...OP.br(0),
              ...OP.end,
            ...OP.end,
          ...OP.end,

          // 2. Probe 256K-bucket 3-byte (len == 3) or 4-byte (len >= 4) chain
          ...OP.get(8), ...OP.i32_const(32768), ...OP.i32_sub, ...OP.tee(19),
          ...OP.i32_const(0),
          ...OP.get(19), ...OP.i32_const(0), ...OP.i32_gt_s,
          ...OP.select, ...OP.set(19), // minQ

          ...OP.get(11), ...OP.i32_const(3), ...OP.i32_eq,
          ...OP.if_(VOID),
            ...OP.get(8), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(PREV3_BASE), ...OP.set(17),
            ...OP.i32_const(384), ...OP.set(18),
            ...OP.block(VOID),
              ...OP.loop(VOID),
                ...OP.get(17), ...OP.get(19), ...OP.i32_lt_s, ...OP.br_if(1),
                ...OP.get(18), ...OP.i32_const(0), ...OP.i32_le_s, ...OP.br_if(1),
                ...OP.get(18), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(18),

                ...OP.get(8), ...OP.get(17), ...OP.i32_sub, ...OP.tee(16),
                ...OP.i32_load8_u(DIST_LUT_BASE), ...OP.tee(20),
                ...OP.i32_const(2), ...OP.i32_shl, ...OP.tee(24),
                ...OP.get(22), ...OP.i32_add, ...OP.i32_load(0), ...OP.tee(21),
                ...emitBetterDistCond(),
                ...OP.if_(VOID),
                  ...OP.i32_const(RAW_BASE), ...OP.get(17), ...OP.i32_add, ...OP.i32_load16_u(0, 0),
                  ...OP.i32_const(RAW_BASE), ...OP.get(8), ...OP.i32_add, ...OP.i32_load16_u(0, 0),
                  ...OP.i32_eq,
                  ...OP.if_(VOID),
                    ...OP.i32_const(RAW_BASE), ...OP.get(17), ...OP.i32_add, ...OP.i32_load8_u(2),
                    ...OP.i32_const(RAW_BASE), ...OP.get(8), ...OP.i32_add, ...OP.i32_load8_u(2),
                    ...OP.i32_eq,
                    ...OP.if_(VOID),
                      ...OP.get(16), ...OP.set(12),
                      ...OP.get(20), ...OP.set(13),
                      ...OP.get(21), ...OP.set(14),
                      ...OP.get(20), ...OP.i32_const(2), ...OP.i32_shl, ...OP.get(23), ...OP.i32_add, ...OP.i32_load(0), ...OP.set(15),
                    ...OP.end,
                  ...OP.end,
                ...OP.end,

                ...OP.get(17), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(PREV3_BASE), ...OP.set(17),
                ...OP.br(0),
              ...OP.end,
            ...OP.end,
          ...OP.else_,
            ...OP.get(8), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(PREV4_BASE), ...OP.set(17),
            ...OP.i32_const(512), ...OP.set(18),
            ...OP.block(VOID),
              ...OP.loop(VOID),
                ...OP.get(17), ...OP.get(19), ...OP.i32_lt_s, ...OP.br_if(1),
                ...OP.get(18), ...OP.i32_const(0), ...OP.i32_le_s, ...OP.br_if(1),
                ...OP.get(18), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(18),

                ...OP.get(8), ...OP.get(17), ...OP.i32_sub, ...OP.tee(16),
                ...OP.i32_load8_u(DIST_LUT_BASE), ...OP.tee(20),
                ...OP.i32_const(2), ...OP.i32_shl, ...OP.tee(24),
                ...OP.get(22), ...OP.i32_add, ...OP.i32_load(0), ...OP.tee(21),
                ...emitBetterDistCond(),
                ...OP.if_(VOID),
                  ...OP.i32_const(RAW_BASE), ...OP.get(17), ...OP.i32_add, ...OP.get(11), ...OP.i32_add, ...OP.i32_const(1), ...OP.i32_sub, ...OP.i32_load8_u(0),
                  ...OP.i32_const(RAW_BASE), ...OP.get(8), ...OP.i32_add, ...OP.get(11), ...OP.i32_add, ...OP.i32_const(1), ...OP.i32_sub, ...OP.i32_load8_u(0),
                  ...OP.i32_eq,
                  ...OP.if_(VOID),
                    ...OP.i32_const(RAW_BASE), ...OP.get(17), ...OP.i32_add,
                    ...OP.i32_const(RAW_BASE), ...OP.get(8), ...OP.i32_add,
                    ...OP.i32_const(0), ...OP.get(11), ...OP.call(0),
                    ...OP.get(11), ...OP.i32_eq,
                    ...OP.if_(VOID),
                      ...OP.get(16), ...OP.set(12),
                      ...OP.get(20), ...OP.set(13),
                      ...OP.get(21), ...OP.set(14),
                      ...OP.get(20), ...OP.i32_const(2), ...OP.i32_shl, ...OP.get(23), ...OP.i32_add, ...OP.i32_load(0), ...OP.set(15),
                    ...OP.end,
                  ...OP.end,
                ...OP.end,

                ...OP.get(17), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(PREV4_BASE), ...OP.set(17),
                ...OP.br(0),
              ...OP.end,
            ...OP.end,

            // 2b. Tail 4-gram chain PREV4[pPos + len - 4] bypasses long zero-run head collisions across the full 32 KiB window!
            ...OP.get(11), ...OP.i32_const(5), ...OP.i32_ge_s,
            ...OP.if_(VOID),
              ...OP.get(11), ...OP.i32_const(4), ...OP.i32_sub, ...OP.tee(25), // tailShift
              ...OP.get(19), ...OP.i32_add, ...OP.set(26), // minQTail = minQ + tailShift
              ...OP.get(8), ...OP.get(25), ...OP.i32_add, ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(PREV4_BASE), ...OP.set(17), // qTail
              ...OP.i32_const(256), ...OP.set(18),
              ...OP.block(VOID),
                ...OP.loop(VOID),
                  ...OP.get(17), ...OP.get(26), ...OP.i32_lt_s, ...OP.br_if(1),
                  ...OP.get(18), ...OP.i32_const(0), ...OP.i32_le_s, ...OP.br_if(1),
                  ...OP.get(18), ...OP.i32_const(1), ...OP.i32_sub, ...OP.set(18),

                  ...OP.get(17), ...OP.get(25), ...OP.i32_sub, ...OP.set(27), // q = qTail - tailShift
                  ...OP.get(8), ...OP.get(27), ...OP.i32_sub, ...OP.tee(16), // candD = pPos - q
                  ...OP.i32_load8_u(DIST_LUT_BASE), ...OP.tee(20),
                  ...OP.i32_const(2), ...OP.i32_shl, ...OP.tee(24),
                  ...OP.get(22), ...OP.i32_add, ...OP.i32_load(0), ...OP.tee(21),
                  ...emitBetterDistCond(),
                  ...OP.if_(VOID),
                    ...OP.i32_const(RAW_BASE), ...OP.get(27), ...OP.i32_add, ...OP.i32_load8_u(0),
                    ...OP.i32_const(RAW_BASE), ...OP.get(8), ...OP.i32_add, ...OP.i32_load8_u(0),
                    ...OP.i32_eq,
                    ...OP.if_(VOID),
                      ...OP.i32_const(RAW_BASE), ...OP.get(27), ...OP.i32_add,
                      ...OP.i32_const(RAW_BASE), ...OP.get(8), ...OP.i32_add,
                      ...OP.i32_const(0), ...OP.get(11), ...OP.call(0),
                      ...OP.get(11), ...OP.i32_eq,
                      ...OP.if_(VOID),
                        ...OP.get(16), ...OP.set(12),
                        ...OP.get(20), ...OP.set(13),
                        ...OP.get(21), ...OP.set(14),
                        ...OP.get(20), ...OP.i32_const(2), ...OP.i32_shl, ...OP.get(23), ...OP.i32_add, ...OP.i32_load(0), ...OP.set(15),
                      ...OP.end,
                    ...OP.end,
                  ...OP.end,

                  ...OP.get(17), ...OP.i32_const(2), ...OP.i32_shl, ...OP.i32_load(PREV4_BASE), ...OP.set(17),
                  ...OP.br(0),
                ...OP.end,
              ...OP.end,
            ...OP.end,
          ...OP.end,

          ...OP.get(12), ...OP.get(10), ...OP.i32_eq, ...OP.i32_eqz,
          ...OP.if_(VOID),
            ...OP.get(6), ...OP.i32_const(2), ...OP.i32_shl,
            ...OP.get(12), ...OP.i32_const(16), ...OP.i32_shl, ...OP.get(11), ...OP.i32_or,
            ...OP.i32_store(TOKENS_BASE),
            ...OP.get(7), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(7),
          ...OP.end,
          ...OP.end,
        ...OP.end,

        ...OP.get(6), ...OP.i32_const(1), ...OP.i32_add, ...OP.set(6),
        ...OP.br(0),
      ...OP.end,
    ...OP.end,

    ...OP.get(7),
  ]);

  const typeSec = section(1, [
    8,
    0x60, 4, I32, I32, I32, I32, 1, I32, // 0: matchLen
    0x60, 3, I32, I32, I32, 0,           // 1: precomputeFilters
    0x60, 2, I32, I32, 0,                // 2: assembleRaw
    0x60, 3, I32, I32, I32, 1, I32,      // 3: findAllMatches(n, maxBtSteps, maxRunSteps)
    0x60, 2, I32, I32, 1, I32,           // 4: optimalParseBackward(n, numBlocks)
    0x60, 1, I32, 1, I32,                // 5: extractTokens(n)
    0x60, 1, I32, 0,                     // 6: buildDistanceChains(n)
    0x60, 4, I32, I32, I32, I32, 1, I32, // 7: reselectDistances(n, tokCount, numBlocks, rowLen)
  ]);

  const importSec = section(2, [
    1,
    ...strBytes('env'),
    ...strBytes('memory'),
    0x02, 0x00, ...uleb(WASM_PAGES),
  ]);

  const funcSec = section(3, [8, 0, 1, 2, 3, 4, 5, 6, 7]);

  const exportSec = section(7, [
    7,
    ...strBytes('precomputeFilters'), 0x00, 1,
    ...strBytes('assembleRaw'), 0x00, 2,
    ...strBytes('findAllMatches'), 0x00, 3,
    ...strBytes('optimalParseBackward'), 0x00, 4,
    ...strBytes('extractTokens'), 0x00, 5,
    ...strBytes('buildDistanceChains'), 0x00, 6,
    ...strBytes('reselectDistances'), 0x00, 7,
  ]);

  const codeSec = section(10, [
    8,
    ...fnMatchLen,
    ...fnPrecomputeFilters,
    ...fnAssembleRaw,
    ...fnFindAllMatches,
    ...fnOptimalParseBackward,
    ...fnExtractTokens,
    ...fnBuildDistanceChains,
    ...fnReselectDistances,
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
  extractTokens(n: number): number;
  buildDistanceChains(n: number): void;
  reselectDistances(n: number, tokCount: number, numBlocks: number, rowLen: number): number;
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
    extractTokens(n: number): number;
    buildDistanceChains(n: number): void;
    reselectDistances(n: number, tokCount: number, numBlocks: number, rowLen: number): number;
  };

  const u8 = new Uint8Array(memory.buffer);
  const i32 = new Int32Array(memory.buffer);
  const u32 = new Uint32Array(memory.buffer);

  u8.set(DIST_CODE, DIST_LUT_BASE);
  u8.set(LEN_CODE, LEN_CODE_LUT_BASE);
  for (let lc = 0; lc < 29; lc++) {
    i32[(LEN_BASE_LUT_BASE >> 2) + lc] = LEN_BASE[lc];
    i32[(LEN_END_LUT_BASE >> 2) + lc] = lc < 28 ? (lc === 27 ? 257 : LEN_BASE[lc + 1] - 1) : 258;
    i32[(LEN_ST_OFF_LUT_BASE >> 2) + lc] = lc >= 24 && lc <= 27 ? -1 : LEN_EXTRA[lc] * 4096;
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
    extractTokens: exp.extractTokens,
    buildDistanceChains: exp.buildDistanceChains,
    reselectDistances: exp.reselectDistances,
  };
  return cachedKernels;
}
