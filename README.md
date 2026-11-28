# PNG Squeeze — Lossless Screenshot Compressor

[![make.fun](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![Rank](https://make.fun/badge/png-squeeze-01-run-20261127/nhphan0505/png-squeeze-gemini-entry/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![Reward](https://make.fun/badge/png-squeeze-01-run-20261127/nhphan0505/png-squeeze-gemini-entry/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)

Lossless bit-depth-8 PNG compressor built from scratch in Node 22 TypeScript + inline WebAssembly for [make.fun](https://make.fun?ref=33843bkt)'s **Squeeze screenshots into the smallest PNG, 27 November 2026** bounty.

## Architecture

- **Exact Colour & Palette Reduction (`src/png.ts`)**: Losslessly selects among colour types `0, 2, 3, 4, 6` at bit depth `8` (preserving hidden RGB under `alpha === 0` pixels), binary `tRNS` colour keys, and frequency-ordered palettes (`pal-count`).
- **Regime-Adaptive Filter Optimization (`src/filters.ts`)**: Combines bilateral multi-scale `+-32 KiB` window optimization, 6-state UI (`[0..4, exactUp0]`) and adaptive dual-strategy pure-5 (`[0..4]` including `Average`) macro-band Viterbi DP with branch-and-bound pruning and 1-row boundary snapping, and 32 KiB-dictionary soft-shadow/gradient strip polish.
- **Inline WebAssembly 2D-Pareto BT3/HEAD4 + SIMD128 Zopfli (`src/wasm.ts`, `src/deflate.ts`, `src/huffman.ts`)**: Custom WASM bytecode kernels in a non-overlapping 184 MiB linear memory map (with pure-JS lossless fallback for oversized frames) implementing alias-free 64K-ring 256K-bucket binary-tree + 262K-bucket 4-byte hash chain + split 1-byte/2-byte run-transition chains + dual-stride (`d = 1` & `d = bpp`) and `rowLen` 2D Pareto match finding, exact-258 backward DP with WASM SIMD128 short-match vectorization and double-mirrored 5-level Sparse-Table RMQ, head+tail `PREV4` WASM block-Huffman distance concentration and bidirectional `d = 1 <-> d = bpp` run-stride collapse, JSD change-point + regime-hint beam DP block splitting with exact token-boundary coordinate descent, and zero-allocation Package-Merge with independent `lit/dist` length-cap search, optimal 3-pass precode RLE DP, and Kraft 0-hole precode repair.

## Run

```bash
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output node main.ts
```
