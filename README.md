# PNG Squeeze — Lossless Screenshot Compressor

[![make.fun](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![Rank](https://make.fun/badge/png-squeeze-01-run-20261127/nhphan0505/png-squeeze-gemini-entry/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![Reward](https://make.fun/badge/png-squeeze-01-run-20261127/nhphan0505/png-squeeze-gemini-entry/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)

Lossless bit-depth-8 PNG compressor built from scratch in Node 22 TypeScript + inline WebAssembly for [make.fun](https://make.fun?ref=33843bkt)'s **Squeeze screenshots into the smallest PNG, 27 November 2026** bounty.

## Architecture

- **Exact Colour & Palette Reduction (`src/png.ts`)**: Losslessly selects among colour types `0, 2, 3, 4, 6` at bit depth `8` (preserving hidden RGB under `alpha === 0` pixels), binary `tRNS` colour keys, frequency-ordered palettes (`pal-count`) with post-Zopfli RLE optimization, and Connected-Component Multi-Hub Shadow-PLTE with `f0`-row revert (`ct3-cc-shadow`) for UI+photo greyscale screenshots.
- **Regime-Adaptive Filter Optimization (`src/filters.ts`)**: Combines adaptive `level=6/7` bilateral multi-scale `+-32 KiB` window optimization, 6-state dual-strategy (`[0..4, exactUp0]`, `H=4`) and pure-5 (`[0..4]` including `Average`) macro-band Viterbi DP with 1-row boundary snapping, 32 KiB-dictionary brute-force photo screening, and `level=8` `[4, 2, 1]` soft-shadow/gradient strip polish.
- **Inline WebAssembly 2D-Pareto BT3/HEAD4 + SIMD128 Zopfli (`src/wasm.ts`, `src/deflate.ts`, `src/huffman.ts`)**: Custom WASM bytecode kernels in a non-overlapping 214 MiB linear memory map (with pure-JS lossless fallback for oversized frames) implementing alias-free 64K-ring 256K-bucket binary-tree + full-32K severed-subtree `HEAD4`/`k * rowLen` recovery + split 1-byte/2-byte run-transition chains + dual-stride (`d = 1` & `d = bpp`) and `1 * rowLen` / `2 * rowLen` 2D Pareto match augmentation, exact-258 backward DP with non-monotonic distance Pareto, WASM SIMD128 short-match vectorization, and double-mirrored 5-level Sparse-Table RMQ, damped-entropy + singleton-pruned Zopfli refinement, head+tail `PREV4` WASM block-Huffman distance concentration, token-invariant post-Zopfli palette header RLE permutation (`palettePostOpt`), and zero-allocation Package-Merge with `9..15`/`6..15` `lit/dist` length-cap search, optimal 3-pass precode RLE DP, and Kraft 0-hole precode repair.

## Run

```bash
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output node main.ts
```
