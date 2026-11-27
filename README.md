# PNG Squeeze — Lossless Screenshot Compressor

[![make.fun](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![Rank](https://make.fun/badge/png-squeeze-01-run-20261127/nhphan0505/png-squeeze-gemini-entry/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![Reward](https://make.fun/badge/png-squeeze-01-run-20261127/nhphan0505/png-squeeze-gemini-entry/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)

Lossless bit-depth-8 PNG compressor built from scratch in Node 22 TypeScript + inline WebAssembly for [make.fun](https://make.fun?ref=33843bkt)'s **Squeeze screenshots into the smallest PNG, 27 November 2026** bounty.

## Architecture

- **Exact Colour & Palette Reduction (`src/png.ts`)**: Losslessly selects among colour types `0, 2, 3, 4, 6` at bit depth `8` (preserving hidden RGB under `alpha === 0` pixels), binary `tRNS` colour keys, frequency-ordered palettes (`pal-count`), and 2-opt spatial-adjacency TSP palettes (`pal-tsp`).
- **Regime-Adaptive Filter Optimization (`src/filters.ts`)**: Combines bilateral `±32 KiB` multi-scale window optimization, pure-4 and 6-mode macro-band Viterbi DP with 1-row boundary snapping, and causal-cone coordinate-descent polish.
- **Inline WebAssembly 64K-Ring 256K-BT3 + Sparse-Table RMQ Zopfli (`src/wasm.ts`, `src/deflate.ts`, `src/huffman.ts`)**: Custom WASM bytecode kernels for alias-free 64K-ring 256K-bucket binary-tree + symmetric run-transition Pareto match finding, exact-258 backward DP with 6-level ring Sparse-Table RMQ, multi-basin block-splitting DP with post-split token re-alignment, Katajainen length-limited canonical Huffman (`<= 15` / `<= 7` bits), and shortest-path DAG precode RLE.

## Run

```bash
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output node main.ts
```
