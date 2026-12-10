# Runtime reuse of identical FullyConnected rows, 2026-12-11

## Baseline

This feature starts from the workspace after attention constant-path pruning, BatchMatMul row reuse, and quantized SOFTMAX row reuse. The five-sample x86 run passes with 22,510 FullyConnected GEMM commands, 34,260 total GEMM commands, 3,094,745,179 FULLY_CONNECTED host TSC ticks, and 4,475,515,720 total host TSC ticks. These are host values, not board `mcycle`.

## Exact runtime condition

Both INT8 FullyConnected reference paths compare each input row with the immediately preceding row byte for byte. When equal, the output is copied from the preceding row. Since each row uses the same weights, bias, quantization parameters, and activation clamp, this produces the same output for any input data. When rows differ, the original GEMM and requantization path runs. The guard applies only when output depth and accumulation depth are both at least 16.

## Functional and host profiling result

- Feature branch: `codex/fc-row-reuse`.
- Five public samples pass with zero GEMM fallback. An independent x86 harness compared all output bytes against the previous workspace implementation for those five inputs and five deterministic token-ID permutations; all 10 tensors matched exactly.
- FULLY_CONNECTED GEMM commands fall from 22,510 to 18,775 across five samples (16.59% reduction); total GEMM commands fall from 34,260 to 30,525 (10.90% reduction). BatchMatMul commands stay at 11,750, with matrix packing at 320.
- FULLY_CONNECTED host TSC falls from 3,094,745,179 to 2,885,580,246 (6.76%). Total host TSC falls from 4,475,515,720 to 4,246,678,227 (5.11%) in separate x86 runs. These runs are load-sensitive and do not predict board cycles.
- RISC-V firmware built and linked successfully with `TARGET_PREFIX=/opt/riscv/bin/riscv32-unknown-elf`; `Platform/build/sw/main.bin` was generated. No project Makefile was changed.
- No RTL, AXI, or grading-flow changes; no board programming today. The earlier 75 MHz post-route area/timing remain the hardware reference.
