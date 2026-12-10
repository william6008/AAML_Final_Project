# Runtime reuse of identical quantized SOFTMAX rows, 2026-12-11

## Baseline

This feature starts from the workspace after constant attention pruning and BatchMatMul row reuse. Five public x86 samples pass, with 5,204,481,859 total host TSC ticks. SOFTMAX accounts for 684,830,040 ticks across 40 operator invocations. GEMM commands are 34,260 (22,510 FullyConnected and 11,750 BatchMatMul). These are host measurements, not board `mcycle`.

## Exactness condition

The quantized reference SOFTMAX computes each trailing-dimension row independently with the same parameters. Before evaluating row `i > 0`, the new path compares all input bytes with row zero from the same operator call. If equal, it copies the exact output bytes of row zero; otherwise the original fixed-point SOFTMAX runs. This condition is checked on every invocation and makes no assumption about public inputs or mask pattern. Float SOFTMAX and INT16-specific SOFTMAX are unchanged.

## Functional and host profiling result

- Feature branch: `codex/softmax-row-reuse`.
- Five public samples pass with zero GEMM fallback. An independent x86 harness compared all output bytes against the previous workspace implementation for the five public inputs and five deterministic token-ID permutations; all 10 tensors matched exactly.
- Across five samples, SOFTMAX host TSC falls from 684,830,040 to 24,373,404, a 96.44% reduction. Total host TSC falls from 5,204,481,859 to 4,475,515,720, a 14.01% reduction in these two runs. Host load can change TSC results, and this is not board `mcycle`.
- GEMM commands remain 34,260, including 22,510 FullyConnected and 11,750 BatchMatMul. This feature saves CPU softmax work without claiming additional NPU MAC reduction.
- RISC-V firmware built and linked successfully with `TARGET_PREFIX=/opt/riscv/bin/riscv32-unknown-elf`; `Platform/build/sw/main.bin` was generated. No project Makefile was changed.
- No RTL or grading-flow changes; no board programming today.
