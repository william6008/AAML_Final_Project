# Runtime reuse of identical attention rows, 2026-12-11

## Baseline

This feature starts from `codex/gemm-workspace` after exact constant-path pruning. Five x86 public cases pass, with 72,510 GEMM helper commands (22,510 FullyConnected and 50,000 BatchMatMul) and 5,309,476,060 host TSC ticks in one run. These are host measurements, not board `mcycle`.

## Change and exactness condition

The quantized reference BatchMatMul evaluates each RHS vector against the same LHS matrix. Before evaluating RHS vector `j > 0`, the new path compares every byte of that vector with vector zero in the same batch. If identical, it copies the already requantized output vector zero. If different, it invokes the original dot-product and requantization path. This exact runtime check applies to any input; it does not rely on the public samples or on a particular attention mask. The check is enabled only for matrix dimensions at least 16, where one avoided dot product can outweigh the comparison.

## Functional and x86 profiling result

- Feature branch: `codex/attention-row-reuse`.
- Five public samples pass with zero fallback. An independent x86 harness also matched the previous constant-pruned interpreter's output bytes on all five public inputs and five deterministic token-ID permutations (10/10 exact tensors).
- BatchMatMul GEMM commands fall from 50,000 to 11,750 across five samples, a 76.5% reduction. Total GEMM commands fall from 72,510 to 34,260, a 52.75% reduction; FullyConnected commands remain 22,510 and matrix packing remains 320. The runtime check finds identical rows beyond the six constant attention paths anticipated from graph inspection.
- Each BatchMatMul command in this model covers 8,000 INT8 MACs. The avoided 38,250 commands across five samples therefore remove another 61,200,000 MACs per inference, 2.16% of the GEMM work remaining after constant-path pruning. Combined with the previous pruning, 15.35% of the original GEMM MACs are removed. This is a workload calculation, not a measured board speedup.
- BatchMatMul host TSC falls from 133,991,880 to 42,451,216 (68.3%). Total five-sample host TSC falls from 5,309,476,060 to 5,204,481,859 (1.98%). These are separate x86 runs and are load-sensitive; they do not predict board `mcycle`.
- RISC-V firmware built and linked successfully with `TARGET_PREFIX=/opt/riscv/bin/riscv32-unknown-elf`; `Platform/build/sw/main.bin` was generated. No project Makefile was changed.
- No RTL change or board programming is planned for this round. The earlier 75 MHz post-route area/timing remain the hardware reference; software-only changes cannot alter those hardware results.
