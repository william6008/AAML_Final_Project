# Attention constant-path optimization, 2026-12-11

## Baseline and evidence

The existing four-lane NPU RTL test passes with N=3, K=1032 in 1333 idealized AXI-model cycles. The prior 75 MHz SoC implementation reports 28,750 LUT, 30,239 FF, 21 BRAM tiles, setup WNS +0.058 ns, and hold WNS +0.010 ns. This round changes no RTL. No board programming was done in this phase.

Five-sample x86 emulation passes 5/5, with zero fallback and 110,010 row-oriented GEMM helper commands. Whole-model x86 TSC profiling (not FPGA mcycle) attributes 3,559,003,737 ticks to 250 FULLY_CONNECTED calls, 681,061,920 to 40 SOFTMAX calls, 628,231,894 to 335 ADD calls, 261,092,364 to 300 MUL calls, and 222,871,392 to 80 BATCH_MATMUL calls. This indicates that eliminating a provably dead attention branch has higher potential than only tightening the NPU MAC pipeline.

The bundled model has 358 operators. Eight attention scale MUL nodes each multiply an INT8 score tensor by a one-byte scalar. Several have a coarse output quantization scale of about 39, suggesting that their outputs may be constant. The implementation does not rely on that suggestion: at Prepare it enumerates all 256 INT8 input values using the TFLM integer MUL multiplier, shift, zero points and activation clamp. A node is replaced by a constant fill only if every result is bit-identical. A backwards liveness pass then removes only pure FC, BMM, RESHAPE, and TRANSPOSE operators whose outputs are unobserved because of these constants. This preserves final outputs for arbitrary input values and quantization parameters; any model that fails the proof runs the original nodes.

## Functional and x86 simulation result

The patched x86 emulator passes all five public samples, with zero failures and zero GEMM fallback. Exhaustive Prepare-time checking accepts six of the eight attention scale paths. The two others remain on the original kernels. The separate attention mask MUL also proves constant, so seven MUL nodes per invocation use constant fill.

Across five samples, operator invocations change as follows: FULLY_CONNECTED 250 → 190, BATCH_MATMUL 80 → 50, MUL 300 → 265, TRANSPOSE 160 → 100, and RESHAPE 165 → 105. Row-oriented GEMM helper commands fall from 110,010 to 72,510 (FC 30,010 → 22,510; BMM 80,000 → 50,000), a 34.1% reduction. Five-sample host execution changes from 5,835,055,000 to 5,309,476,060 x86 TSC ticks in the two runs, about 9.0% less. Host timing is load-sensitive and is not an FPGA estimate.

An independent x86 harness compared all output bytes against the unpatched interpreter on the five public inputs and five extra inputs made by deterministic token-ID permutations. All 10 output tensors matched byte for byte. The extra harness and logs are under `/tmp/aaml_compare_inputs.cc` and `/tmp/aaml_compare_{base,opt}.log` in WSL; the Prepare-time exhaustive INT8 proof and graph liveness are the basis for arbitrary-input equivalence.

## Build and physical implementation

- Feature branch: `codex/attention-constant-prune`, based on `codex/gemm-kernel`.
- TFLM MicroGraph patch is under `Platform/sw/tflm_patches`; x86 functional and profiling checks passed.
- RISC-V firmware built and linked successfully with `TARGET_PREFIX=/opt/riscv/bin/riscv32-unknown-elf`; `Platform/build/sw/main.bin` was generated. The project Makefiles were not changed.
- Standalone Vivado 2024.1 synth/impl completed successfully without `make prog` or board programming. At 75 MHz, post-route setup WNS is +0.058 ns (TNS 0, zero failing endpoints), hold WHS is +0.010 ns (THS 0), and all user timing constraints are met. SoC use is 28,750 LUT, 30,239 FF, 21 BRAM tiles, and 4 DSP blocks. The NPU instance uses 862 LUT, 532 FF, and two RAMB36 blocks. These are identical to the previous hardware run, as expected from no RTL changes. Reports are in `Platform/build/reports/post_route_timing_summary.rpt`, `post_route_utilization_top.rpt`, and `post_route_utilization_npu.rpt` (generated build artifacts, not tracked). Vivado's four `.xci` metadata changes were restored after checking their diff.

## Next bottleneck to investigate

After pruning, the host profile is still led by FULLY_CONNECTED (3.167B TSC ticks), SOFTMAX (0.683B), and ADD (0.626B). A candidate for the next iteration is checking repeated attention rows at run time, then computing one row and copying its result through SOFTMAX and the following P·V BATCH_MATMUL. It needs an exact row-equality guard for every inference and a new simulation profile before adoption.

## Pre-board performance projection

Counting output elements times reduction depth from the bundled model gives 3,273,991,168 INT8 GEMM multiply-accumulates per inference before this pruning. The skipped twelve Q/K FullyConnected nodes remove 393,216,000, and the skipped six Q·K BatchMatMul nodes remove 48,000,000. The total reduction is 441,216,000 MACs, or 13.48% of baseline GEMM arithmetic and approximately the same fraction of matrix operand bytes streamed by this row-oriented NPU. The 34.09% helper-command reduction is a different metric and must not be interpreted as whole-model speedup.

At 75 MHz and a hypothetical sustained one 32-bit AXI read beat per cycle, removing 441,216,000 one-byte matrix elements represents 110,304,000 read-beat slots, or 1.47 seconds per inference. This is only a bandwidth-model scale: actual DDR stalls, command setup, cache maintenance, CPU kernels, and possible overlap or changed memory behavior are not calibrated. If GEMM time were exactly proportional to these MACs and occupied a fraction *f* of total `Invoke()` cycles, the predicted total cycle reduction would be `0.1348 × f` (for example 6.7% at *f*=0.5 or 10.8% at *f*=0.8). The x86 TSC observation is 9.0% in one run, but its CPU/GEMM balance differs from the board. There is no defensible single board speedup estimate until `mcycle` profiling works.
