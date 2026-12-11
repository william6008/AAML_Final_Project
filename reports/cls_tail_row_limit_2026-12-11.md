# Last-layer [CLS] tail row limit, 2026-12-11

## Baseline and goal

The workspace already limits the final two FFN FullyConnected nodes to sequence row zero, guarded by an exact model-tail and slice check. The five public x86 cases pass with 29,285 GEMM commands and 4,145,306,386 host TSC ticks. The remaining last-layer residual and LayerNorm operators still process 125 rows even though the final slice reads only row zero.

## Change and proof condition

The Prepare-time model signature now also checks ops 329–339 and the shapes of every affected tensor. All operators from op 329 through op 352 are rowwise elementwise operations, feature-axis MEAN reductions, or FullyConnected nodes. The final STRIDED_SLICE selects row zero; no later graph output reads the other rows. For this exact graph only, Invoke temporarily presents tensors 460 and 478–502 as one-row tensors after op 328, invokes the original kernels through the slice, then restores every full shape before later operators or the next Invoke. Full-sized buffers remain allocated. Any other graph uses the original full-row execution path.

## Functional and host profiling result

- Feature branch: `codex/cls-tail-row-limit`.
- Five public samples pass with zero GEMM fallback. An independent x86 harness invoked the interpreter ten times on the five public inputs plus five deterministic token-ID permutations, and every output byte matched the preceding workspace version. This also checks that tensor shapes are restored between Invokes.
- A changed-slice fallback test still uses 5,855 GEMM commands for the original row-zero slice and 6,103 when the slice is changed to row one on the first public input. The altered slice disables all CLS-only shortcuts. No production model file was edited.
- GEMM commands remain 29,285 across five samples; this feature reduces CPU kernels only. ADD host TSC falls 656,106,383 → 602,101,324, MUL 216,344,351 → 190,640,207, and MEAN 170,395,650 → 143,472,814. Total five-sample host TSC falls 4,145,306,386 → 4,001,018,537 (3.48%) in two separate runs. These are load-sensitive host measurements, not board `mcycle`.
- RISC-V firmware built and linked successfully with `TARGET_PREFIX=/opt/riscv/bin/riscv32-unknown-elf`; `Platform/build/sw/main.bin` was generated. No project Makefile was changed.
- No RTL or grading-flow changes; no board programming today.
