# Last-layer [CLS]-only FFN, 2026-12-11

## Baseline

This feature starts from the workspace after constant attention pruning and exact runtime reuse in BatchMatMul, SOFTMAX, and FullyConnected. The latest five-sample x86 run passes with 18,775 FullyConnected GEMM commands, 30,525 total GEMM commands, and 4,246,678,227 host TSC ticks. These values are not board `mcycle`.

## Model-specific proof and implementation

The final model output is derived from a STRIDED_SLICE selecting only sequence row zero after the last encoder layer. At Prepare, the patch checks the complete operator connectivity of ops 340–357, the single graph output, the relevant tensor shapes, both MEAN reduction axes, and the slice's constant begin/end/stride and masks. Only if every check matches does it mark final FFN FullyConnected ops 340 and 341 for first-row execution. Any changed model uses the ordinary full-row path.

Those two FullyConnected kernels are row-separable: their output row zero depends only on input row zero, shared weights, bias and quantization parameters. The intervening and downstream tail operators are elementwise or reduce only the feature axis, so their row-zero output cannot depend on other sequence rows. The final slice discards all remaining rows. At Invoke the patch temporarily points each marked output tensor at a one-row shape for its synchronous kernel call, then restores the full shape immediately. The full-sized tensor buffers remain allocated; downstream operators retain their original shapes and can calculate discarded rows without affecting the selected output.

## Functional and host profiling result

- Feature branch: `codex/cls-only-ffn`.
- Five public x86 samples pass with zero GEMM fallback. An independent harness compared all output bytes with the prior workspace on those five inputs and five deterministic token-ID permutations; all 10 tensors matched exactly.
- The two marked FullyConnected nodes avoid exactly 1,240 GEMM commands across five samples (`2 × 124 × 5`), confirming that the Prepare guard activated. FullyConnected commands fall 18,775 → 17,535; total GEMM commands 30,525 → 29,285. The removed final FFN work is `2 × 124 × 512 × 2048 = 260,046,848` INT8 MACs per inference before any other dynamic row reuse. The total depends on runtime row equality in the baseline, but the command difference is measured.
- FULLY_CONNECTED host TSC falls 2,885,580,246 → 2,706,686,680 (6.20%); total five-sample host TSC falls 4,246,678,227 → 4,145,306,386 (2.39%) in separate x86 runs. Host TSC varies with load and is not board `mcycle`.
- Mutated-model fallback check passed. A temporary x86 harness changed the final slice to select row one (begin row 1, end row 2) while leaving output shape valid. On public sample zero, the original model used 5,855 GEMM commands; the modified model used 6,103, exactly 248 more (`2 × 124`). Thus a changed slice disables this first-row optimization and invokes both full FFN layers. The harness lives at `/tmp/aaml_cls_fallback.cc` in WSL and is not part of the submission flow.
- RISC-V firmware built and linked successfully with `TARGET_PREFIX=/opt/riscv/bin/riscv32-unknown-elf`; `Platform/build/sw/main.bin` was generated. No project Makefile was changed.
- No RTL or grading-flow changes; no board programming today.
