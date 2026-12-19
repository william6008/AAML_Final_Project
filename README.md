# Final Project: BERT-Medium INT8 Accelerator

BERT-Medium INT8 (sequence length 125, 2 logits) on the TinyRISC-V SoC (RV32IM, Arty A7-100T) with TensorFlow Lite Micro. The implementation combines the following work.

- a custom NPU for FULLY_CONNECTED and BATCH_MATMUL, plus 15 added operator paths
- exact software fast paths for the INT8 elementwise operators
- exact Prepare-time and runtime pruning.

On Arty A7-100T at 75 MHz, the final build passed all five public golden tests in 547,935,941 Invoke cycles (7.305 s), with post-route WNS +0.091 ns and WHS +0.009 ns.

The grading flow is unchanged: `make prog && make run`, then menu `t`.

## BERT operator hardware

The model has 358 nodes and 17 operator types. The existing GEMM NPU handles
FULLY_CONNECTED and BATCH_MATMUL. The added engines serve these model paths:

| Model operators | Datapath |
|---|---|
| ADD, SUB, MUL, SQUARED_DIFFERENCE | Signed INT8 arithmetic, strided broadcast, and exact TFLM requantization |
| RESHAPE, STRIDED_SLICE, TRANSPOSE, GATHER | Byte-strobed DDR transfers, with hardware row addresses for the model's transpose and indexed embedding lookup |
| MEAN | Signed row reduction and search of exact INT8 output thresholds |
| SOFTMAX | Row maximum, exponential lookup, fixed-point sum, gemmlowp reciprocal and INT8 requantization |
| TANH, RSQRT | INT8 output tables generated from the prepared TFLM parameters |
| CAST, QUANTIZE, DEQUANTIZE | IEEE binary32 conversion for the model's tensor types and a hardware quantization threshold search |

The vector engine (`bert_vector.v`) moves data in tiles of up to 1 KiB, so
each 256-beat burst pays the DDR read latency (about 100 cycles on the board)
once per KiB instead of once per 128 bytes. When every incrementing stream of
a binary operation starts on a 32-bit word, four `bert_binary_lane` units
compute one word per cycle; broadcast operands are replicated to all lanes.
Other alignments keep the one-byte-per-cycle lane. Both paths produce the same
bytes (`tests/bert_vector_tb.sv`, `tests/run_vector_wide_mutants.sh`).

MEAN, SOFTMAX, TANH, RSQRT and QUANTIZE generate parameter tables during
TFLM Prepare. The supplied model and tensor layout are used directly. For a
matched latency comparison, run menu `b` for the existing GEMM NPU plus CPU
kernels and `t` for the same firmware with the additional offloads. Both
report complete `Invoke()` cycles and golden outputs. Standalone RTL checks
are available through `tests/run_bert_op_hardware.sh`.


### Arty A7 results

The final version runs the original `bert_medium_int8.tflite` model at 75 MHz. The complete Invoke interval was measured over five public inputs.

| Mode | Clock | Total cycles | Total time | Golden tests |
| --- | ---: | ---: | ---: | --- |
| Existing GEMM plus BMM blocks and CPU kernels, menu `b` | 75 MHz | 3,375,713,071 | 45.009 s | 5/5 PASS |
| GEMM, BMM blocks and added operator hardware, menu `t` (95f1853) | 75 MHz | 828,455,379 | 11.046 s | 5/5 PASS |
| + BMM requant in the NPU, word-wise row compare, INT8 transpose, menu `t` (b2f9073) | 75 MHz | 743,534,501 | 9.913 s | 5/5 PASS |
| + FC block + requant with 32 rows per weight pass, menu `t` (4d1f102) | 75 MHz | 614,173,572 | 8.188 s | 5/5 PASS |
| + vector engine 1 KiB tiles and four binary lanes, menu `t` | 75 MHz | **547,935,941** | **7.305 s** | 5/5 PASS |

Both modes produced identical output bytes and zero vector errors. The 828M t result is the median of three board runs. The BMM update (see [BATCH_MATMUL on the NPU](#batch_matmul-on-the-npu)) reduced cycles by 10.25% with the same bitstream logic (post-route WNS +0.136 ns, WHS +0.012 ns). The 32-row FC update reduced cycles by another 17.40% (post-route WNS +0.152 ns, WHS +0.008 ns; 162 DSP, 54 BRAM tiles). The vector engine update reduced cycles by another 10.79% (post-route WNS +0.091 ns, WHS +0.009 ns; 207 DSP); in the per-op profile ADD, MUL, SUB and SQUARED_DIFFERENCE fell from 36.3M to 24.6M cycles per inference. All three updates passed 186 new inputs on the board with output bytes identical to unmodified TFLM (`tests/ref_compare/`, [overfitting check](reports/overfit_check_2026-12-14.md)). The same-clock b/t comparison at `95f1853` gives 4.07x faster Invoke. BMM block dispatch brought the accelerated path from 13.715 to 11.461 seconds in the clean-source run. The read-only GEMM cache clean optimization then reduced cycles by another 3.62%.

The clean tracked-source build passed 75 MHz post-route timing with setup WNS +0.136 ns and hold WHS +0.012 ns. It used 35,425 LUTs, 33,826 registers, 38 BRAM tiles and 98 DSPs. Original make prog and make run completed through board validation. The final cache clean update used the same routed bitstream and was verified with a serial firmware build and the original uploader. The final validation report records both runs.

See [the optimization and contribution report](reports/final_optimization_report_2026-12-17.md), [earlier submission-candidate validation](reports/final_submission_validation.md) and [the preceding 75 MHz baseline](reports/board_75mhz_validation.md).

## Earlier main-branch results (board, `Invoke()` mcycle, 5 public samples)

| Version (commit on `main`) | Total cycles | Per sample | vs. original software |
|---|---:|---:|---:|
| Original software baseline (65 MHz CPU) | ~263G (5 x test 0) | 52.69G (test 0) | 1x |
| GEMM NPU + exact pruning, 75 MHz CPU (75b8332) | 16.22G | 3.24G | 16x |
| + elementwise fast paths (O1, 3a0e148) | 9.18G | 1.84G | 29x |
| + FC block mode, 16 rows per weight pass (O2-A, c5b5b1f) | 4.97G | 0.99G | 53x |
| + bias/requant/clamp in the NPU (O2-B, 4667b2b) | **3.55G** | **0.71G** | **74x** |

The 75 MHz main-branch build in this table met post-route timing with WNS +0.136 ns and WHS +0.009 ns. Utilization was LUT 49.5%, BRAM 27.4%, and DSP 30.0%.

## Exactness

Every optimization produces byte-identical outputs to the TFLM reference kernels for any input. None of them is an approximation, and none depends on the public test data. Each one falls into one of these groups:
- the same integer arithmetic, reordered or done in hardware;
- a runtime byte-equality check before reusing a previous result;
- a Prepare-time proof that is checked against the actual quantization parameters, with the original kernel kept whenever the proof does not hold.

The x86 host builds (`x86_sw/`) can compare every node's output with the reference path. See [Verification](#verification).

## Prepare-time work (outside the timed `Invoke()`)

These steps run once in `AllocateTensors()` / `Prepare` (patched `MicroGraph`, under `Platform/sw/tflm_patches/`):

1. **Constant INT8 MUL proof.** For each scalar INT8 MUL, all 256 possible input values are evaluated with the prepared quantization parameters. If every value gives the same output, Invoke fills the output with that constant. Six of eight attention scale paths are constant in this model.
2. **Liveness pruning.** A reverse tensor-liveness pass then skips only unused, side-effect-free FULLY_CONNECTED, BATCH_MATMUL, RESHAPE and TRANSPOSE nodes.
3. **[CLS] tail.** Prepare checks the exact final graph signature (slice of row 0, residual, LayerNorm, FFN). Only if it matches does the tail run on row 0 alone; shapes are restored before the next Invoke. If the slice selected another row, the optimization would stay off.

If a proof does not hold, the original kernels run. These pruning passes keep the original model and weight layout. The hardware parameter tables described above are prepared separately from these passes.

Details: `reports/attention_prune_2026-12-11.md`, `reports/cls_only_ffn_2026-12-11.md`, `reports/cls_tail_row_limit_2026-12-11.md`.

## Runtime optimizations (inside `Invoke()`)

### FULLY_CONNECTED on the NPU (O2-A, O2-B)
The kernel is `reference/integer_ops/fully_connected.h`; the driver is `gemm/gemm.h`.

- **Row blocks.** The kernel sends up to 32 input rows per NPU command (`fc_block::Run`). The NPU loads the activation rows into 32 BRAM banks once, then streams each weight row from DDR a single time. Every 32-bit weight word feeds 32 x 4 INT8 MACs (128 DSP48).
  - Before O2-A, each of the 125 rows re-read the whole weight matrix, about 2.3 GB per inference. With 16-row blocks each weight was read 8 times; with 32-row blocks (FC-block32) it is read 4 times (125 = 32+32+32+29).
  - Only the block + requant command takes 32 rows. The INT32 block command (funct7=5, used by BMM and by the FC fallback) keeps 16 rows and its 64-byte output rows; when a 32-row requant command is refused, `fc_block::Run` splits the rows into 16-row INT32 commands.
- **Requant in hardware.** For the per-tensor INT8 FC that the TFLM kernel uses, the NPU also adds the INT32 bias and applies requant, zero point and clamp. It then writes the INT8 output rows itself.
  - The requant is TFLM's double-rounding `MultiplyByQuantizedMultiplier` for `shift <= 0`:
    - `h = (acc*M + 2^30) >> 31`;
    - `q = (h >> r) + ((h & (2^r-1)) > ((2^r-1) >> 1) + (h < 0))`;
    - then `+ zp` and clamp.
  - `tests/requant_golden.cc` checks this formula against TFLM on 12.8M cases.
  - While one weight row's M results are requantized (one per cycle), the next weight row is already streaming.
- **Fallback.** Shapes the NPU does not support keep the CPU requant (O2-A path) or the per-row path. This covers `shift > 0`, no bias, output depth not a multiple of 4, and a single row (the pooler and classifier). The same applies when the NPU reports an error.
- **Duplicate rows.** A row whose input bytes equal the previous row copies that row's output, after a `memcmp`. A block made only of such rows skips the NPU. This is exact for any input.

### BATCH_MATMUL on the NPU
`reference/batch_matmul.h` groups up to 16 eligible INT8 query rows into the existing block command, sharing one weight pass. Runtime checks cover depth, offsets, alignment and stride. Unsupported inputs use the single-row path, and a failed block command falls back to that path. Input rows are reused after a byte-exact comparison. The BMM dispatcher originates from `a8ff8ad`, integrated in `36c0b5b`.

- **Requant in the NPU.** A block uses the FC block + requant command (funct7 6/7/8) with a zero bias, so the NPU applies TFLM's `MultiplyByQuantizedMultiplier` (shift <= 0), the output offset and the clamp. That command writes rows with a stride equal to its column count, which must be a multiple of 4. The first `rows & ~3` output columns (124 of the 125 keys) are therefore written to an aligned scratch buffer and copied to the output. The remaining 0 to 3 columns use the INT32 block command and the original CPU requant. If the parameters are unsupported (for example `shift > 0`) or the NPU reports an error, the INT32 block path with CPU requant runs instead.
- **CPU helpers** (`gemm/bmm_fast.h`). The row-reuse check uses a word-wise exact equality test instead of `memcmp`, which falls back to a byte loop for the unaligned 125-byte attention rows. The runtime transpose of the INT8 value tensor (`kernels/batch_matmul.cc`) uses a dedicated last-two-dimension transpose instead of the generic recursive `Transpose`. Both are pure byte comparisons or moves. `tests/bmm_fast/bmm_fast_test.cc` checks them against `memcmp`, `memcpy` and a naive transpose for all alignments.

### INT8 elementwise fast paths (O1)
The kernel is `micro/kernels/aaml_ew.h`, called from patched `add.cc`, `sub.cc`, `mul_common.cc`, `squared_difference.cc` and `reduce_common.cc`.

- **ADD / SUB / SQUARED_DIFFERENCE.** The per-operand rescale `R(x)` is a 256-entry table built from that call's own parameters (`R1[x] +- R2[y]`), then the output rescale and clamp. The results are the same integers as the reference.
- **MUL.** The reference formula, specialised for the broadcast pattern.
- **One single-valued operand.** The whole op becomes a 256-entry output table.
- **MEAN over the last axis.** An exact integer sum, then the reference float finalization.
- **Fallback.** Unsupported broadcasts and parameters (for example `output_shift > 0`) use the reference kernel.
- **Verification.** Every model node, all 65,536 input pairs, plus random parameter sets (`x86_sw/tools/run_ew_verify.sh`).

### Removed or limited work
- Constant MUL outputs, dead FC/BMM nodes, and the [CLS] tail, from the Prepare-time proofs above.
- Not done: skipping padded tokens. In this quantized model the attention mask has no effect (`SUB(1 - mask)` collapses to a constant), so padded rows do affect the result. Skipping them would not be exact.

## NPU command set (`Platform/hw/srcs/NPU.v`)

R-type CUSTOM-0, `funct3 = 3`; `funct7` selects the command (decoded on `funct7[3:0]`). One 32-bit AXI4 master to DDR, INCR bursts that never cross 4 KiB, single clock.

| funct7 | rs1 | rs2 | Meaning |
|---|---|---|---|
| 0 | A base | B base | operand bases |
| 1 | C base | `{N[31:16], K[15:0]}` | output base and shape |
| 2 | A offset | B offset | 9-bit signed offsets (negated zero points) |
| 3 | - | - | run single-row GEMV: `C[n] = sum_k (A[k]+oa)(B[n][k]+ob)`, K <= 8192 |
| 4 | M (1..32; 1..16 for command 5) | A row stride (bytes) | block size |
| 5 | - | - | run block: INT32 `C[n][m]` at `C + 64n + 4m`, K <= 2048 |
| 6 | multiplier | `{act_max, act_min, out_zp, r[4:0]}` | requant parameters |
| 7 | bias base | INT8 output base | bias and output |
| 8 | - | - | run block + requant: INT8 `Y[m][n]` at `out + m*N + n`, N%4 == 0, N <= 2048 |

The return value is 0 for OK, 1 for invalid arguments, 2 for an AXI error response. On any non-zero status the software falls back to the CPU path. Coherence is handled in software with source and output cache clean, a fence before the NPU command, and output invalidation. GEMM skips source clean for matrix and bias spans whose complete cache lines lie in the linked read-only section. Writable spans and section boundaries use the regular cache maintenance.

## Hardware and platform changes

- CPU: decoupled-frontend RV32IM core with a pipelined I-cache, ported from CUSTOM_SoC_Platform. The clock is set by `PLATFORM_CLOCK_HZ` in `Platform/sw/app/platform_config.h`. Ports, CSR/mcycle, AXI and the memory map are unchanged.
- `Platform/sw/runtime/linker.ld`: `.sbss` / `.scommon` now fall inside `[__bss_start, __bss_end)`, so crt0 zeroes them. Before this, small zero-initialized statics held DDR garbage, which also corrupted the `printf("%.6f")` lines after inference.
- Not changed: `build_SoC.tcl`, `.xdc`, the memory map, AXI master/slave settings, the NPU M_AXI width (32-bit), mcycle logic, and the `make prog` / `make run` / menu flow.

## Build and run

Run from `Platform/`, using the course toolchain (SiFive GCC 10.1 `riscv64-unknown-elf`). `Platform/sw/project.mk` is tracked on purpose: it selects `bert_medium_int8.tflite`, `bert_stream_fe` and the 8 MB tensor arena.

```bash
make prog && make run
# Choose t for the five public samples and Invoke cycles.
```

Use a serial build with the course GCC 10.1 toolchain on PATH. The generated model header is consumed during the first build.

On the board, `l` then `o` prints a per-node cycle profile for one sample.

## Verification

| What | How | Result |
|---|---|---|
| Whole model, every node | x86 `GEMM_EMULATE=1` build, `./build-gemm-emulate/main --ew-ab 5`: reference kernels vs. all fast paths | 1545 node outputs and logits byte-identical |
| NPU RTL | `tests/run_npu_block.sh` (iverilog): random AXI backpressure and latency, AXI stability checks, SLVERR, whole-memory compare against a golden model | 9/9 runs, 20/20 RTL mutants detected |
| BMM block dispatch | Directed mixed-row, alignment and offset tests with ASan/UBSan | 72 cases PASS |
| FC block path | `tests/run_fc_block_test.sh`: per-tensor and per-channel, batch 1..125, duplicate rows, declined shapes | 230 cases PASS |
| Requant formula | `tests/run_requant_golden.sh` | 12,802,912 cases equal to TFLM |
| BMM CPU helpers | `tests/bmm_fast/bmm_fast_test.cc` (ASan/UBSan): row compare, aligned-source copy, INT8 transpose vs. `memcmp`/`memcpy`/naive transpose, all alignments | 118,694 checks PASS |
| New inputs (overfitting) | `tests/ref_compare/run.sh`: 186 generated inputs, optimized x86 build vs. unmodified TFLM; `bert_stress_profile.cc` runs the same inputs on the board | 186/186 byte-identical on x86 and on the board |
| Elementwise | `x86_sw/tools/run_ew_verify.sh` | 0 mismatches, 12/12 mutants detected |
| Timing | `tests/ooc_npu.tcl` (NPU alone) and the full `build_SoC.tcl` build | WNS >= 0, WHS >= 0 |

Reports with measurements and design notes are in `reports/`.

## Task assignment

The presentation is split into three equal parts, about 1 min 40 s each. Each member presents their own part.

| Member | Responsibility | Presentation part (slides) |
| --- | --- | --- |
| 張予同 | Profiling flow and bottleneck analysis, accelerated-item planning, NPU architecture and CUSTOM-0 interface | Introduction (1–4): title, task assignment, accelerated items, profiling |
| 楊峻宇 | CPU critical-path fixes and 75 MHz timing closure, GEMM block engine with hardware requantization (FC, BMM), vector engine | Implementation I (5–8): hardware architecture, CPU, FC and BMM, vector engine |
| 許嘉維 | Exact skipping (constant proofs, liveness pruning, [CLS] tail, row reuse), correctness verification, latency and resource measurement | Implementation II and Evaluation (9–11): exact skipping, latency and accuracy, resources and timing |

The earlier software and AXI experiments remain available in `codex/inference-workspace`. The final runtime combines the board-validated operator hardware and BMM block dispatch described above.
