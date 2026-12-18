# Overfitting check of codex/inference-workspace (2026-12-14)

Question: the board result dropped from 3.554G (main, a3b82bf) to 2.024G cycles for 5 samples. Is any of the new speedup tuned to the five public inputs?

Answer: no evidence of overfitting.
- Every new optimization is keyed on quantization parameters or tensor shapes, never on input values.
- On 186 new inputs, the optimized build is byte-identical to unmodified TFLM.

## Code review (main..3102f8a, software)

| Change | Condition it depends on | Exact for any input? |
|---|---|---|
| ADD/SUB/SQDIFF/MUL pair tables (`add.cc`, `sub.cc`, `squared_difference.cc`, `mul_common.cc`) | Prepare: int8 types, shape pattern, output >= 1024 bytes, quantization parameters as the table key. The table covers all 65,536 byte pairs, built with the existing exact element function. | Yes. The table holds every possible input pair. |
| Packed MEAN (`aaml_ew.h`) | inner == 512 and 4-byte aligned row | Yes. Each 16-bit lane sums at most 256 bytes of value <= 255 (<= 65,280), so no overflow. |
| Softmax tie path (`softmax.h`) | `diff_min == 0`, a quantization parameter | Yes. With a zero cutoff only the maxima contribute, and the code counts ties in the actual row. |
| BMM block dispatch (`batch_matmul.h`) | `BlockSupported` (alignment, sizes, offsets); a block stops at a row byte-equal to its first row | Yes. Same integer arithmetic as the reference, and duplicate rows are compared at runtime. |
| Clean skip for read-only weights (`gemm.h`) | Address range inside linker `.rodata` | Yes. Independent of data values, since the CPU never writes `.rodata`. |

No change reads token IDs, mask values or sequence length to pick a path.

## Differential test against unmodified TFLM

Tool: `tests/ref_compare/` (`run.sh`, `harness.cc`, `gen_inputs.py`).
- **Reference.** Pristine `tflite-micro` with only the course-provided patches from the initial commit 2bebea9. None of our kernels, pruning or NPU emulation is included.
- **Optimized.** The x86 GEMM-emulate build of HEAD (all `Platform/sw/tflm_patches`, NPU arithmetic emulated).
- **Harness.** Each binary runs all inputs on one interpreter, as the board does, which also checks state carried between Invokes. It prints the raw output bytes.
- **Sanity check.** On the five public inputs both binaries print the board values (for example 0.076653 / 0.204408).

Inputs (186, seed 20261214):
- 120 random-token inputs, length 2-125, framed `[CLS] ... [SEP]` with contiguous masks.
- 12 edge lengths: 2, 3, 4, 16, 17, 32, 33, 64, 100, 123, 124, 125.
- 15 low-entropy inputs: one token repeated, alternating, period 3. These exercise row reuse, dedup and softmax ties.
- Extremes: id 1, id 30521, special tokens, `[CLS][SEP]` only.
- 20 public-input variants: shuffled, junk tokens under mask 0, truncated, repeated.
- 7 public inputs re-run in a different order.
- 8 inputs outside the hidden-test spec: non-contiguous masks, all-zero mask, all-ones mask without `[SEP]`.

Result: all 186 outputs are byte-identical (`cmp`). The outputs take 170 distinct values; the duplicates are the repeated public inputs and length-2 inputs equal to public_test_1.

## Not covered
- The x86 build emulates the NPU, so RTL behavior is covered separately (`tests/run_npu_block.sh`).
- The board was run only on the five public inputs. A board run on new inputs would need a profile with other inputs; this was not done.
- Memory: `.bss` is 18.1 MB (pair tables 8.5 MiB plus the 8 MB arena) of 256 MB DDR. The remaining 205 MB in `size` output is the linker's heap and stack reservation.

## Update 2026-12-18: latest `main` (95f1853)

`main` now adds BERT operator hardware (`bert_vector.v`, `bert_softmax.v`,
`bert_scalar.v`): ADD/SUB/MUL/SQDIFF, transfers, MEAN, SOFTMAX, TANH/RSQRT,
CAST/QUANTIZE/DEQUANTIZE. Board: 828,455,379 cycles for 5 public inputs.

Code review: every hardware path is gated on quantization parameters, shapes,
strides, alignment or address overlap. Tables are built in Prepare from the
prepared parameters only:
- TANH/RSQRT: all 256 INT8 inputs evaluated with the TFLM kernel. RSQRT inputs
  below the zero point make the hardware return status 1 and the reference runs.
- MEAN: binary search over every possible row sum for each output threshold,
  using TFLM's `TfLiteRound(float_mean * scale + bias)`; the function is
  monotonic, so the thresholds are exact.
- QUANTIZE: the same search over float keys in [-512*scale, 512*scale]; inputs
  that TFLM could overflow to int32 fall back.
- SOFTMAX: exp table for every distance 0..255 from gemmlowp; rows up to 128.
- DEQUANTIZE: the single-rounded float product equals TFLM's double product
  rounded once; exponent limits keep it normal.
None reads token ids, masks or lengths.

Tests:
- x86 differential test (`tests/ref_compare/run.sh` on 95f1853): PASS, 186
  inputs byte-identical to pristine TFLM. The new hardware paths are
  `#if defined(__riscv)` only, so this covers the GEMM/BMM/pruning software,
  not the new operators.
- `tests/run_bert_op_hardware.sh` (random data RTL TBs): vector 22 commands /
  19,259 bytes, scalar 11,582 commands, softmax 8,192 cases, npu_block 11,483
  checks, all PASS.
- Board stress firmware: `bert_stress_profile.cc` plus the generated
  `stress_testbench.h` (`make_board_profile.py`) feed the same 186 inputs and
  require the output bytes to equal pristine TFLM exactly. Built with GCC 10
  on 95f1853; not yet run on the board.
- Board stress run on 95f1853 (user run, 2026-12-18): `Total PASS: 186`,
  `Total FAIL: 0`; every output byte equals pristine TFLM. 30,952,973,024
  cycles for 186 samples (166.4M per sample, vs 165.7M on the public five).
  Hardware call counts are exact multiples of 186 (per sample: ADD 50, SUB 17,
  MUL 53, SQDIFF 17, RSQRT 17, MEAN 34, SOFTMAX 8, one each of CAST, QUANTIZE,
  DEQUANTIZE, TANH, GATHER), with 0 errors, so no sample fell back to the CPU.
