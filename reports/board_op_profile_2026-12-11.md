# Board per-op profile, 2026-12-11

Build: `main` at 75b8332 plus the profiler on `feat/op-profiler` (menu `l -> o`). Board at 75 MHz, built with GCC 10. The profiler adds two `mcycle` reads per node and per GEMM command, so a profiled Invoke takes about 1.3% more cycles than `t` (3.286G vs 3.243G). Outputs still PASS under profiling.

## Totals

| | test 1 (2 valid tokens) | test 4 (125 valid tokens) |
| --- | ---: | ---: |
| Invoke cycles | 3,285,585,180 | 3,286,785,234 |
| Sum of node cycles | 3,282,544,785 | 3,283,754,830 |
| Graph overhead | 3,040,395 | 3,030,404 |
| Nodes skipped / constant-filled | 42 / 7 | 42 / 7 |

The two samples differ by under 0.04%, which confirms that padded rows are fully computed.

## By op type (test 1)

| op | calls | cycles | share |
| --- | ---: | ---: | ---: |
| FULLY_CONNECTED | 38 | 1,200,768,986 | 36.5% |
| ADD | 67 | 748,266,679 | 22.7% |
| MUL | 53 | 378,160,436 | 11.5% |
| MEAN | 34 | 326,089,675 | 9.9% |
| SUB | 18 | 239,419,797 | 7.2% |
| SQUARED_DIFFERENCE | 17 | 236,036,525 | 7.1% |
| BATCH_MATMUL | 10 | 81,555,181 | 2.4% |
| SOFTMAX | 8 | 44,967,410 | 1.3% |
| TRANSPOSE | 20 | 17,638,828 | 0.5% |
| RESHAPE | 21 | 7,478,665 | 0.2% |
| others (RSQRT, TANH, GATHER, ...) | | about 2.2M | 0.1% |

## GEMM helper (`aaml_gemm::DotRows`, test 1)

| src | calls | prep | npu | post | matrix bytes | NPU rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FC | 3,504 | 14.6M | 925.4M (28.1%) | 4.8M | 2,296,120,320 | 2.48 B/cycle |
| BMM | 2,321 | 9.6M | 30.4M (0.9%) | 1.9M | 18,629,632 | 0.61 B/cycle |

- The FC CPU side (requantization and loops outside `DotRows`) is 1,200.8M − 925.4M − 14.6M − 4.8M = **255.9M (7.8%)**.
- The FC NPU streams weights at 2.48 B/cycle, which is 62% of the 32-bit AXI ceiling of 4 B/cycle.
- Each input row re-reads the whole weight matrix, giving 2.30 GB of weight traffic per inference.
- The top nodes are the 7 full-length FFN FCs: up-projection (512→2048) about 81–83M each, down-projection (2048→512) about 49.5–50M each.

## Findings

1. **Elementwise int8 ops take 58.7%** (ADD + MUL + MEAN + SUB + SQUARED_DIFFERENCE = 1.928G), more than FC.
   - A 125×512 residual ADD costs about 32.5M cycles, roughly **508 cycles per element**.
   - TFLM's int8 `AddFunc` calls `MultiplyByQuantizedMultiplier` three times per element, each with a 64-bit multiply and shift. On RV32 these go through libgcc helpers.
   - MEAN averages 9.6M per call, about 150 cycles per element.
2. The FC NPU path is 28.1%, and is limited by weight re-reads and bus efficiency.
3. BMM, SOFTMAX, TRANSPOSE and RESHAPE together take under 5%, so they are not worth optimizing now.
4. Graph overhead is 0.1%.

## Candidate next steps, ranked by expected cycles saved per sample

1. **Faster elementwise kernels (CPU only, bit-exact), up to about −1.8G.**
   - For ADD, SUB, MUL and SQUARED_DIFFERENCE with int8 inputs, the output is a pure function of the two input bytes.
   - A 256×256 int8 lookup table built in Prepare (not timed) reproduces the reference result exactly, at about 5–10 cycles per element.
   - Fast paths for non-broadcast shapes and for last-axis MEAN.
   - Fallback when the quantization parameters do not fit.
2. **Multi-row FC weight reuse in the NPU (hardware), up to about −0.75G.** Load M input rows, stream each weight once, compute M×4 MACs per beat.
3. **Padded-row skipping (software, exact under a runtime mask check).** This scales every row-proportional op with the number of valid tokens. It multiplies with 1 and 2.
