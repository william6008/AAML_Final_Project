# Final submission validation

The submission candidate combines the operator hardware from `25883ed`, the small-copy threshold from `d05c8f7`, the validated 75 MHz clock from `ba74379`, and BMM block dispatch from `a8ff8ad` ported in `36c0b5b`. It uses the original course model and the five public fixtures.

## Board comparison

All rows measured the complete Invoke interval for five public samples on Arty A7-100T. Both b and t passed all five golden tests. Every output byte matched between modes and across the two 75 MHz revisions. Both runs reported zero vector errors.

| Candidate and mode | Clock | Total cycles | Total time |
| --- | ---: | ---: | ---: |
| Operator hardware before BMM dispatch, b | 75 MHz | 3,558,082,666 | 47.441 s |
| Operator hardware before BMM dispatch, t | 75 MHz | 1,028,690,560 | 13.715 s |
| Operator hardware with BMM dispatch, b | 75 MHz | 3,395,909,362 | 45.278 s |
| Operator hardware with BMM dispatch, t | 75 MHz | 859,144,012 | 11.455 s |

The BMM change reduced accelerated Invoke cycles by 16.48%. For profiled sample 1, BMM GEMM commands fell from 2,321 to 449, and matrix bytes from 18,629,632 to 3,653,632. Profiling adds instrumentation overhead and is recorded separately from the t measurements.

Local board UART logs are `Platform/build/clock-75/Platform/build/reports/board-console.log` and `Platform/build/final-validation/bmm-board-console.log`.

## Correctness checks

- Host GEMM emulation compared 1,545 node outputs and logits over all five public inputs with zero differences against the reference paths.
- BMM directed tests passed all 72 mixed-row, alignment and offset cases, including AddressSanitizer and UndefinedBehaviorSanitizer runs.
- RTL regression passed the original single-row test and all nine seed/read-latency combinations, and detected all 20 injected faults.
- The earlier operator hardware tests passed 22 vector commands, 11,582 scalar commands and 8,192 exact Softmax reciprocal/requantization cases.
- The course model, public fixtures, vendor TFLM source, build Tcl and constraints match the course baseline. Makefiles match the original main branch.

The host runner supplies five fixtures. An initial request for ten samples exceeded that fixture set and aborted. The completed five-sample run and directed BMM tests provide the results above.

The host reference and optimized model runs share the existing Prepare-time graph pruning. Directed BMM tests provide a separate arithmetic comparison for the added dispatch.

## Profile after BMM integration

```text
--- Per-op profile ---
Elementwise fast path: enabled, nodes served add/sub 18 mul 0 sqdiff 0 mean 0 lut 16
Invoke cycles:          172120843
Sum of node cycles:     168781988
Graph overhead:           3338855
Nodes skipped: 42, constant-filled: 7

op                      calls       cycles    share
FULLY_CONNECTED            38     70531157  40.9%
BATCH_MATMUL               10     47766370  27.7%
ADD                        67     16698181   9.7%
MUL                        53     12030818   6.9%
SOFTMAX                     8      5390311   3.1%
SUB                        18      3982147   2.3%
TRANSPOSE                  20      3668015   2.1%
SQUARED_DIFFERENCE         17      3610803   2.0%
RESHAPE                    21      2705474   1.5%
MEAN                       34      2194131   1.2%
GATHER                      1       131929   0.0%
RSQRT                      17        47631   0.0%
QUANTIZE                    1         7441   0.0%
STRIDED_SLICE               1         5752   0.0%
TANH                        1         4988   0.0%
CAST                        1         4021   0.0%
DEQUANTIZE                  1         2819   0.0%

GEMM (DotRows) breakdown, share of Invoke:
src     calls         prep          npu         post  matrix_bytes  B/kcycle
FC        234      2611991     56402832       950219     150733824      2672
      share: prep   1.5%  npu  32.7%  post   0.5%
BMM       449      7564987      4849422      1009099       3653632       753
      share: prep   4.3%  npu   2.8%  post   0.5%

```

## Clean tracked-source build

A tracked-source archive of `36c0b5b` was expanded under the original WSL project at `Platform/build/final-clean/`. It began with an empty build directory. Original `make prog` completed synthesis, implementation, timing reports and FPGA programming. Original serial `make sw_build` then built the firmware, and original `make run` rebuilt application files, uploaded firmware and opened the menu. An external console helper selected b, t, l and o.

| Mode | Total Invoke cycles for five inputs | Total time | Golden tests |
| --- | ---: | ---: | --- |
| b | 3,396,276,065 | 45.283 s | 5/5 PASS |
| t | 859,576,126 | 11.461 s | 5/5 PASS |

Both runs reported zero vector errors. Their output bytes matched each other and the preceding BMM board run. The accelerated timing differed from that run by 0.05%.

The clean build met all timing constraints at 75 MHz with WNS +0.136 ns, WHS +0.012 ns and pulse-width slack +0.206 ns. Utilization was 35,425 LUTs, 33,826 registers, 38 BRAM tiles and 98 DSPs.

This validates a clean tracked-source snapshot. Main merge `6880a33` contains the same production files. Subsequent documentation updates record the completed integration and contribution report.

Local evidence is in `Platform/build/final-clean/Platform/build/`. `prog.log` records make prog, `sw-serial.log` records the serial firmware build, `board-console.log` records make run and UART, and `reports/` contains timing and utilization reports.

- `out.bit` SHA-256 `9ffb1b777cd2ee0d3632d015289e772fee753b16449d53d50e18bdfe22f9ad25`
- `sw/main.bin` SHA-256 `a694b4268585410b1088e0cd77eb3b8b2c3939031e9f9bbd31d1e4dcef8156e3`

The following profile was collected after the clean-source t run.

```text
--- Per-op profile ---
Elementwise fast path: enabled, nodes served add/sub 18 mul 0 sqdiff 0 mean 0 lut 16
Invoke cycles:          172200753
Sum of node cycles:     168862929
Graph overhead:           3337824
Nodes skipped: 42, constant-filled: 7

op                      calls       cycles    share
FULLY_CONNECTED            38     70613368  41.0%
BATCH_MATMUL               10     47766502  27.7%
ADD                        67     16698906   9.6%
MUL                        53     12029143   6.9%
SOFTMAX                     8      5390293   3.1%
SUB                        18      3980079   2.3%
TRANSPOSE                  20      3667138   2.1%
SQUARED_DIFFERENCE         17      3614932   2.0%
RESHAPE                    21      2705166   1.5%
MEAN                       34      2193223   1.2%
GATHER                      1       131338   0.0%
RSQRT                      17        47757   0.0%
QUANTIZE                    1         7339   0.0%
STRIDED_SLICE               1         5760   0.0%
TANH                        1         4979   0.0%
CAST                        1         4158   0.0%
DEQUANTIZE                  1         2848   0.0%

GEMM (DotRows) breakdown, share of Invoke:
src     calls         prep          npu         post  matrix_bytes  B/kcycle
FC        234      2612400     56488069       950282     150733824      2668
      share: prep   1.5%  npu  32.8%  post   0.5%
BMM       449      7565029      4849142      1009326       3653632       753
      share: prep   4.3%  npu   2.8%  post   0.5%

```

## Final cache integration on the board

On December 18 the read-only matrix and bias cache clean guard from `e0c424b` was integrated as `70530a7`. The course toolchain built the firmware with the original Makefiles and serial `make sw_build`. Original `hw/program.tcl` programmed the exact clean-source 75 MHz bitstream listed above, and original `sw/upload.py` loaded the new firmware. A fresh baseline replay ended before inference because UART missed `SYNC`. The comparison uses the two earlier board runs, including the same bitstream and original firmware in the clean-source run.

| Mode and run | Five-input Invoke cycles | Golden tests |
| --- | ---: | --- |
| b | 3,375,713,071 | 5/5 PASS |
| t, run 1 | 828,455,379 | 5/5 PASS |
| t, run 2 | 828,455,365 | 5/5 PASS |
| t, run 3 | 828,456,332 | 5/5 PASS |

All four runs reported zero vector errors and matched the earlier main firmware logits byte for byte. Median t was **828,455,379 cycles, 11.046 seconds**. This is 3.62% below the clean-source BMM run and 3.57% below the earlier BMM run. Host FC and BMM regressions passed 230 and 72 cases respectively. Linked ELF symbols placed the model in `.rodata`.

The sample 1 profile measured FC at 64,322,697 cycles (38.7%) and BMM at 47,861,667 cycles (28.8%). FC fell 8.91% from the clean-source BMM run, while BMM GEMM command count stayed at 449. The complete UART and profile log is `Platform/build/cache-integration/candidate-board.log`. Firmware SHA-256 is `dfb55b24eae3fd494ca1a93ac87bce633ecc2fcfe5f3e1300b6d330ecb8d24f1`.
