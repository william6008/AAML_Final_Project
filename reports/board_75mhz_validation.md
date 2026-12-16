# 75 MHz board validation

Validated on Arty A7-100T from source `fdfeccf` with PLATFORM_CLOCK_HZ set to 75000000. The default original `bert_medium_int8.tflite` model was used. The course GCC 10.1 toolchain built firmware serially with the original Makefiles. The isolated firmware build passed `APP_DEFINES=-DPLATFORM_CLOCK_HZ=75000000u` and used a separate BUILD_DIR.

## Results

| Mode | Five-input Invoke cycles | Five-input time | Golden tests |
| --- | ---: | ---: | --- |
| GEMM NPU plus CPU kernels, menu b | 3,558,082,666 | 47.441 s | 5/5 PASS |
| GEMM NPU plus added operators, menu t | 1,028,690,560 | 13.715 s | 5/5 PASS |

All five output byte sequences matched between b and t. Both runs reported zero vector errors. Hardware calls in t were ADD/SUB/MUL/SQDIFF 250/85/265/85, RESHAPE/SLICE/TRANSPOSE/GATHER 100/5/100/5, TANH/RSQRT/MEAN 5/85/170, CAST/QUANTIZE/DEQUANTIZE 5/5/5, and SOFTMAX 40.

The user-provided 70 MHz run passed 5/5 with 1,016,123,097 cycles and 14.516 s. The measured 75 MHz run reduced elapsed inference time by about 5.5%, while using about 1.2% more cycles. This is a comparison of one measured run at each frequency.

## Timing and build evidence

The full SoC completed route and bitstream generation at 75 MHz. Setup WNS +0.136 ns, hold WHS +0.012 ns and pulse-width slack +0.206 ns. All user timing constraints were met, with zero failing endpoints.

Local artifacts are under `Platform/build/clock-75/Platform/build/`. The bitstream is `out.bit`, firmware is `sw/main.bin`, and `reports/` contains `post_route_timing_summary.rpt`, `submission-sw-serial.log`, `board-prog.log` and `board-console.log`.

- Bitstream SHA-256 `927718e9498ff9a4cf8d9e7aefd6d5dee09b0d1b628cd683f21cea98619920bd`
- Firmware SHA-256 `c9bec4c2fa50a1977559dd3bc71323f8c6bf21ccb34f11161874a15ecee6bfe4`

Programming used the original `hw/program.tcl`; upload used the original `sw/upload.py` with the prebuilt firmware. An external console helper selected b, t, l and o and captured UART output. The final fresh-clone `make prog && make run` grading workflow remains to be validated after integration.

## Per-operator board profile

Collected with l then o after the accelerated t run. This profiles one input and adds counter instrumentation overhead.

```text
--- Per-op profile ---
Elementwise fast path: enabled, nodes served add/sub 18 mul 0 sqdiff 0 mean 0 lut 16
Invoke cycles:          207289693
Sum of node cycles:     203952078
Graph overhead:           3337615
Nodes skipped: 42, constant-filled: 7

op                      calls       cycles    share
BATCH_MATMUL               10     82985549  40.0%
FULLY_CONNECTED            38     70634701  34.0%
ADD                        67     16683590   8.0%
MUL                        53     11964634   5.7%
SOFTMAX                     8      5389037   2.5%
SUB                        18      3926573   1.8%
TRANSPOSE                  20      3665859   1.7%
SQUARED_DIFFERENCE         17      3606853   1.7%
RESHAPE                    21      2703238   1.3%
MEAN                       34      2190572   1.0%
GATHER                      1       131217   0.0%
RSQRT                      17        44909   0.0%
QUANTIZE                    1         7516   0.0%
STRIDED_SLICE               1         5855   0.0%
TANH                        1         4967   0.0%
CAST                        1         4184   0.0%
DEQUANTIZE                  1         2824   0.0%

GEMM (DotRows) breakdown, share of Invoke:
src     calls         prep          npu         post  matrix_bytes  B/kcycle
FC        234      2622779     56492758       961083     150733824      2668
      share: prep   1.2%  npu  27.2%  post   0.4%
BMM      2321      9714389     30553204      1817206      18629632       609
      share: prep   4.6%  npu  14.7%  post   0.8%

```
