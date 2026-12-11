# Software optimization summary, 2026-12-11

All measurements below use the bundled BERT INT8 model, the same five public samples, and x86 GEMM emulation. The TSC runs were separate and load-sensitive. They are useful for ranking host bottlenecks, not for claiming board `mcycle` speedup. Every integrated stage passed five public samples and matched its preceding stage byte for byte on five public plus five deterministic token-permutation inputs. The RISC-V firmware compiled and linked after every stage. Board inference remains unverified because the menu startup stalls after `!@#`; board testing is deferred until tomorrow at the user's request.

| Integrated stage | GEMM commands / 5 samples | x86 total TSC / 5 samples | Change from preceding stage |
| --- | ---: | ---: | ---: |
| Four-lane GEMM, before software pruning | 110,010 | 5,835,055,000 | baseline |
| Exact constant attention-path pruning | 72,510 | 5,309,476,060 | −9.0% TSC |
| Exact BatchMatMul row reuse | 34,260 | 5,204,481,859 | −2.0% TSC |
| Exact quantized SOFTMAX row reuse | 34,260 | 4,475,515,720 | −14.0% TSC |
| Exact FullyConnected adjacent-row reuse | 30,525 | 4,246,678,227 | −5.1% TSC |
| Last-layer [CLS]-only FFN | 29,285 | 4,145,306,386 | −2.4% TSC |
| Last-layer [CLS] tail row limit | 29,285 | 4,001,018,537 | −3.5% TSC |

From the first row to the last, GEMM helper commands fall 73.4% and host TSC falls 31.4%. Command count is not a proxy for NPU cycles: FullyConnected and BatchMatMul commands have very different matrix sizes, and CPU kernels and cache coherence add time. Reports for each feature give the exact proof conditions and detailed evidence.

The most recent host profile is led by FULLY_CONNECTED (2.713B TSC), ADD (0.602B), MUL (0.191B), SQUARED_DIFFERENCE (0.149B), MEAN (0.143B), and SUB (0.126B). The final-layer rowwise tail candidate has been implemented and validated. A hardware candidate is matrix tiling/reuse across multiple input rows to avoid rereading FC weights, but this needs new RTL, cycle simulation, post-route timing, and eventual board measurements; it is not implemented here.

Final standalone Vivado 2024.1 synth/impl completed without `make prog` or board programming. At 75 MHz, post-route setup WNS is +0.058 ns with zero failing endpoints, hold WHS is +0.010 ns, and all timing constraints are met. SoC use is 28,750 LUT, 30,239 FF, 21 BRAM tiles and 4 DSP blocks; the NPU instance uses 862 LUT, 532 FF and two RAMB36 blocks. Hardware sources are unchanged from the earlier implementation, and these physical results are identical. The generated four `.xci` metadata diffs were restored. Reports are under `Platform/build/reports/` and the Vivado log is `/tmp/aaml_final_softopt_vivado.log` in WSL. Board `mcycle` remains unavailable, and no board programming is part of today's work.
