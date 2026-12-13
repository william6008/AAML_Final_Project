# NPU result burst experiment

Branch: `codex/npu-burst-results`. This experiment keeps the existing 32-bit AXI interface and SoC build script. It buffers up to 256 consecutive INT32 GEMM results in the NPU, then writes them as AXI INCR bursts. A burst ends before a 4 KiB boundary, when the buffer fills, or at the final row. The CPU command interface and software inference flow are unchanged.

The RTL bench checks every result against an independent scalar INT8 dot product with signed offsets. Its AXI model applies address, read-data, and write-data backpressure and rejects bursts crossing a 4 KiB boundary. It also tests a K=4 dot product, invalid K=0, and the scalar instruction. The original workspace NPU was compiled against the same expanded testbench for comparison.

| Shape | Output address | Original writes | Burst writes | Original idealized cycles | Burst idealized cycles | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N=3, K=1032 | `0x3000` | 3 | 1 | 1,335 | 1,334 | −0.1% |
| N=128, K=64 | `0xAFC0` | 128 | 2 | 3,857 | 3,484 | −9.7% |
| N=512, K=512 | `0x5AFC0` | 512 | 3 | 86,182 | 85,677 | −0.6% |

The output addresses deliberately cross 4 KiB boundaries in the two larger cases. These cycles are from a deterministic RTL AXI test model, not FPGA `mcycle`; actual DDR transaction overhead may differ. At N=512, the repeated weight reads and MAC work dominate this change. Board inference is deferred at the user's request.

Standalone Vivado 2024.1 synth/impl completed without `make prog` or board programming. At the unchanged 75 MHz clock, post-route setup WNS is +0.175 ns (TNS 0, zero failing endpoints) and hold WHS is +0.009 ns (THS 0). All user timing constraints are met. SoC use is 28,989 LUT, 30,385 FF, 21.5 BRAM tiles, and 4 DSP blocks. The NPU instance uses 928 LUT, 557 FF, 2 RAMB36 and 1 RAMB18, versus 862 LUT, 532 FF and 2 RAMB36 before this experiment. The half BRAM tile is the new result buffer. Reports are in `Platform/build/reports/`; the Vivado log is `/home/william6008/aaml_npu_burst_vivado_retry.log` in WSL.

The first full run ended when WSL restarted during synthesis and left no timing result. The second run completed. Vivado-generated `.xci` metadata diffs were restored after the completed run. This physical result is for the burst-write RTL; board inference and actual `mcycle` remain unmeasured.

A teammate independently validated the preceding `codex/gemm-workspace` RTL on the board with the course GCC 10 toolchain: five public tests passed at about 3.24 billion `Invoke()` cycles each. That measurement predates this burst-write change. The burst variant still needs board validation and a before/after `mcycle` comparison.
