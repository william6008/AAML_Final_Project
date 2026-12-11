# Continuous NPU burst-write data

Branch: `codex/npu-write-stream`, based on the validated burst-result implementation. The prior NPU inserts one preparation cycle before every AXI W beat so the inferred result RAM can supply `WDATA`. This change prefetches the next word on each accepted beat and keeps `WVALID` asserted across beats. During backpressure, the current word and `WLAST` remain stable. The first beat still uses the existing preparation state. The AXI width, ports, memory map, clock, and software command interface are unchanged.

The RTL bench compares every INT32 result against an independent signed INT8 dot product, applies AXI backpressure, checks `WLAST` and 4 KiB boundaries, and now asserts that W data/control remain stable while stalled. It passes all three shapes, the scalar operation, K=4, and invalid K=0.

| Shape | Prior burst cycles | Continuous-W cycles | Additional reduction |
| --- | ---: | ---: | ---: |
| N=3, K=1032 | 1,334 | 1,332 | 0.15% |
| N=128, K=64 | 3,484 | 3,403 | 2.32% |
| N=512, K=512 | 85,677 | 85,337 | 0.40% |

These are deterministic RTL testbench cycles, not board `mcycle`. The model-sized case remains dominated by weight reads and MAC work. This change has not run on the board.

An initial two-read-statement RTL version passed full SoC timing at 75 MHz (setup WNS +0.162 ns, hold WHS +0.009 ns), but Vivado implemented the 256-word result buffer as 352 LUTRAMs: NPU area rose to 1,369 LUT and 589 FF, with no RAMB18. This version was not accepted. The final RTL merges both conditions into one synchronous RAM read port. Out-of-context NPU synthesis reports 933 LUT, 582 FF, 2 RAMB36 and 1 RAMB18. Full SoC post-route also passed at 75 MHz: setup WNS +0.104 ns, hold WHS +0.009 ns, zero failing endpoints; SoC 28,989 LUT and 30,341 FF; NPU 932 LUT, 557 FF, 2 RAMB36 and 1 RAMB18.

While this experiment was running, a teammate advanced `main` with a 16-row FC block engine and NPU requantization, measuring 3.55 billion cycles across five board samples. This experiment is based on the older single-row NPU and overlaps heavily with that implementation. It remains isolated; its RTL cycle savings must not be treated as an improvement to the current `main` or merged without porting and profiling the new design.
