# Exact two-input ADD lookup experiment

Branch: `codex/add-pair-lut`, based on `main` at `a0b90b6`. Board programming is deferred.

For INT8 ADD nodes whose two input shapes exactly match the output and whose output quantization shift is supported by the existing exact ADD fast path, Prepare builds a 256×256 INT8 output table using that path's TFLM-equivalent quantization. The runtime indexes it with the two input bytes. The table is keyed by all twelve arithmetic/activation parameters; a matching table can be reused when a new interpreter is prepared. All other shapes, unsupported quantization cases, and nodes beyond the fixed capacity use the existing kernel. The 40-table static limit reserves 2,621,440 bytes in BSS, separate from the 8 MB tensor arena. Tables are built during Prepare, outside timed Invoke.

The x86 GEMM-emulation A/B harness compared every node against the reference across five public samples: 1,545 node outputs, zero differences, identical logits. The pair table served 26 ADD nodes on each sample. A runtime switch allowed the same binary to compare pair-table on and off: five-sample ADD time was 94,048,548 versus 66,665,742 host TSC ticks (29.1% lower), while whole-model x86 TSC was 2,900,232,521 versus 2,900,498,270, effectively unchanged because emulated FC dominates. Host TSC is load-sensitive and is not a board speedup measurement.

The course SiFive GCC 10 RV32 firmware built and linked with the original `make sw_build` flow after `make sw_clean` removed stale GCC 16 objects. The resulting `main.elf` contains exactly 0x280000 bytes (2.5 MiB) for `pair_luts`; `__bss_end` is 0x633fab5c, well below the 0x6c000000 stack bottom. `main.bin` is approximately 41 MiB. No Makefile was changed. No RTL changed, so the prior `main` synth/impl result remains the relevant physical implementation; this experiment changes firmware and memory use only.

This is a bounded candidate, not a board-validated speedup. A fresh per-op board profile and inference validation remain necessary before merging into `main`. The existing README documents the new Prepare-time work on this branch.
