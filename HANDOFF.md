# AAML Final Project handoff

Updated: 2026-12-10 (Asia/Taipei)

## Current work

- Workspace branch: `codex/gemm-workspace`.
- Active feature branch: `codex/gemm-kernel`.
- Board detected in WSL as FT2232C/D/H with `/dev/ttyUSB0` and `/dev/ttyUSB1`.
- `main` was pulled to `bf027c1` before branching.

## Requirements to preserve

- Keep the original `make prog`, `make run`, and menu inference flow.
- Do not change `build_SoC.tcl`, AXI interface/settings, memory map, XDC, or mcycle logic.
- Use one clock domain. Any dynamic skip must preserve outputs for arbitrary inputs.
- TFLM edits must live under `Platform/sw/tflm_patches`.

## Next actions

1. Characterize the INT8 fully connected and batch matmul kernels and their tensor layouts.
2. Implement a shared GEMM datapath and integrate it through the existing NPU interface.
3. Test RTL and x86 functional equivalence, then run the board workflow when justified.

## Known evidence

- Prior x86 baseline: five public BERT cases pass; fully connected dominated x86 TSC time.
- Local toolchain exists at `/opt/riscv/bin/riscv32-unknown-elf-*`; pass `TARGET_PREFIX=/opt/riscv/bin/riscv32-unknown-elf` to make.

## Current implementation and test state

- `NPU.v` now contains a four-lane INT8 vector-by-matrix core with AXI burst reads and INT32 result writes. RTL simulation passes a 1032-byte K dimension, three rows, offsets, backpressure, and 4 KiB boundary test.
- `gemm/gemm.h` handles packing, cache coherence, hardware commands, and fallback.
- Both INT8 FullyConnected and BatchMatMul reference paths call the same helper through `Platform/sw/tflm_patches`.
- x86 emulation: five public cases pass, zero failures, 110,010 GEMM helper commands. Host TSC result is in `reports/progress_2026-12-10.md`.
- BatchMatMul matrix packing was reduced from 40,000 to 320 operations across five samples by caching within each batch; the kernel invalidates this cache before each new matrix batch.
- Exact INT32 helper test: 117 cases passed.
- Initial RISC-V firmware build linked successfully with `TARGET_PREFIX=/opt/riscv/bin/riscv32-unknown-elf` and `_zicsr` architecture flag; rebuild after the latest header edits.
- `Platform/sw/project.mk` is required for the custom 8 MB arena and model selection and must be force-added with `git add -f`.
- Final RISC-V firmware rebuild and bootloader build succeeded. Next: Vivado timing/board run and actual cycle profiling.
- `make prog TARGET_PREFIX=/opt/riscv/bin/riscv32-unknown-elf` started at about 14:48 Asia/Taipei on 2026-12-10. Vivado 2024.1 is running synth/impl. Respect the requested roughly five-minute check interval for long jobs.
- RTL bench additionally verifies K=4, invalid K=0, and independent AW/W backpressure. The test passes after these additions.
- At the roughly 14:58 check, synthesis completed, implementation entered `opt_design`, and DRC had zero errors. Wait for the post-route timing report before concluding the 75 MHz build is valid.
- `make prog` failed at placement around 15:00. Synthesized utilization: 95,444 FF, 49,193 LUT, 19 BRAM tiles, 4 DSP. Likely cause: 2048x32 A-vector RAM mapped into 65,536 FF. No bitstream or board programming occurred. Fix RAM inference and rerun.
- Cause confirmed in Vivado synthesis log: asynchronous-reset RAM process. NPU RAM ports now use a clock-only process; RTL simulation passes. Out-of-context NPU synthesis reports 453 FF, 938 LUT, two BRAM tiles. Next run full `make prog` again.
