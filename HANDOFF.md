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

1. Use the original `make run` flow on the connected board and collect accuracy and mcycle measurements.
2. Investigate measured FPGA bottlenecks, then optimize in a new feature branch.
3. Merge the completed GEMM feature into `codex/gemm-workspace` after validation.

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
- Second `make prog` started around 15:04 Asia/Taipei. It is running full synth/impl with the BRAM fix; check at roughly five-minute intervals.
- At about 15:09, full SoC synthesis passed with 29,798 FF, 29,529 LUT, and 21 BRAM tiles. Implementation and timing remain pending.
- At about 15:14, placement and physical optimization passed; routing began. Pre-route DRC: zero errors, one warning. Keep waiting for post-route slack and programming result.
- Second `make prog` completed and programmed the board. Post-route: 28,895 LUT, 30,136 FF, 21 BRAM tiles; WNS -5.054 ns at 75 MHz, so it is not yet spec-compliant. Actual worst setup path is inside NPU, from A-vector BRAM to `accum_r[31]`: 18.263 ns data delay against 13.333 ns period. An earlier reading of the report's MIG path was incorrect; that path has positive slack.
- NPU MAC is now split into product, lane-sum, and accumulator register stages. RTL simulation passes scalar and GEMM including backpressure and boundary checks, 1333 idealized cycles for N=3, K=1032. Full implementation and board validation of this change are pending.
- Third `make prog` launched synthesis and implementation at 15:22:40 Asia/Taipei. It is still running; next status check should be around 15:28, without continuous log polling.
- At 15:28, attempt 3 synthesis completed successfully with zero critical warnings and zero errors. Full implementation and post-route slack remain pending; next check around 15:33.
- At 15:33, attempt 3 implementation is in `route_design` phase 2.3 (update timing). Next check around 15:38.
- Attempt 3 completed at 15:37 and programmed the connected board. Post-route setup WNS +0.058 ns, TNS 0, zero setup failing endpoints at 75 MHz; hold WNS +0.010 ns. SoC utilization: 28,750 LUT (45.35%), 30,239 FF (23.85%), 21 BRAM tiles. NPU: 862 LUT, 532 FF, 2 RAMB36. New worst setup path is in CPU D-cache control, from `FSM_sequential_cs_reg[0]` to a D-cache RAM write enable. Board inference/profiling not yet run.
- Original `make run TARGET_PREFIX=/opt/riscv/bin/riscv32-unknown-elf` started after programming. Interactive output is captured in `/tmp/aaml_board_run_20261210.log`; it is currently rebuilding firmware before JTAG upload.
- First `make run` reached `SYNC` after reprogramming but JTAG upload failed with `Invalid hw_axi handle`: the server retained the old handle after bitstream reconfiguration. No inference ran. Retry uses the original `make run`; after server startup, `/tmp/aaml_reprogram.py` reprograms the existing bitstream and refreshes `::hw_axi` in its Tcl server. The retry is uploading the 42,655,744-byte firmware, about 11% complete, with no error. Log: `/tmp/aaml_board_run_retry.log`.
