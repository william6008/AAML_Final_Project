# AAML Final Project handoff

Updated: 2026-12-11 (Asia/Taipei)

## Current work

- Workspace: `codex/gemm-workspace`. The validated `codex/npu-burst-results` feature has been merged. Isolated `codex/fc-nonadjacent-reuse` and `codex/bmm-adjacent-reuse` branches are rejected experiments outside the workspace.
- `codex/gemm-kernel` includes the completed `codex/attention-constant-prune` feature; both have been merged into the workspace.
- Board detected in WSL as FT2232C/D/H with `/dev/ttyUSB0` and `/dev/ttyUSB1`.
- `main` was pulled to `bf027c1` before branching.

## Requirements to preserve

- Keep the original `make prog`, `make run`, and menu inference flow.
- Do not change `build_SoC.tcl`, AXI interface/settings, memory map, XDC, or mcycle logic.
- Use one clock domain. Any dynamic skip must preserve outputs for arbitrary inputs.
- TFLM edits must live under `Platform/sw/tflm_patches`.

## Next actions

1. Keep the adjacent BatchMatMul and nonadjacent FC hash experiments unmerged: they saved only 13 and 42 commands across five samples, respectively.
2. Teammate board inference now works (2026-12-11, see below): 5/5 public PASS, about 3.24G cycles per sample. The `!@#` stall was caused by building with `/opt/riscv` GCC 16. Always build with the course toolchain `riscv64-unknown-elf` (SiFive GCC 10.1).
3. The newly merged burst-write RTL has passed simulation and 75 MHz timing, but has not run on the board. In the next board session, validate it with the original `make prog` / `make run` menu flow, then collect per-op `mcycle`. Compare padded-row skipping with multirow FC weight reuse for the next feature branch.

## Known evidence

- Prior x86 baseline: five public BERT cases pass; fully connected dominated x86 TSC time.
- Do **not** build with `/opt/riscv/bin/riscv32-unknown-elf-*` (GCC 16): that image stalls after `!@#`. Use the default `riscv64-unknown-elf` (GCC 10.1), which grading uses.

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

## Board result and handoff at 2026-12-10 20:00 Asia/Taipei

- The retry uploaded all 42,655,744 bytes, sent `D`, and jumped to `0x60000000`. UART then printed only `!@#` and no menu. These three bytes are intentionally emitted by `Platform/sw/runtime/crt0.s`: `!` before BSS clear, `@` after BSS clear, `#` after `__libc_init_array`, immediately before `call main`. This localizes the stall to `main`/menu startup or later. Log: `/tmp/aaml_board_run_retry.log`.
- A standalone serial reopen showed an Arty factory LED/GPIO demo, which is not in our firmware. At that point the FPGA had reverted to a design with no JTAG-to-AXI core, confirmed by Vivado `No JTAG-to-AXI Master found`. Do not use that serial probe as evidence that our menu ran. Reprogram the existing `Platform/build/out.bit` before starting `make run` if Vivado reports no `hw_axi`.
- One more bounded board attempt reprogrammed `out.bit` with the existing `Platform/hw/program.tcl`, then ran original `make run`. The server found JTAG-to-AXI, received `SYNC`, uploaded the entire firmware, and again stopped at `!@#`. Sending `t` through the same open interactive session produced no further output for at least 15 seconds. The trailing `t` may be local terminal echo, so it does not prove the menu accepted the key. Log: `/tmp/aaml_board_round3_retry.log`. The interactive session was stopped afterward.
- No board accuracy or cycle number is available yet. Do not quote host TSC or RTL simulation cycles as FPGA mcycle.
- Git: `.gitignore` was changed on `codex/ignore-generated-artifacts` and merged into workspace `codex/gemm-workspace`. The active `codex/gemm-kernel` merged workspace rules. It remains separate from workspace pending board validation. Vivado-generated `.xci` metadata changes were reverted in commit `c67f215`; source AXI settings are unchanged. `Platform/sw/project.mk` remains force-tracked on the GEMM branch for grading.
- 2026-12-11 attention optimization: `codex/attention-constant-prune` adds a Prepare-time exact 256-value proof for constant INT8 MUL outputs and liveness pruning of pure upstream FC/BMM/RESHAPE/TRANSPOSE nodes. Six of eight attention scale paths are constant; five x86 samples pass, GEMM commands 110,010 → 72,510, host TSC 5.835B → 5.309B. An independent x86 comparison matched all output bytes for five public and five deterministically permuted inputs. RISC-V firmware compiled and linked. Standalone Vivado synth/impl passed at 75 MHz: setup WNS +0.058 ns, hold WHS +0.010 ns, 28,750 LUT, 30,239 FF, 21 BRAM tiles, unchanged from previous hardware. See `reports/attention_prune_2026-12-11.md`. No board programming; next bottleneck candidate is repeated attention rows through SOFTMAX and P·V BMM, guarded by exact runtime row equality.
- Pre-board work estimate: 441,216,000 of 3,273,991,168 INT8 GEMM MACs per inference are removed (13.48%), compared with 34.09% fewer helper commands. If GEMM accounts for fraction *f* of board `Invoke()` time and time is MAC-proportional, total time reduction would be `0.1348 × f`; this is conditional, not a board measurement. See the report for assumptions and AXI bandwidth scale.
- 2026-12-11 row-reuse feature: BatchMatMul copies a previously computed output row only after byte-exact runtime comparison of input vectors. Five public and five permuted inputs match the previous version exactly. Five-sample BatchMatMul GEMM commands fall 50,000 → 11,750, total GEMM commands 72,510 → 34,260, and x86 host TSC 5.309B → 5.204B. RISC-V firmware built and linked successfully. See `reports/attention_row_reuse_2026-12-11.md`. No board programming today per user request.
- 2026-12-11 SOFTMAX row-reuse feature: quantized SOFTMAX copies the first row's output after exact runtime input-row comparison. Five public and five permuted x86 inputs match the prior version byte for byte. SOFTMAX TSC 684.8M → 24.4M; total five-sample host TSC 5.204B → 4.476B. RISC-V firmware built and linked successfully. See `reports/softmax_row_reuse_2026-12-11.md`. No board programming today.
- 2026-12-11 FullyConnected row-reuse feature: INT8 FC copies the previous output row only after byte-exact equality of adjacent input rows. Five public and five permuted x86 inputs match the previous workspace exactly. FC commands 22,510 → 18,775; total GEMM commands 34,260 → 30,525; host TSC 4.476B → 4.247B. RISC-V firmware built and linked successfully. See `reports/fc_row_reuse_2026-12-11.md`. No board programming today.
- 2026-12-11 [CLS]-only FFN feature: Prepare validates exact final graph tail and slice constants before limiting two final FCs to row zero. Five public and five permuted x86 inputs match the previous workspace byte for byte. GEMM commands fall 30,525 → 29,285; host TSC 4.247B → 4.145B. Changing the final slice to select row one disables the optimization and restores exactly 248 FC commands on one sample. RISC-V firmware built and linked successfully. See `reports/cls_only_ffn_2026-12-11.md`. No board programming today.
- Combined five-sample host summary is in `reports/optimization_summary_2026-12-11.md`: from the GEMM-only stage to all current software stages, helper commands 110,010 → 29,285 and x86 TSC 5.835B → 4.145B. These are not board mcycle. Final standalone synth/impl passed at 75 MHz: setup WNS +0.058 ns, hold WHS +0.010 ns, 28,750 LUT, 30,239 FF, 21 BRAM tiles. Board testing is deferred until tomorrow.
- `codex/fc-nonadjacent-reuse` was tested only in x86 and rejected: exact outputs passed, but only 42 more GEMM commands were saved across five samples. See `reports/fc_nonadjacent_experiment_2026-12-11.md`; it was not merged or built for RV32.
- `codex/cls-tail-row-limit`: exact graph signature enables temporary one-row shapes for the final residual/LayerNorm/FFN tail, restored before the next Invoke. Five public and five permuted inputs match previous outputs exactly, and a changed slice still disables CLS-only work. GEMM commands stay 29,285; host TSC 4.145B → 4.001B. RISC-V firmware built and linked successfully. See `reports/cls_tail_row_limit_2026-12-11.md`. No RTL changed after the successful 75 MHz synth/impl.
- `codex/bmm-adjacent-reuse` was tested only in x86 and rejected: exact outputs passed, but only 13 more GEMM commands were saved across five samples. See `reports/bmm_adjacent_experiment_2026-12-11.md`; it was not merged or built for RV32.
- `codex/npu-burst-results` buffers up to 256 INT32 results and writes 32-bit AXI INCR bursts, split at 4 KiB boundaries. RTL testbench checks the same arithmetic and AXI backpressure on N=3/K=1032, N=128/K=64, and N=512/K=512. Compared with the previous NPU, idealized cycles are 1335→1334, 3857→3484, and 86182→85677, respectively; the large shape uses 3 bursts instead of 512 single writes. Standalone Vivado 2024.1 synth/impl passed at 75 MHz: setup WNS +0.175 ns, hold WHS +0.009 ns, 28,989 LUT, 30,385 FF, 21.5 BRAM tiles, 4 DSP. NPU uses 928 LUT, 557 FF, 2 RAMB36 and 1 RAMB18. The first synth attempt was lost when WSL restarted; a second completed. Four generated `.xci` metadata diffs were restored. See `reports/npu_burst_results.md`. No board programming or FPGA mcycle measurement in this round.

## Board result 2026-12-11 (SyncMeow)

- Built with GCC 10 after two Makefile fixes:
  - `hw/boot/Makefile` restored to the original `rv32imf/ilp32f`, because GCC 10 rejects `_zifencei`.
  - `sw/Makefile` now uses `ARCH_FLAGS ?= -march=rv32im`, because `rv32im_zicsr` breaks the GCC 10 multilib (`cannot find -lstdc++`). GCC 12+ can override it from the command line.
- `make prog`: setup WNS +0.058 ns, hold WHS +0.010 ns, all constraints met. The menu appears.
- `t`, 5 public samples: 5 PASS / 0 FAIL. Cycles per sample: 3,245,921,962 / 3,242,817,937 / 3,242,027,600 / 3,244,117,206 / 3,244,776,158. Total 16,219,660,863 (216.3 s at 75 MHz), 16.2x fewer cycles than the original software baseline.
- Cycles barely depend on the number of valid tokens, so padded rows are still fully computed.
- Known issue: after inference, `printf("%.6f")` prints garbage. The original CPU does the same, so it is pre-existing. PASS/FAIL is unaffected.
