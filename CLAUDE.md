# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

AAML 2026 final project, a group repo: accelerate BERT-Medium INT8 (sequence length 125, 2 logits) on a TinyRISC-V SoC on an Arty A7-100T (xc7a100tcsg324-1). The SoC has an RV32IM CPU and a custom NPU and runs TensorFlow Lite Micro. Spec: https://nycu-caslab.github.io/AAML2026/_sources/project/final_project.md.

Grading runs the stock `make prog && make run`, then menu inference on the 5 public samples plus hidden ones. The score is set by latency rank, and outputs must stay within 0.01% tolerance. The deadline is 2026-12-24 10:00, counting the last commit on `main`.

## Hard rules (spec + TA rulings)

- **Never edit `tflite-micro/`.** All TFLM changes go in `Platform/sw/tflm_patches/`, which is overlaid on a copy of `tflite-micro` at build time.
- **Do not change:**
  - `build_SoC.tcl`, `.xdc`, or the memory map
  - AXI master/slave count or AXI settings, or the NPU M_AXI width (32-bit)
  - mcycle or perf-counter logic
  - the `make prog` / `make run` / menu flow
- **One clock domain only**, with no separate NPU clock.
  - The clock is set by `PLATFORM_CLOCK_HZ` in `Platform/sw/app/platform_config.h`, in 5 MHz steps.
  - Post-route slack must be ≥ 0. `run_hw.sh` prints WNS after `make prog`.
  - Vivado rewrites the BD/`.xci` clock-wizard metadata when the clock changes. Commit that diff only when it is a real clock change; otherwise revert it.
- **Allowed:**
  - CPU microarchitecture changes
  - Prepare-time preprocessing and offline `.tflite` graph rewrites. Document these in `README.md`, which the TAs read.
  - Op fusion
  - Dynamic skips, but only when they are mathematically exact for *any* input. Hidden tests use seq 125 with a contiguous 1s-then-0s attention mask.
- **Timing scope:** only `Invoke()` is inside the mcycle window (`app/tflm_runner.cc`). `AllocateTensors` / Prepare runs once and is not timed.
- **`Platform/sw/project.mk` is git-ignored but must be committed** with `git add -f`, or grading falls back to defaults: no model and a 256 KB arena. It must select `MODEL_FILE := bert_medium_int8.tflite`, `MODEL_PROFILE := bert_stream_fe` and `TENSOR_ARENA_SIZE := 8000000`.

## Commands

Run these from `Platform/`. Tools: Vivado 2024.1, the `riscv64-unknown-elf-*` toolchain (the default `TARGET_PREFIX`), and Python 3 with pyserial. The environment is WSL2, with the FTDI board attached via usbipd.

**Always build with the course toolchain, SiFive GCC 10.1 `riscv64-unknown-elf`.** Grading uses it.
- An image built with `/opt/riscv` riscv32 GCC 16 hangs on the board after `!@#`.
- GCC 10 rejects `_zifencei`, and with `-march=rv32im_zicsr` it fails to find the `rv32im/ilp32` multilib (`cannot find -lstdc++`).
- Keep the boot Makefile on `rv32imf/ilp32f` and the sw `ARCH_FLAGS` default on `rv32im`.

```bash
make prog        # boot ROM hex + synth/impl (skipped if hw/srcs, boot hex, platform_config.h older than build/out.bit) + program FPGA
make run         # start Vivado JTAG-AXI server (port 3122), build sw, upload build/sw/main.bin, open UART menu
make sw_build    # software only -> build/sw/main.bin (no board needed)
make sw_clean    # needed after changing only -D flags/TENSOR_ARENA_SIZE; objects don't rebuild on flag changes
```

Without a `project.mk`, pass the model on the command line:

```bash
make sw_build MODEL_FILE=bert_medium_int8.tflite MODEL_PROFILE=bert_stream_fe TENSOR_ARENA_SIZE=8000000
```

On the board, menu key `t` runs TFLM inference over the public samples and prints PASS/FAIL and `Invoke()` cycles. Under `l`, `a` runs the basic platform tests. Project menu items are registered in `sw/project/proj_menu.cc`. One BERT sample now takes about 10 s on the board (`main`, a3b82bf); still validate on x86 first, since a board round trip costs a full `make prog`.

### Host (x86) builds

These have no board and no RTL. `x86_sw/` and `x86_sw_reduce_compute/` are standalone host builds of the same model, profile and menu. They use the host compiler, emulate the NPU in software, and report x86 TSC instead of mcycle.

```bash
make -C x86_sw -j6 && ./x86_sw/build/main        # press t in the menu
make -C x86_sw_reduce_compute -j6
AAML_DISABLE_REDUCE_COMPUTE=1 AAML_DUMP_OUTPUT_BYTES=1 ./x86_sw_reduce_compute/build/main   # baseline vs. optimized output bytes
```

Each x86 tree overlays **its own** `tflm_patches/` copy, not `Platform/sw/tflm_patches`. Changes must be mirrored by hand, or the x86 result does not describe the board build. TSC numbers rank host bottlenecks only; never quote them as board speedup.

## Architecture

**CPU ↔ NPU.**
- The CPU issues R-type `CUSTOM-0` (opcode 0x0B) instructions to `Platform/hw/srcs/NPU.v`:
  - `funct3` / `funct7` select the operation.
  - `rs1` / `rs2` are the operands.
  - The 32-bit result returns in `rd` through the `NPU_start` / `NPU_done` handshake.
- Software wrappers are `cfu_op0..7(funct7, rs1, rs2)` in `sw/app/cfu.h`.
  - `funct7` is spliced into inline asm, so it must be a compile-time literal.
  - Building with `USE_SOFTWARE_CFU=1` uses `app/software_cfu.cc` instead of the hardware.
- The NPU is also its own 32-bit AXI4 master to shared DDR3 (0x60000000, 256 MB). That path is separate from the CPU D-cache, which uses 32-byte lines.
  - Before the NPU reads CPU-written data: `cbo_clean`, then `fence`.
  - Before the CPU reads NPU-written data: `cbo_invalidate` (`sw/app/cbo.h`).
- `NPU.v` commands go on `funct3=3`, selected by `funct7` (decoded on `[3:0]`); the full table is in `README.md`.
  - 0–3: single-row GEMV (A/B base, C base + `{N,K}`, offsets, run). BMM uses it through `aaml_gemm::DotRows`.
  - 4/5: block mode, up to 16 activation rows per weight pass, INT32 output.
  - 6/7/8: block + requant, up to 32 rows per weight pass (bias, TFLM double-rounding requant, clamp), INT8 rows written by the NPU. Per-tensor INT8 FC uses it through `fc_block::Run` (`reference/integer_ops/fully_connected.h`) and `aaml_gemm::DotRowsBlockRequant` (`gemm/gemm.h`).
  - RTL tests are in `tests/` (`run_npu_block.sh`, `ooc_npu.tcl`).

**Software build.**
- `sw/Makefile` copies `tflite-micro` into `build/sw/src` and overlays `sw/tflm_patches/`.
- It embeds the `.tflite` as `build/sw/model_data.c`.
- It links `app/`, `project/`, `runtime/` (crt0, linker script, syscalls) and `models/<profile>_profile.cc`:
  - The profile feeds the inputs from `models/public_testbench.h` and checks the golden logits.
- Ops must be registered in `sw/project/tflm_ops.cc`, and `kTflmResolverOpCount` in `tflm_ops.h` must be at least the number registered.
- The model's compute is about 96% FULLY_CONNECTED and about 4% BATCH_MATMUL. Both are INT8 reference kernels, so the accelerated paths are patched copies of `reference/integer_ops/fully_connected.h` and `reference/batch_matmul.h`.

**Boot flow.**
1. The BRAM bootloader (`hw/boot/start.s`, baked into the bitstream) prints `SYNC`.
2. `sw/upload.py` writes `main.bin` (about 42 MB with the model) into DDR through the JTAG-to-AXI Vivado server, then sends `D`.
3. The bootloader jumps to 0x60000000.
4. `runtime/crt0.s` prints `!`, `@`, `#` around BSS clear and static init, just before `main`. That shows how far boot got.

**CPU.** `Platform/hw/srcs/sources_1/imports/` holds the decoupled-frontend CPU with a pipelined I-cache, ported from CUSTOM_SoC_Platform. It meets 75 MHz with Fmax ≈ 77 MHz, so 80 MHz needs timing work. `icache_plus.v` is the old I-cache and is no longer instantiated.

## Branches and records

- **`main`:** CPU port at 75 MHz, GEMM NPU, exact pruning, elementwise fast paths (O1), FC block NPU with requant (O2), plus the x86 trees.
  - Board result (a3b82bf): 5/5 PASS, about 0.711G cycles per sample, 3.55G for 5.
- **`codex/*` branches:** one per feature. `codex/gemm-workspace` is the integration branch.
- **Status and evidence:** status is in `HANDOFF.md`, per-feature evidence in `reports/*.md`.
- **Work log:** `records/<YYYYMMDD>.md`, append-only.

## Board gotchas

- `make kill_server` uses `killall` (from `psmisc`). If `killall` is missing, a stale Vivado server survives and the upload hangs after `SYNC`. Check with `pgrep -a "vivado|hw_server"`.
- `upload.py` waits only 45 s for the JTAG server, but cs_server can take 2–4 min. If it reports "Vivado server failed to start", wait for port 3122, then retry.
- If Vivado reports no `hw_axi` / "no supported debug core", the FPGA has reverted, for example to the flash image. Reprogram `build/out.bit`, then restart the server.
- The bootloader does not invalidate the D-cache. Uploading a changed binary without reprogramming can corrupt the image. Use `make prog && make run` after software changes.
- Globals with vtables may not get constructed in this runtime, which causes a silent hang. Prefer placement `new` inside functions.
- crt0 clears only `[__bss_start, __bss_end)`. `runtime/linker.ld` must keep `.sbss` / `.scommon` inside it; otherwise small statics hold garbage (this caused the old printf garbage after a BERT run).
