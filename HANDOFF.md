# AAML Final Project handoff

Updated: 2026-12-12 (Asia/Taipei). The deadline is 2026-12-24 10:00: the last commit on `main` counts. The previous chronological log is in `reports/handoff_log_2026-12-10_11.md`.

## Status

### Which branch to check out

| Purpose | Branches (names after `codex/` use that prefix) |
|---|---|
| Board reference | `main` at `a0b90b6` |
| Current software integration | `codex/inference-workspace`, starting at `bmm-block` (`a8ff8ad`), then `softmax-max-ties` |
| Independent RTL candidate from main | `codex/npu-requant-writeback` for FC block output streaming |
| Incremental software baselines, oldest first | `add-pair-lut` → `mul-pair-lut` → `sqdiff-pair-lut` → `sub-pair-lut` → `mul-broadcast-pair-lut` → `add-col-pair-lut` → `bmm-block` |
| Already integrated into main | `gemm-kernel`, `attention-constant-prune`, `attention-row-reuse`, `softmax-row-reuse`, `fc-row-reuse`, `cls-only-ffn`, `cls-tail-row-limit`, `ignore-generated-artifacts` (local branch) |
| Earlier RTL and workspace | `gemm-workspace`, `npu-burst-results`, `npu-write-stream` |
| Rejected row-reuse experiments | `bmm-adjacent-reuse`, `fc-nonadjacent-reuse` |

Compare each candidate with its immediate parent to isolate its contribution. For the RTL branch, use the same firmware on both bitstreams.

- **`main` = a0b90b6** (pushed; latest change was documentation). Board result from a3b82bf: 5/5 public PASS. Per sample: 712,827,148 / 709,745,806 / 709,883,296 / 712,725,543 / 708,582,857 cycles. Total **3,553,764,650**, 4.56x fewer than the previous `main` (75b8332, 16.22G).
- Timing at 75 MHz: WNS +0.136 ns, WHS +0.009 ns, all constraints met. Utilization: LUT 49.5%, BRAM 27.4%, DSP 30.0%.
- Grading flow unchanged: `make prog && make run`, menu `t`. `Platform/sw/project.mk` is tracked.
- **Not yet done:** a fresh-clone `make prog && make run` on the board from `main`. Everything so far ran from a working tree.
- **Isolated software experiment:** `codex/add-pair-lut` precomputes up to 40 exact two-input INT8 ADD tables in Prepare (2.5 MiB BSS). Five-sample x86 A/B: 1,545 node outputs equal and 26 ADD pair-table hits per sample; ADD host TSC 94.0M → 66.7M, whole-model host TSC essentially unchanged. Course GCC 10 firmware links. No board run, no RTL change, and no merge into `main`. See `reports/add_pair_lut_experiment.md`.
- **Follow-on isolated experiment:** `codex/mul-pair-lut` builds on the ADD branch and adds up to 32 exact two-input INT8 MUL tables (2 MiB more BSS). Five-sample x86 A/B: 1,545 node outputs equal, 17 MUL table hits per sample; MUL host TSC 117.9M → 91.2M in one load-sensitive run. Course GCC 10 firmware links, with BSS ending at 0x635fb5a0 below the stack. No board run or merge into `main`. See `reports/mul_pair_lut_experiment.md`.
- **Further isolated experiment:** `codex/sqdiff-pair-lut` builds on the MUL branch and adds up to 24 exact INT8 SQUARED_DIFFERENCE pair tables (1.5 MiB more BSS). Five-sample x86 A/B: 1,545 node outputs equal, 17 SQDIFF table hits per sample; SQDIFF host TSC 38.9M → 9.6M in one run. Course GCC 10 firmware links, with BSS ending at 0x6377c864 below the stack. No board run or merge into `main`. See `reports/sqdiff_pair_lut_experiment.md`.
- **Latest isolated experiment:** `codex/sub-pair-lut` builds on SQDIFF and adds up to 24 exact INT8 SUB pair tables (1.5 MiB more BSS; combined four types 7.5 MiB). Five-sample x86 A/B: 1,545 node outputs equal, 17 SUB table hits per sample; SUB host TSC 41.8M → 8.0M in one run. Course GCC 10 firmware links, with BSS ending at 0x638fdc68 below the stack. No board run or merge into `main`. See `reports/sub_pair_lut_experiment.md`.

- **Newest isolated experiment:** `codex/mul-broadcast-pair-lut` builds on SUB and extends the MUL pair table to last-axis row broadcast. MUL table hits rise from 17 to 34 per sample; five-sample x86 A/B compares 1,545 node outputs with zero differences. Capacity is 48 MUL tables (3 MiB), combined four types 8.5 MiB. Course GCC 10 firmware links, with BSS ending at 0x639fe4a8. Warmed x86 timing did not show a reliable improvement; the board profile must decide whether to merge. See `reports/mul_broadcast_pair_lut_experiment.md`.

- **Newest isolated experiment:** `codex/add-col-pair-lut` builds on MUL row broadcast and extends the ADD table to attention-mask column broadcast. ADD table hits rise from 26 to 34 per sample; five-sample x86 A/B compares 1,545 node outputs with zero differences. The existing 40-table cap and 8.5 MiB combined BSS are unchanged. Course GCC 10 firmware links. Warmed x86 timing does not show a reliable improvement; the board profile must decide whether to merge. See `reports/add_column_pair_lut_experiment.md`.
- **Pair-table-only candidate:** `codex/add-col-pair-lut` at `db6c80e` contains all six experimental commits above. On the board, compare it with `main` using the unchanged `make prog && make run` and menu `t` (five public samples), then `l` → `o` for per-node cycles. Record total `mcycle` and ADD/MUL/SQUARED_DIFFERENCE/SUB cycles for both images. Only merge after the candidate passes 5/5 and the measured benefit justifies its 8.5 MiB table BSS and Prepare work.
- **BMM block experiment:** `codex/bmm-block` builds on the cumulative pair-table branch and dispatches consecutive nonduplicate INT8 query rows to the existing 16-row NPU command. Five public x86 samples: BMM commands 11,750 → 2,390, with 128 block commands per sample. Ten-input A/B (five public and five deterministic token reversals): 3,090 node outputs equal. A 72-case mixed-row host test and model-size RTL testbench at three AXI latencies pass; course GCC 10 firmware links. Host emulation TSC regresses, while RTL command timings suggest about 9M cycles per sample of possible NPU savings before CPU costs. No board run or merge into `main`. See `reports/bmm_block_experiment_2026-12-12.md`.
- **BMM comparison point:** `codex/bmm-block` contains the six table experiments plus BMM block dispatch. Compare it with `codex/add-col-pair-lut` to isolate BMM. The next cumulative software revision adds SOFTMAX tie counting. See `reports/softmax_max_ties.md` for host timings and verification.

## What is on `main`

| Step | Commit | Board, 5 samples | What it does | Evidence |
|---|---|---:|---|---|
| GEMM NPU + exact pruning | 75b8332 | 16.22G | 4-lane GEMV NPU for FC/BMM, Prepare-time constant-MUL proof and liveness pruning, row reuse for FC/BMM/SOFTMAX, [CLS]-only tail | `reports/handoff_log_2026-12-10_11.md`, `reports/*_2026-12-11.md` |
| O1 elementwise | 3a0e148 | 9.18G | exact INT8 fast paths for ADD/SUB/MUL/SQDIFF/MEAN (`aaml_ew.h`) | `reports/o1_p3_elementwise_2026-12-11.md` |
| O2-A FC block | c5b5b1f | 4.97G | NPU block mode: 16 activation rows per weight pass (64 DSP MACs); also zeroes `.sbss` | `reports/o2_p3_fc_multirow_2026-12-11.md` |
| O2-B FC requant | 4667b2b | 3.55G | NPU adds bias, requantizes, clamps and writes INT8 rows | `reports/o2b_p3_requant_2026-12-11.md` |

`README.md` (read by the TAs) describes all optimizations, the NPU command table and the exactness argument.

## Where time goes now

- Measured board profile after O1 (`reports/board_op_profile_2026-12-11.md`, 1.84G per sample): elementwise 0.48G, FC 1.20G, everything else about 0.15G.
- O2 cut FC to an estimated 0.05-0.08G, which gives 0.711G per sample, so **elementwise (~0.48G) is now the largest part**. This is an inference from the totals, not a new profile.
- Next step: on the board run `l` then `o` with the current image to get the per-node profile before choosing the next optimization.

## Candidate next steps (ranked by expected gain)

1. **Elementwise, about 0.48G per sample.** The arithmetic path runs at 56-69 cycles per element and the LUT path at about 16.
   - The six isolated pair-table branches implement 2D LUTs for ADD, MUL, SQUARED_DIFFERENCE and SUB, including ADD column broadcast and MUL row broadcast. Measure their FPGA benefit before merging; other ideas are tighter loops or fusing elementwise chains such as LayerNorm.
   - Every change must stay exact for any input. Verify with `x86_sw/tools/run_ew_verify.sh` and `--ew-ab 5`.
2. **BATCH_MATMUL** uses single-row GEMV on `main`. Measure its share before merging the isolated block experiment.
   - `codex/bmm-block` reuses the existing 16-row hardware for eligible BMM rows and keeps byte-exact row reuse and the single-row fallback. RTL simulation suggests a modest gain; board profiling is pending.
   - William's `codex/npu-burst-results` (also merged into `codex/gemm-workspace`, not on `main`) buffers single-row results into AXI bursts. It is RTL-only: idealized -0.6% at N=512.
   - It touches the same `NPU.v` regions as O2, so expect conflicts. Port it only if the board profile shows BMM result writes matter.
3. **Clock.** The CPU limits Fmax to about 77 MHz, so 80 MHz needs CPU timing work. The current slack is thin: worst path is async-reset recovery into the replicated NPU `a_offset_r` flops, +0.136 ns. If RTL grows, take those replicas off the async reset first.

## How to verify a change (cheapest first)

1. **x86 bit-exactness.**
   - `make -C x86_sw GEMM_EMULATE=1 -j6`, then `cd x86_sw && ./build-gemm-emulate/main --ew-ab 5`.
   - It compares every node against the reference with all fast paths and GEMM turned off. It must print `0 differ`.
   - `x86_sw` overlays `Platform/sw/tflm_patches` first and then its own `x86_sw/tflm_patches`.
2. **Host unit tests.** `tests/run_fc_block_test.sh`, `tests/run_requant_golden.sh`, `x86_sw/tools/run_ew_verify.sh`.
3. **RTL.** `tests/run_npu_block.sh`: the old single-row TB plus the block/requant TB, 3 seeds x 3 read latencies, then 20 mutants. Takes about 10 min.
4. **NPU timing alone.** Run from a scratch directory: `vivado -mode batch -source <repo>/tests/ooc_npu.tcl -tclargs <outdir>`. Takes about 8 min.
5. **Full build.** `cd Platform/build/hw && vivado -mode batch -source ../../hw/build_SoC.tcl` (what `make prog` runs, without programming).
   - Afterwards, revert Vivado's `value_permission` rewrites in the four BD `.xci` files unless the clock really changed.
   - Keep their mtimes older than `build/out.bit`, or `make prog` resynthesizes.
6. **Board** (a person runs it). `make prog && make run`, menu `t`. One BERT sample takes about 10 s now.

## Gotchas

- Build only with the course SiFive GCC 10.1 `riscv64-unknown-elf`. `/opt/riscv` GCC 16 images hang after `!@#`.
- crt0 clears only `[__bss_start, __bss_end)`. `linker.ld` now puts `.sbss` / `.scommon` inside it. Before that fix, small statics held garbage: the O1 fast path was silently disabled, and printf printed garbage.
- Globals with vtables are not constructed by this runtime. Use function-local statics or placement new.
- `make kill_server` needs `killall` (psmisc). If the upload hangs after `SYNC`, check `pgrep -a "vivado|hw_server"`.
- If Vivado reports no `hw_axi`, the FPGA reverted (for example to the flash image). Reprogram `build/out.bit`.
- The bootloader does not invalidate the D-cache. After a software change, use `make prog && make run`.
- `funct7` in `cfu_op*` is spliced into inline asm and must be a literal.

## Before 2026-12-24

- [ ] Fresh clone of `main`, then `make prog && make run`, then `t` on the board (5/5 PASS).
- [ ] Final `main` commit before 10:00. Make the repo public afterwards, or the team scores 0.
- [ ] 5-minute presentation at 10:10: each member presents their own part.
- [ ] Keep `README.md` in sync with whatever is merged, especially any Prepare-time preprocessing.
