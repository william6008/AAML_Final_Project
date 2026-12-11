# O2 P1/P3: FC multi-row NPU (2026-12-11)

Inputs: board profile after O1 (Invoke 1.840G; FC 1.201G = NPU 0.926G + CPU side 0.275G), `gemm/gemm.h`, `Platform/hw/srcs/NPU.v`, model op table. Model: `reports/scripts/o2_model.py`.

## Current design
- `DotRows` computes one activation row against the whole weight matrix (N rows x K). It is called once per activation row, so each FC streams its weights 125 times: 2.30 GB per sample.
- NPU.v: 4 int8 lanes, one B word per cycle at most, a single read burst outstanding, and a 1-word write plus B response after every B row. Measured 2.48 B/cycle (62% of the 32-bit AXI peak). About 76 cycles of fixed cost per B row.
- CPU side per output: bias + per-channel MultiplyByQuantizedMultiplier + clamp + store, about 60 cycles. 4.6M outputs per sample, about 0.275G.
- FC weights are symmetric (zero point 0), per-channel quantized; K in {512, 2048}, N in {512, 2048}; 6 FC per layer, 8 layers.

## Options (per sample; other ops fixed at 0.635G)

| option | NPU | CPU | FC | per sample | 5 samples | MAC lanes |
|---|---:|---:|---:|---:|---:|---:|
| baseline (M=1) | 926M | 275M | 1.20G | 1.84G | 9.18G | 4 |
| A: M=16 rows resident, B streamed once per block, int32 out, CPU requant | 54–62M | 277M | 0.33G | 0.97G | 4.8G | 64 |
| B: A + bias/requant/clamp in NPU, int8 out | 52–60M | 28M | 0.08–0.09G | 0.72G | 3.6G | 64 |
| M=32 variants | -30M more | | | -0.03G | | 128 (DSP over 50% budget) |

M=16 is the sweet spot: 64 DSP48 (27%), A buffer 16 x 2048 B = 32 KB, and M=32 gains only about 0.03G per sample.

## H1 decision
User chose a two-step path: implement A (M=16, int32 out, CPU requant) and verify it on the board, then B (requant in the NPU).

## O2-A implementation (P4/P6)
- `NPU.v`: new commands on funct3=3.
  - funct7=4 sets M (1..16) and the A row stride. funct7=5 runs block mode.
  - The M rows of A are loaded once into 16 inferred BRAM banks (512 x 32 each, K <= 2048). Each B word feeds 16 x 4 MAC lanes. Per B row, the M accumulators go out as one INCR burst of M words to `C + 64*n`.
  - Single-row mode (funct7=3) and the scalar op are unchanged.
- `gemm/gemm.h`: `BlockSupported`, `BlockPrepareMatrix`, `DotRowsBlock` (the emulation path computes the same `C[n*16+m]` layout), plus a `Control` runtime switch.
- `fully_connected.h`: `fc_block::Run` handles 16 rows per weight pass.
  - Rows equal to the previous row still copy its output, as in the per-row path. A block whose rows are all duplicates skips the NPU; trailing duplicates shrink M.
  - The TFLM micro FC kernel calls only the per-tensor `reference_integer_ops::FullyConnected`, which is the path the model uses.

## Verification (all observed)
- `tests/npu_gemm_tb.sv` (old single-row TB) with the new NPU: PASS, 1333 cycles, the same as the original NPU.v.
- `tests/run_npu_block.sh`:
  - `tests/npu_block_tb.sv` uses random AR/R/AW/W/B backpressure, random read latency and a whole-memory compare against a golden dot product. Seeds 1-3 x max latency {0, 12, 40}: 9/9 PASS, 390 checks each. Cases cover M=1/7/13/16, K=4..2048, stride != K, page-crossing A/B, offsets -256..255, single-row after block, and 6 rejects.
  - RTL mutants R1-R8: 8/8 killed.
- x86 GEMM-emulate build, `--ew-ab 5` (reference = every accelerated path off): 1545 node outputs, 0 differ, logits identical; 230 FC block commands per sample.
- `tests/run_fc_block_test.sh`: 22 directed + 200 random FC cases PASS (per-tensor offsets, batch 1..125, duplicate patterns, declined shapes).
  - Mutants: 7/9 killed. The 2 survivors are equivalent: dedup without its size guard is still exact, and the `depth%4` check is implied by `a_stride == depth`.
- GCC 10 board build: rc=0. The binary has funct7=4/5 in the FC block instance. `DotRowsBlock::result` (128 KB) is 64-byte aligned inside .bss; no .sbss sections.

## Prediction for the board (written before the run)
- FC NPU: about 230 block commands, about 30M B words plus about 177K B-row overheads (~95 cycles each) = 45-60M cycles per sample (was 926M).
- FC CPU side: about 0.28G (unchanged requant).
- Per sample: 0.95-1.0G. 5 samples: 4.8-5.0G.
- PASS condition: 5/5 PASS with the same logits as before.

## P5 OOC (tests/ooc_npu.tcl, NPU.v alone, 13.333 ns)
| run | change | WNS | WHS | LUT | DSP | critical path |
|---|---|---:|---:|---:|---:|---|
| 1 | first version | +0.583 | +0.124 | 9752 | 0 | bank BRAM -> offset add -> LUT multiplier (13 levels) |
| 2 | `use_dsp` on block products | +0.760 | +0.167 | 2271 | 64 | `a_offset_r` fanout to 64 DSPs (81% route) |
| 3 | `max_fanout = 16` on offsets | +1.519 | +0.124 | 2285 | 64 | original single-row path `a_words` -> `p1_r` |

## P8 review (independent Sonnet agent, diff + requirements + raw results only)
- No correctness bug found.
- Testbench gaps it named, now closed:
  - AXI VALID/payload stability checker (about 380-420 checks per run).
  - SLVERR injection on R and on B, each expecting status 2.
  - Mutants R9 (status ignores AXI errors) and R10 (WDATA changes before handshake).
- `run_npu_block.sh`: 9/9 PASS, 10/10 mutants killed.

## P9 full build (build_SoC.tcl, out.bit 16:43)
- WNS +0.345 ns, WHS +0.007 ns, 0 failing endpoints. The worst setup path is CPU dcache FSM -> frontend prediction queue (clk_out2), not the NPU.
- NPU: 2280 LUT, 1168 FF, 2 RAMB36 + 16 RAMB18, 64 DSP.
- Top: LUT 47.9%, BRAM tiles 21.5%, DSP 28.3%.
- Vivado rewrote `value_permission` metadata in 4 BD `.xci` files (values unchanged). Reverted, with mtimes kept older than out.bit so `make prog` does not resynthesize.

## P10 board result (user run, menu `t`, 2026-12-11)
- 5/5 PASS. Cycles per sample: 994,957,963 / 991,686,943 / 992,132,710 / 995,581,340 / 992,534,482.
- Total 4,966,893,438 (O1: 9,181,657,168; main baseline: 16,219,660,863).
- Prediction was 0.95-1.00G per sample and 4.8-5.0G total; measured 0.993G and 4.97G, inside the range.
- The printf lines now print real values (`Actual=0.076653`), so the linker.ld `.sbss` fix also removed the old printf garbage.
- Spec targets: 5-sample <= 6.0G met; stretch <= 4.0G not yet (next: O2-B, requant in the NPU).
