# rtl-loop P0 spec: round 2 optimizations

Status: **APPROVED at H0** by the user on 2026-12-11. Owner of O1, O2 and O3: SyncMeow (with Claude).
Baseline: `main` 75b8332 (CPU port, 75 MHz, GEMM NPU, exact software pruning), plus the per-op profiler on `feat/op-profiler`.

This round covers three optimizations:

| ID | Item | Layer |
| --- | --- | --- |
| O1 | Elementwise int8 lookup tables + fast paths | CPU software |
| O2 | FC multi-row weight reuse | NPU RTL + software |
| ~~O3~~ | ~~Padded-row skipping~~ — **dropped 2026-12-11** (not exact, see §3) | — |

---

## 1. Final project spec (binding; every rule here overrides anything below)

Sources:
- [S] the official spec, https://nycu-caslab.github.io/AAML2026/_sources/project/final_project.md, read in full on 2026-12-11.
- [TA] TA Q&A rulings, Discord 2026-12-02 to 12-07, as recorded in the team notes.

### 1.1 Basic requirements: all must hold, or BASIC = 0 and the score is 0 [S]
- R1. Hardware acceleration exists for **batch_matmul and fully_connected**.
- R2. Performance is **equal to or better than** the "SIMD MAC + AXI burst" baseline.
- R3. **All output validation tests pass**: 5 public tests plus hidden tests, tolerance 0.01% (`tolerance=0.000100`).
- R4. The clock is a multiple of **5 MHz**, set by `PLATFORM_CLOCK_HZ` in `Platform/sw/app/platform_config.h`, followed by `make prog`.
- R5. **Slack is non-negative**: setup WNS ≥ 0 and hold WHS ≥ 0 after route.

### 1.2 Score [S]
- Score = BASIC × (80 + LAT_rank + Present).
- LAT_rank = min(20 × (N − Rank) / N, 20), ranked by latency.
- Present = −30 if the submission is "a plain impl of Lab 2" or the team does not present.
- The goal is to **minimize latency** without losing accuracy. Hardware resources are unlimited as long as the design runs on the Arty A7.

### 1.3 Files [S]
- Required modifications: `reference/batch_matmul.h`, `reference/fully_connected.h`, `NPU.v`.
- Allowed: other TFLM op files used by this model (e.g. transpose), new files, and memory-layout changes.
- **Do not modify any file under `tflite-micro/`**. Every TFLM change is a copy under `Platform/sw/tflm_patches/`.
- **Do not modify the AXI interface.** Ports may be added only for hardware coherence.

### 1.4 Rulings [TA]
- Forbidden:
  - a separate NPU clock domain;
  - editing `build_SoC.tcl`, `.xdc` constraints, or the memory map;
  - changing any AXI setting (master/slave count, slave settings, NPU M_AXI width; it stays **32-bit**);
  - changing mcycle or perf-counter logic;
  - changing the grading flow (`make prog`, `make run`, menu `t`).
- Allowed: CPU microarchitecture changes and compiler settings.
- Allowed: **Prepare / AllocateTensors preprocessing**, which is outside the timed `Invoke()` window. Examples: weight reordering, requant lookup tables. **Note it in README.md.**
- Allowed: **dynamic skipping that is mathematically equivalent for any input**, decided at runtime from quantization parameters or data, never by hard-coded layer numbers. Examples given: constant softmax layers; computing only the [CLS] row after the last attention; only query row 0 in the last attention.
- Allowed: offline model rewrites and op fusion. A rewritten model must be committed (`.tflite` and `.h`) and described in README. This round makes **no model rewrite** (see §6).
- Custom build settings live in `Platform/sw/project.mk`, committed with `git add -f`. The current file selects BERT with an 8 MB arena.
- Hidden tests: seq len 125, and the attention mask is contiguous 1s followed by 0s. Even so, **the design must not depend on the input data** [S]: any assumption about the mask is checked at runtime and falls back to full computation when it fails.

### 1.5 Grading flow and submission [S]
- The grader clones the repo, runs `make prog && make run`, runs the evaluation script on the menu `t` output, and records the metrics.
  - The build must work with the **course toolchain** (`riscv64-unknown-elf`, SiFive GCC 10.1).
  - The `t` output format must not change.
- Deadline **2026-12-24 10:00**; the last commit **on main** counts.
  - Keep the repo private until then, then make it **public after 10:00, or the score is 0**.
  - Submit the repo link and slides to E3.
- Presentation 2026-12-24 10:10, at most 5 minutes. Required: task table, accelerated items, profiling strategy and HW architecture, NPU and kernel details, accuracy / latency / utilization. Each member presents their own part.

---

## 2. Baseline (measured 2026-12-11, board, 75 MHz)

- `t`: 5/5 PASS, 3.242–3.246G cycles per sample, 16,219,660,863 total.
  - Cycles are independent of the valid-token count (12 / 2 / 20 / 45 / 125).
- Per-op share (profiler, test 1, 3.286G):
  - FC 36.5%: NPU 28.1%, CPU side 7.8%.
  - Elementwise 58.7%: ADD 22.7, MUL 11.5, MEAN 9.9, SUB 7.2, SQUARED_DIFFERENCE 7.1.
  - BMM 2.4%, SOFTMAX 1.3%, the rest under 1%.
- FC NPU:
  - The weight stream runs at 2.48 B/cycle, against a 4 B/cycle ceiling.
  - Each input row re-reads the whole weight matrix, 2.30 GB per inference.
  - The A-vector RAM is 2048×32 bit, so K ≤ 8192 B.
- Hardware: setup WNS +0.058 ns, hold WHS +0.010 ns at 75 MHz.
  - Utilization: 28,750 LUT (45.4%), 30,239 FF (23.9%), 21 / 135 BRAM tiles (15.6%), 4 DSP.
- ADD costs about 508 cycles per element: 3 × int64 `MultiplyByQuantizedMultiplier` per element, executed through libgcc on RV32.

---

## 3. Functional spec per item

### O1 Elementwise int8 LUT + fast paths (software)
- Scope: int8 ADD, SUB, MUL, SQUARED_DIFFERENCE (two int8 inputs, int8 output), and int8 MEAN.
- Bit-exact requirement: for every node, every output byte equals the reference TFLM kernel output for **all** possible inputs.
  - Binary ops: the output is a function of (x, y) ∈ int8² only, so a table built from the reference `Func` in Prepare is exact by construction.
  - The verifier still checks all 65,536 input pairs per distinct quantization-parameter set.
- Fast paths: non-broadcast flat loops, and the broadcast shapes that actually occur in this model. Any other shape or type falls back to the reference kernel.
- MEAN: fast path for a reduction over the last axis, using the same integer arithmetic and rounding as the reference.
- Tables are built in Prepare and deduplicated by quantization parameters.

### O2 FC multi-row weight reuse (hardware)
- The NPU computes M input rows (M ≥ 4, chosen in P3) against each weight row streamed once. One weight read serves M dot products.
- Interface: CPU↔NPU ports, the CUSTOM-0 encoding scheme, and M_AXI (32-bit, same AXI settings) are unchanged.
  - New commands are new `funct7` values under the existing `funct3=3`.
  - Existing commands keep their meaning; the single-row `DotRows` path stays as a fallback.
- Results: INT32 accumulators identical to the current path, for every M, K, N, offset and alignment the kernels issue.
- BMM is still NPU-accelerated (R1), and FC still uses the NPU (R1).

### O3 Padded-row skip: DROPPED (2026-12-11, user decision after stop condition §7)

The P1 analysis (`x86_sw --o3-proof`, public_test_1, L=2) showed that the precondition is false for this model:
- Node 2 QUANTIZE: the mask quantizes correctly (-128 x123, 127 x2).
- Node 3 SUB `(1 - mask)` has output scale 39.22, so both values become 127. Every position looks unmasked, and node 4 MUL (×-10000) is constant.
- All 8 SOFTMAX layers are uniform (-126 ≈ 1/125) over all 125 columns, padded ones included.

Padded tokens therefore contribute to every attention layer and to the [CLS] output, and skipping them changes the result. The golden outputs come from this behavior.

---

## 4. Performance targets and acceptance numbers

Measured on the board with menu `t`, at 75 MHz, built with GCC 10. All targets require 5/5 PASS.

| Item | Metric (profiler, per sample) | Baseline | Target | Stretch |
| --- | --- | ---: | ---: | ---: |
| O1 | ADD+SUB+MUL+SQDIFF+MEAN cycles | 1.928G | ≤ 0.30G | ≤ 0.15G |
| O2 | FC NPU cycles (`DotRows` npu) | 0.925G | ≤ 0.35G | ≤ 0.20G |
| All | `t` 5-sample total cycles | 16.22G | ≤ 6.0G | ≤ 4.0G |

Correctness acceptance, all required:
1. x86 (`x86_sw`, GEMM emulation): output bytes identical to the previous integrated version on 5 public inputs and 5 permuted inputs.
2. O1: exhaustive table check (all 65,536 pairs per parameter set) against the reference `Func`.
3. O2: RTL testbench with random M/K/N/offsets/alignment, AXI backpressure and 4 KB boundaries, checked against a C golden model; mutants must FAIL.
4. Board `t`: 5/5 PASS.

---

## 5. Clock and resource budget

- Clock stays **75 MHz**, one clock domain.
- Post-route setup WNS ≥ 0 and hold WHS ≥ 0 at 75 MHz (R5). Current margin is +0.058 ns, so new NPU logic must be pipelined; DSPs may be used.
- Resources: LUT ≤ 70%, FF ≤ 60%, BRAM ≤ 60%, DSP ≤ 50% of the xc7a100t.
- O1 table memory: ≤ 16 MB of DDR (BSS or a dedicated pool, outside the 8 MB arena). Extra Prepare time ≤ 60 s. Prepare is not timed, but the grader waits for it.
- No change to `build_SoC.tcl`, `.xdc`, the memory map, AXI settings, mcycle, or the `make prog` / `make run` / `t` flow.

---

## 6. Out of scope for this round
- Raising the clock or changing the CPU.
- Offline `.tflite` rewrites and LayerNorm or FFN op fusion; they may follow in round 3, depending on the profile.
- Requantization inside the NPU, TRANSPOSE/RESHAPE removal, SOFTMAX or BMM tuning (under 5% combined).
- The pre-existing printf float bug (tracked separately).

---

## 7. Stop conditions (stop and discuss)
- A byte mismatch whose cause is still unknown after two falsified hypotheses.
- (Triggered 2026-12-11 for O3, which is now dropped.)
- O2 out-of-context timing at 75 MHz is worse than −0.5 ns, or a resource budget in §5 is exceeded.
- O1 table memory exceeds 16 MB, or Prepare takes more than 60 s.
- Any change would touch a forbidden item in §1.
- Work exceeds 2× the estimate.

---

## 8. Process (rtl-loop mapping)

| Step | O1 (software) | O2 (hardware) |
| --- | --- | --- |
| P1 golden | reference TFLM kernels, x86 byte compare | C model of multi-row INT32 accumulators |
| P2 verifier | exhaustive table check, x86 regression | SV testbench vs. C golden, AXI backpressure, mutants |
| P3 explore | table and layout options, Prepare budget | M, BRAM layout, DSP vs. LUT MAC, pipeline depth |
| P4–P6 | x86 build and run | RTL sim, OOC timing at 75 MHz, top-level sim |
| P7 | menu `t` and the `l -> o` profiler (already built) | same |
| P8 | Sonnet reviewer on diff + raw test output | same |
| P9 | `make sw_build` (GCC 10) | `make prog`, timing report |
| P10 | board run by the user (H2) | same |
| P11 | profiler vs. prediction; `records/` entry | same |

- Order: O1 first (largest, software only), then O2.
- Each item gets its own branch (`feat/elementwise-lut`, `feat/fc-multirow`). An item merges into main only after board PASS.
- Owner of all three items: SyncMeow (with Claude), confirmed at H0.
