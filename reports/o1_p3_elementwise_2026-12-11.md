# O1 P3: elementwise options (2026-12-11)

Inputs: board profile `l -> o` (public_test_1, 75 MHz, `reports/data/board_nodes_2026-12-11.txt`), board microbenchmark `l -> m`, model op table `reports/data/model_ops.tsv`. Scripts: `reports/scripts/join_ew.py`, `reports/scripts/p3_model.py`.

## Where the 1.93G cycles go (per sample, 58.7% of Invoke)

| nodes | cycles | share | cyc/elem | class |
|---:|---:|---:|---:|---|
| 34 | 326.3M | 9.9% | 170 per input elem | MEAN [1,125,512] -> [1,125,1] (generic `QuantizedMeanOrSum`) |
| 8 | 259.9M | 7.9% | 260 | ADD attention + scalar const (broadcast path) |
| 17 | 239.4M | 7.3% | 249 | SUB const[512] - act (broadcast) |
| 17 | 236.0M | 7.2% | 246 | SQDIFF act, per-row [1,125,1] |
| 8 | 218.2M | 6.6% | 218 | ADD attention + mask[col] |
| 34 | 269.5M | 8.2% | 140 | ADD act + act (no broadcast) |
| 34 | 261.7M | 8.0% | 134–138 | MUL per-row * act / const[512] |
| 17 | 81.4M | 2.5% | 85 | MUL act * act |
| 2 | 35.1M | 1.1% | 140 | MUL attention * scalar |

The broadcast path (`BroadcastAdd4DSlow` etc., about 220–260 cycles per element) costs about twice as much as the flat path (about 140). Object code shows no libgcc calls; the cost is index arithmetic plus three requantizations per element.

## Board microbenchmark (exact, real activations)

| item | cycles/elem | exact vs node output |
|---|---:|---|
| node 16 reference Add (flat) | 138.9 | 0 diffs |
| 2D LUT apply (64 KB table), pass 1 / 2 | 23.2 / 22.7 | 0 diffs |
| 2D LUT build | 125.5 per entry, 8.2M per table | |
| node 26 reference BroadcastAdd4DSlow | 226.0 | 0 diffs |
| 1D LUT apply (256 B table) | 15.7 | 0 diffs |
| 1D LUT build | 42K per table | |

## Exactness argument (all four binary ops)

The reference int8 functions are separable before the output requantization:
- ADD/SUB: `out = clamp(off_o + R_o(R_1(x) ± R_2(y)))`
- SQDIFF: `out = clamp(off_o + R_o((R_1(x) - R_2(y))^2))`
- MUL: `out = clamp(off_o + R_o((x+o1)(y+o2)))`

`R_1`, `R_2` depend on one int8 value only, so 256-entry int32 tables reproduce them bit-exactly. The output requantization `R_o` is then computed with the same TFLM function. MEAN: the int32 sum over the last axis is order-independent, so a flat row loop plus the same finalization is exact. Each path is checked exhaustively (65,536 pairs per node) on x86 in P2.

## Options (model: `p3_model.py`)

| option | elementwise per sample | per-sample total | cost |
|---|---:|---:|---|
| A: exact arithmetic fast paths (1D int32 tables + one requant), 1D output LUT for scalar / constant-per-column operands, flat MEAN | 0.28G (30 c/el) / 0.35G (40) / 0.47G (55) | 1.63 / 1.71 / 1.82G | no memory, no Prepare cost |
| B: same as A, but 2D 64 KB output LUTs for the 119 two-variable nodes | 0.22G | 1.58G | 7.4 MB tables, about 13 s Prepare, README note |
| baseline | 1.93G | 3.29G | |

The rate of the arithmetic path (30–55 cycles/elem) is an estimate. It is the only unknown that separates A and B, and it can be measured with one more microbenchmark run.

## Board result of option A (2026-12-11, public_test_1 profile + `t`)

Fast path confirmed on the board: `add/sub 85 mul 53 sqdiff 17 mean 34 lut 40`.

| op | baseline | option A | speedup |
|---|---:|---:|---:|
| ADD | 748.2M | 165.2M | 4.5x |
| MUL | 378.1M | 173.2M | 2.2x |
| MEAN | 326.3M | 21.0M | 15.6x |
| SUB | 239.4M | 65.9M | 3.6x |
| SQDIFF | 236.0M | 56.9M | 4.1x |
| elementwise total | 1.929G | 0.484G | 4.0x |

- Invoke per sample: 3.29G -> 1.835G. `t`: 5/5 PASS, total 9,181,657,168 cycles (was 16.22G).
- Prediction 0.25–0.45G elementwise / 1.6–1.8G per sample: slightly worse. The arithmetic path runs at 56–69 cycles/element (estimate was 30–55). The LUT path runs at 15.8 as measured before. MEAN runs at 11 cycles/input element (estimate 4).
- Spec target O1 ≤ 0.30G is not met yet. Remaining arithmetic-path cost: about 0.45G over 119 nodes. A 2D LUT (23 c/el) or a tighter loop would save about 0.25–0.3G.
- FULLY_CONNECTED is now 65% of Invoke (1.20G), so O2 is the larger lever.
