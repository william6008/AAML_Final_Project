# FC weight read-ahead experiment

Integration parent `52efbb4`. The focused FC command has 16 input rows, 512 outputs and 512 reduction terms. At seed 1 and maximum latency 12, its 93,737 parent cycles include 65,536 accepted weight beats, 19,877 cycles waiting for weight data, 690 cycles issuing weight addresses, and 2,048 cycles draining the previous row. The remaining active phases are bias (663), activation (2,708), and output (2,212), plus three cycles of command framing.

The candidate overlaps the next weight address and initial memory latency with the previous row's MAC drain. The AR address at the end of a packed row already points to the next row. The candidate applies the next row's length, capped at the existing 256-beat and 4 KiB limits. A latch records acceptance until the old row is snapshotted. The R channel remains stalled until the new row can enter the MAC. There is one active burst, and the snapshot, bias, accumulation and requant arithmetic retain their ordering.

| FC benchmark | Baseline | Read-ahead |
|---|---:|---:|
| Fixed latency 12, AXI memory model in testbench | 79,768 cycles | 78,235 cycles |
| Random waits, seed 1, max latency 12 | 93,737 cycles | 92,350 cycles |

The fixed-latency comparison eliminates differences in random draws. The 1,533-cycle saving is three cycles on each of 511 subsequent rows. Both runs check the entire memory image and AXI payload stability. The original regression passed all nine seed/latency combinations. The separate mutation and Vivado runs stopped before signoff. Full physical verification is being run for the combined paired-burst candidate. No board measurements yet.
