# FC block writeback

Branch `codex/npu-requant-writeback` starts at board-tested `main` commit `a0b90b6`. The contribution is an RTL change to FC block requant output and a repeatable transfer benchmark. The existing 16-row MAC and requant pipeline are teammate contributions.

The BRAM now reads the next word on the same clock edge that AXI accepts the current beat. The first read primes each burst. A stalled W channel holds the BRAM output, beat number and WLAST stable. The final accepted beat leaves the read pointer at the next burst's first word. The existing address, response and 4 KiB boundary handling still control the bursts.

| Icarus simulation, seed 1, maximum read latency 12 | Parent | Candidate |
|---|---:|---:|
| M16 N512 K512, sum of AW acceptance to WLAST acceptance across 16 bursts, always-ready write sink | 4,096 cycles | 2,064 cycles |
| Same FC command, including operand reads, compute and write responses | 95,745 cycles | 93,737 cycles |
| M16 N64 K512 FC command, randomized write backpressure | 14,636 cycles | 14,421 cycles |

Both designs wrote the same 2,048 output words in the focused benchmark and passed golden memory checks. Protocol tests also cover read/write errors, stalled channel stability, tails and multi-burst output crossing 4 KiB. Randomized waits draw from a cycle-driven generator and can differ between designs even at the same seed. The isolated always-ready write interval measures the removal of one idle cycle per nonfinal word. End-to-end board timing is pending.

To reproduce the first two rows, compile `tests/npu_block_tb.sv` with either candidate RTL or `git show a0b90b6:Platform/hw/srcs/NPU.v` saved to a temporary file. Run `vvp` with `+seed=1 +lat=12 +rq_write_profile`.
