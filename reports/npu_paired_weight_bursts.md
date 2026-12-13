# Paired FC weight bursts

Second RTL experiment from the same integration control, 52efbb4. A 512-byte row occupies half of the 256-beat AXI burst limit. For an even-numbered weight row of a supported block-requant command, request two adjacent rows. Requant commands require N divisible by four. At the internal row boundary RREADY drops while the MAC drains and the result is snapshotted. If RLAST has already arrived, ordinary address issue resumes. Otherwise the next row consumes the held read beat. The existing 4 KiB boundary cap can split either row. No writes are needed before accepting resumed read data in this mode.

Fixed-latency (12) FC M16 N512 K512 at seed 1, with offsets relative to a 4 KiB boundary: at 0 the command fell from 79,768 to 76,184 cycles and from 512 to 256 weight bursts. At 52 it fell from 80,920 to 77,336 (576 to 320 bursts). At 4,084 it fell from 80,920 to 78,232 (576 to 384). All three cases consumed exactly 65,536 weight beats and passed the output oracle. Reproduce with the FC profile plus `+fixed_latency +weight_offset=52` (or 0 or 4084).

The combined RTL in `ae03dc1` also issues the next legal AR while the MAC drains, once the current burst ends. The revised testbench isolated three offsets with the same fixed-latency memory and checked output memory and AXI stability.

| B offset within page | Parent cycles | Paired only | Paired plus read-ahead | Cycle reduction vs parent |
|---:|---:|---:|---:|---:|
| 0 | 79,768 | 76,184 | 75,419 | 5.45% |
| 52 | 80,920 | 77,336 | 76,571 | 5.37% |
| 4,084 | 80,920 | 78,232 | 77,275 | 4.50% |

All three combined runs passed. Weight burst counts remained 256, 320 and 384, respectively. The RTL-only command omits software overhead and uses a simplified memory model. Full Vivado 75 MHz signoff and the board comparison are pending.
