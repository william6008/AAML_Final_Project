# Priming the BRAM on AW acceptance

This isolated experiment starts at `3972b68` and reads the first BRAM word on the address handshake, removing the explicit OB_RD state. The benchmark at M16 N512 K512, seed 1, latency 12, returned the same golden output. Both designs took 93,737 command cycles, including 2,064 summed AW-to-WLAST cycles for 2,048 words. The testbench registers WREADY after it records AW, so the earlier WVALID cannot advance the first accepted beat under this sink model. Other sinks may accept that beat earlier. The normal randomized latency-12 regression also passed.

Decision: retain `3972b68` as the timing-closed candidate. The probe produced no cycle gain on the measured workload. It received no separate synthesis, implementation or board run.
