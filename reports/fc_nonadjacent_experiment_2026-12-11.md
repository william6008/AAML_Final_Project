# Rejected experiment: nonadjacent FullyConnected row reuse

The experimental branch `codex/fc-nonadjacent-reuse` adds a 128-slot direct-mapped FNV hash hint to the two INT8 FullyConnected paths. It still requires byte-exact equality before copying an earlier output row, so collisions cannot cause an incorrect reuse. The x86 build passes all five public samples; ten public/permuted input outputs match the current workspace byte for byte.

The current workspace executes 29,285 GEMM commands across five samples, including 17,535 FullyConnected commands. The experiment executes 29,243 and 17,493 respectively: **only 42 additional commands avoided**, or 0.14% of total. It hashes almost every nonadjacent FC row, including many 512- or 2048-byte vectors, and searches within the 75 MHz CPU execution path. The saved NPU work is too small to justify that recurring CPU work without board calibration. A single host TSC run changed from 4.145B to 4.004B, but this does not establish a board improvement, especially with the command count nearly unchanged and host load variation.

Decision: keep the experiment isolated and do not merge it into `codex/gemm-workspace`. No RISC-V build, synth/impl, or board programming was performed for this rejected feature. The current workspace remains the validated version.
