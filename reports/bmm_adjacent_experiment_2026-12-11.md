# Rejected experiment: BatchMatMul adjacent-row reuse

The experimental branch `codex/bmm-adjacent-reuse` extends exact runtime BatchMatMul row reuse to compare each vector with both row zero and its immediate predecessor. Equality is byte-exact, so the extra copy path preserves output correctness for any input. The x86 build passes five public samples, and ten public/permuted outputs match the current workspace byte for byte.

The current workspace executes 29,285 GEMM commands across five samples, including 11,750 BatchMatMul commands. This experiment executes 29,272 and 11,737 respectively: only **13 extra commands avoided** (0.044% of total). It adds an input comparison to every remaining non-row-zero vector. A single host TSC run changed from 4.001B to 3.902B, but host load variation and the tiny command difference do not establish a board speedup.

Decision: do not merge into `codex/gemm-workspace`. No RISC-V build, synth/impl, or board programming was performed for this rejected feature. The workspace retains the earlier one-comparison BatchMatMul reuse path.
