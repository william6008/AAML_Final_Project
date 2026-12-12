# INT8 softmax with zero difference cutoff

Software branch `codex/softmax-max-ties` extends `codex/bmm-block` at `a8ff8ad`. At Invoke, a zero cutoff retains exactly the inputs equal to the row maximum. All of them contribute the same fixed-point exp(0). Multiplying its rescaled value by their count reproduces the repeated integer additions. With depth at most 256 the sum fits int32. The output for every winner uses the original reciprocal, rounding, offset and clamp. Other entries take the reference output minimum. Existing row reuse still runs first. Other cutoffs and depths use the prior kernel. The change needs no Prepare work or tables.

Five interleaved runs of the parent and candidate host binaries measured 40 SOFTMAX calls per run on five public inputs. Median SOFTMAX ticks fell from 31,522,078 to 2,285,349 (92.7%). Concurrent builds affected host load. These are host kernel times. Board Invoke timing is pending.

The ten-input model comparison passed 3,090 per-node output hashes and all logits. The emulation reference switch explicitly disables the new path. The directed test compared 5,472 pairs of two-row tensors, including every tie count at model depth 125, saturation, negative maxima, depths 256 and 257, and a negative cutoff.

From the repository root after building the host emulator:

```sh
src=x86_sw/build-gemm-emulate/src
g++ -O2 -std=c++11 -DAAML_GEMM_EMULATE -I"$src" -I"$src/third_party/gemmlowp" -I"$src/third_party/ruy" tests/softmax_ties_test.cc -o /tmp/softmax_ties
/tmp/softmax_ties
(cd x86_sw && ./build-gemm-emulate/main --ew-ab 10)
```
