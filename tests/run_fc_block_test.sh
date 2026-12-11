#!/usr/bin/env bash
# Build and run tests/fc_block_test.cc against the patched TFLM sources of the
# x86 GEMM-emulation tree (run `make -C x86_sw GEMM_EMULATE=1` first).
set -eu
SRC=x86_sw/build-gemm-emulate/src
OUT=${OUT:-/tmp/fc_block_test}
mkdir -p "$OUT"
g++ -O2 -std=c++11 -DAAML_GEMM_EMULATE=1 -Ix86_sw/app -Igemm -I"$SRC" \
  -I"$SRC/third_party/gemmlowp" -I"$SRC/third_party/ruy" \
  -I"$SRC/third_party/flatbuffers/include" \
  tests/fc_block_test.cc \
  -o "$OUT/fc_block_test" "$@"
"$OUT/fc_block_test"
