#!/usr/bin/env bash
set -eu
SRC=x86_sw/build-gemm-emulate/src
OUT=${OUT:-/tmp/bmm_block_test}
mkdir -p "$OUT"
g++ -O2 -std=c++11 -DAAML_GEMM_EMULATE=1 -Ix86_sw/app -Igemm -I"$SRC" \
  -I"$SRC/third_party/gemmlowp" -I"$SRC/third_party/ruy" \
  -I"$SRC/third_party/flatbuffers/include" \
  tests/bmm_block_test.cc -o "$OUT/bmm_block_test" "$@"
"$OUT/bmm_block_test"
