#!/usr/bin/env bash
# Build and run tests/requant_golden.cc against TFLM's common.h
# (uses the patched source copy of the x86 GEMM-emulation tree).
set -eu
SRC=x86_sw/build-gemm-emulate/src
OUT=${OUT:-/tmp/requant_golden}
mkdir -p "$OUT"
g++ -O2 -std=c++11 -I"$SRC" -I"$SRC/third_party/gemmlowp" \
  -I"$SRC/third_party/ruy" -I"$SRC/third_party/flatbuffers/include" \
  tests/requant_golden.cc -o "$OUT/requant_golden"
"$OUT/requant_golden"
