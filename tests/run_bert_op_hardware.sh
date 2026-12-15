#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(mktemp -d /tmp/aaml-bert-op-tests.XXXXXX)
rtl=Platform/hw/srcs

iverilog -g2012 -s bert_vector_tb -o "$out/vector" tests/bert_vector_tb.sv \
  "$rtl/bert_vector.v" "$rtl/bert_binary_lane.v" "$rtl/bert_row_sum.v" "$rtl/bert_softmax.v"
vvp "$out/vector"

python3 tests/bert_scalar_vectors.py >"$out/scalar-vectors.txt"
iverilog -g2012 -s bert_scalar_tb -o "$out/scalar" tests/bert_scalar_tb.sv "$rtl/bert_scalar.v"
vvp "$out/scalar" "+vectors=$out/scalar-vectors.txt"

g++ -std=c++17 -O2 -Itflite-micro -Itflite-micro/third_party/gemmlowp \
  tests/bert_softmax_vectors.cc -o "$out/softmax-vectors"
"$out/softmax-vectors" >"$out/softmax-vectors.txt"
iverilog -g2012 -s bert_softmax_math_tb -o "$out/softmax" tests/bert_softmax_math_tb.sv "$rtl/bert_softmax.v"
vvp "$out/softmax" "+vectors=$out/softmax-vectors.txt"

iverilog -g2012 -s npu_block_tb -o "$out/gemm" tests/npu_block_tb.sv "$rtl/NPU.v" \
  "$rtl/bert_vector.v" "$rtl/bert_binary_lane.v" "$rtl/bert_row_sum.v" \
  "$rtl/bert_scalar.v" "$rtl/bert_softmax.v"
vvp "$out/gemm" +seed=2 +lat=12 +quiet
