// Host test for the FC block path (fc_block::Run + aaml_gemm::DotRowsBlock
// emulation) against the unmodified per-row reference loop, which runs when
// aaml_gemm::control().disabled is set. Covers per-channel and per-tensor
// FC, batch counts around the 16-row block size, scattered and trailing
// duplicate rows, offsets at the edges of the supported range, and shapes
// the block path must decline.
// Build/run: tests/run_fc_block_test.sh
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <vector>

#include "gemm.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"

// The patched TFLM defines this in micro_graph.cc; the test links alone.
AamlOpProfile g_aaml_op_profile;

namespace {
uint32_t g_seed = 0x2468ace1u;
uint32_t Rand() {
  g_seed = g_seed * 1664525u + 1013904223u;
  return g_seed >> 8;
}

struct Case {
  int batches, depth, cols;
  int input_offset, filter_offset;
  int dup_percent;  // chance (%) that a row copies the previous row
  bool per_channel;
  bool expect_block;
  int fixed_shift;  // 0: random in [-15, -4]; else this shift for all channels
  bool no_bias;
};

int RunCase(const Case& c, int id) {
  std::vector<int8_t> in(c.batches * c.depth + 4), w(c.cols * c.depth + 4);
  for (int b = 0; b < c.batches; ++b) {
    const bool dup = b > 0 && (int)(Rand() % 100) < c.dup_percent;
    for (int d = 0; d < c.depth; ++d)
      in[b * c.depth + d] =
          dup ? in[(b - 1) * c.depth + d] : (int8_t)(Rand() & 0xff);
  }
  for (auto& v : w) v = (int8_t)(Rand() & 0xff);
  std::vector<int32_t> bias(c.cols), mult(c.cols);
  std::vector<int> shift(c.cols);
  for (int i = 0; i < c.cols; ++i) {
    bias[i] = (int32_t)(Rand() % 200001) - 100000;
    mult[i] = (int32_t)(0x40000000u + (Rand() & 0x3fffffff));
    shift[i] = c.fixed_shift ? c.fixed_shift : -(int)(Rand() % 12) - 4;
  }
  tflite::FullyConnectedParams p = {};
  p.input_offset = c.input_offset;
  p.weights_offset = c.filter_offset;
  p.output_offset = (int)(Rand() % 255) - 128;
  const int32_t* bias_ptr = c.no_bias ? nullptr : bias.data();
  p.output_multiplier = mult[0];
  p.output_shift = shift[0];
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  const int in_dims[2] = {c.batches, c.depth};
  const int w_dims[2] = {c.cols, c.depth};
  const int b_dims[1] = {c.cols};
  const int o_dims[2] = {c.batches, c.cols};
  tflite::RuntimeShape is(2, in_dims), ws(2, w_dims), bs(1, b_dims),
      os(2, o_dims);
  std::vector<int8_t> ref(c.batches * c.cols, 0x55), got(c.batches * c.cols, 0x2a);
  auto run = [&](int8_t* out) {
    if (c.per_channel)
      tflite::reference_integer_ops::FullyConnectedPerChannel(
          p, mult.data(), shift.data(), is, in.data(), ws, w.data(), bs,
          bias_ptr, os, out);
    else
      tflite::reference_integer_ops::FullyConnected(
          p, is, in.data(), ws, w.data(), bs, bias_ptr, os, out);
  };
  aaml_gemm::control().disabled = 1;
  run(ref.data());
  aaml_gemm::control().disabled = 0;
  aaml_gemm::control().block_calls = 0;
  aaml_gemm::control().requant_calls = 0;
  run(got.data());
  const uint32_t rq_calls = aaml_gemm::control().requant_calls;
  const uint32_t calls = aaml_gemm::control().block_calls + rq_calls;
  int bad = 0;
  for (size_t i = 0; i < ref.size(); ++i) bad += ref[i] != got[i];
  const bool used_block = calls > 0;
  // NPU requant: per-tensor only, bias present, N % 4 == 0, shift <= 0.
  const bool expect_rq = c.expect_block && !c.per_channel && !c.no_bias &&
                         (c.cols % 4) == 0 && shift[0] <= 0;
  const bool ok = bad == 0 && used_block == c.expect_block &&
                  (rq_calls > 0) == expect_rq;
  if (!ok)
    printf("FAIL case %d: batches %d depth %d cols %d off %d/%d dup %d%% %s: "
           "%d bytes differ, block calls %u requant %u (expected block %d "
           "requant %d)\n",
           id, c.batches, c.depth, c.cols, c.input_offset, c.filter_offset,
           c.dup_percent, c.per_channel ? "per-channel" : "per-tensor", bad,
           calls, rq_calls, c.expect_block, expect_rq);
  return ok ? 0 : 1;
}
}  // namespace

int main() {
  std::vector<Case> cases = {
      // batches around the block size, per-channel (model path)
      {1, 64, 32, 5, 0, 0, true, false},     // single row: per-row path
      {2, 64, 32, 5, 0, 0, true, true},
      {15, 64, 32, -128, 0, 0, true, true},
      {16, 64, 32, 128, 0, 0, true, true},
      {17, 64, 32, 255, 0, 0, true, true},
      {33, 64, 48, -256, 0, 0, true, true},
      {125, 512, 64, 110, 0, 0, true, true},
      {125, 2048, 40, -6, 0, 0, true, true},
      {20, 512, 2048, 3, 0, 0, true, true},   // widest output
      // duplicate rows: scattered, heavy, all
      {125, 128, 32, 7, 0, 30, true, true},
      {125, 128, 32, 7, 0, 90, true, true},
      {40, 128, 32, 7, 0, 100, true, true},
      {40, 8, 32, 7, 0, 100, true, true},     // depth < 16: no dedup
      {40, 128, 8, 7, 0, 100, true, true},    // cols < 16: no dedup
      // per-tensor with filter offsets
      {37, 64, 32, 9, -3, 20, false, true},
      {37, 64, 32, -128, 255, 0, false, true},
      {37, 64, 32, 255, -256, 0, false, true},
      // shapes the block path must decline
      {20, 66, 32, 1, 0, 0, true, false},     // depth % 4 != 0
      {20, 2052, 16, 1, 0, 0, true, false},   // depth > 2048
      {20, 64, 2049, 1, 0, 0, true, false},   // cols > 2048
      {20, 64, 32, 256, 0, 0, true, false},   // offset out of range
      {20, 64, 32, -257, 0, 0, true, false},
      // NPU requant path (per-tensor) and the cases it must decline
      {125, 512, 64, 110, 0, 40, false, true},
      {125, 2048, 36, -6, 0, 0, false, true},
      {33, 64, 2048, 3, 0, 10, false, true},   // N = 2048
      {37, 64, 30, 9, 0, 0, false, true},      // N % 4 != 0: CPU requant
      {37, 64, 32, 9, 0, 0, false, true, 2},   // shift > 0: CPU requant
      {37, 64, 32, 9, 0, 0, false, true, -31}, // shift -31
      {37, 64, 32, 9, 0, 0, false, true, 0, true},  // no bias: CPU requant
      {40, 128, 32, 7, 0, 100, false, true},   // all rows duplicate
  };
  int fails = 0;
  for (size_t i = 0; i < cases.size(); ++i) fails += RunCase(cases[i], (int)i);
  for (int i = 0; i < 200; ++i) {  // random sweep
    Case c;
    c.batches = 1 + Rand() % 70;
    c.depth = 4 * (1 + Rand() % 80);
    c.cols = 1 + Rand() % 100;
    c.input_offset = (int)(Rand() % 512) - 256;
    c.filter_offset = (Rand() & 1) ? 0 : (int)(Rand() % 512) - 256;
    c.dup_percent = Rand() % 100;
    c.per_channel = c.filter_offset == 0 && (Rand() & 1);
    c.expect_block = c.batches >= 2;
    c.fixed_shift = 0;
    c.no_bias = (Rand() % 8) == 0;
    fails += RunCase(c, 1000 + i);
  }
  printf("%s: %zu directed + 200 random FC cases, %d failed\n",
         fails ? "FAIL" : "PASS", cases.size(), fails);
  return fails ? 1 : 0;
}
