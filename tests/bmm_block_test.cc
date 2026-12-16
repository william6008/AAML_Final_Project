#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <vector>

#include "gemm.h"
#include "tensorflow/lite/kernels/internal/reference/batch_matmul.h"

AamlOpProfile g_aaml_op_profile = {};

namespace {
uint32_t seed = 0x63ab9102u;
int8_t next_byte() {
  seed = seed * 1664525u + 1013904223u;
  return static_cast<int8_t>(seed >> 24);
}

bool run_case(int cols, int depth, int rows, int pattern, int aoff, int boff) {
  const int32_t lhs_dims[] = {1, 1, cols, depth};
  // This reference kernel receives a transposed RHS shape, while its data
  // pointer remains packed as consecutive depth-element query rows.
  const int32_t rhs_dims[] = {1, 1, depth, rows};
  const int32_t out_dims[] = {1, 1, cols, rows};
  const tflite::RuntimeShape lhs_shape(4, lhs_dims);
  const tflite::RuntimeShape rhs_shape(4, rhs_dims);
  const tflite::RuntimeShape out_shape(4, out_dims);
  std::vector<int8_t> lhs_storage(cols * depth + 8);
  std::vector<int8_t> rhs_storage(rows * depth + 8);
  int8_t* lhs = reinterpret_cast<int8_t*>(
      (reinterpret_cast<uintptr_t>(lhs_storage.data()) + 3u) & ~uintptr_t(3));
  int8_t* rhs = reinterpret_cast<int8_t*>(
      (reinterpret_cast<uintptr_t>(rhs_storage.data()) + 3u) & ~uintptr_t(3));
  if (pattern == 5) ++rhs;  // Unsupported alignment must use the old path.
  for (int i = 0; i < cols * depth; ++i) lhs[i] = next_byte();
  for (int i = 0; i < rows * depth; ++i) rhs[i] = next_byte();
  for (int r = 1; r < rows; ++r) {
    if (pattern == 1 || (pattern == 2 && r % 3 == 0) ||
        (pattern == 3 && r % 2 == 1) ||
        (pattern == 4 && r >= rows / 2))
      memcpy(rhs + r * depth, rhs, depth);
  }
  tflite::FullyConnectedParams params = {};
  params.input_offset = aoff;
  params.weights_offset = boff;
  params.output_offset = 7;
  params.output_multiplier = 1483230123;
  params.output_shift = -13;
  params.quantized_activation_min = -125;
  params.quantized_activation_max = 123;
  std::vector<int8_t> expected(rows * cols), actual(rows * cols);
  aaml_gemm::control().disabled = 1;
  tflite::reference_ops::BatchMatMul<int8_t, int32_t>(
      params, lhs_shape, lhs, rhs_shape, rhs, out_shape, expected.data());
  aaml_gemm::control().disabled = 0;
  const uint32_t blocks_before = aaml_gemm::control().bmm_block_calls;
  tflite::reference_ops::BatchMatMul<int8_t, int32_t>(
      params, lhs_shape, lhs, rhs_shape, rhs, out_shape, actual.data());
  for (int i = 0; i < rows * cols; ++i) {
    if (actual[i] != expected[i]) {
      fprintf(stderr, "BMM mismatch cols=%d depth=%d rows=%d pattern=%d "
                      "offsets=%d,%d at %d: %d != %d\n",
              cols, depth, rows, pattern, aoff, boff, i, actual[i], expected[i]);
      return false;
    }
  }
  const bool should_block = depth % 4 == 0 && pattern != 1 &&
                            pattern != 3 && pattern != 5;
  if ((aaml_gemm::control().bmm_block_calls > blocks_before) != should_block) {
    fprintf(stderr, "unexpected block usage cols=%d depth=%d pattern=%d\n",
            cols, depth, pattern);
    return false;
  }
  return true;
}
}  // namespace

int main() {
  const int dims[][3] = {{125, 64, 125}, {64, 125, 125},
                         {64, 128, 33}, {125, 64, 17}};
  const int offsets[][2] = {{0, 0}, {3, -11}, {-128, 127}};
  int cases = 0;
  for (const auto& dim : dims)
    for (int pattern = 0; pattern < 6; ++pattern)
      for (const auto& off : offsets) {
        if (!run_case(dim[0], dim[1], dim[2], pattern, off[0], off[1]))
          return 1;
        ++cases;
      }
  printf("PASS BMM block exactness: %d mixed-row cases\n", cases);
  return 0;
}
