// Build against the patched emulation headers, as described in the report.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "tensorflow/lite/kernels/internal/reference/softmax.h"

int main() {
  std::mt19937 rng(20261212);
  unsigned cases = 0;
  for (int depth : {1, 2, 16, 125, 255, 256, 257}) {
    const int32_t dims[] = {2, depth};
    tflite::RuntimeShape shape(2, dims);
    std::vector<int8_t> input(2 * depth), ref(2 * depth), got(2 * depth);
    for (int cutoff : {0, -5}) {
      tflite::SoftmaxParams params = {};
      params.diff_min = cutoff;
      params.input_multiplier = 1 << 30;
      params.input_left_shift = 24;
      for (int ties = 1; ties <= depth; ++ties) {
        for (int max_value : {-127, 0, 127}) {
          for (int row = 0; row < 2; ++row) {
            auto start = input.begin() + row * depth;
            std::fill_n(start, ties, max_value);
            for (int c = ties; c < depth; ++c)
              start[c] = -128 + static_cast<int>(rng() % (max_value + 128));
            std::shuffle(start, start + depth, rng);
          }
          aaml_ew::Disabled() = true;
          tflite::reference_ops::Softmax(params, shape, input.data(), shape, ref.data());
          aaml_ew::Disabled() = false;
          tflite::reference_ops::Softmax(params, shape, input.data(), shape, got.data());
          if (ref != got) {
            std::fprintf(stderr, "depth=%d ties=%d max=%d cutoff=%d\n",
                         depth, ties, max_value, cutoff);
            return 1;
          }
          ++cases;
        }
      }
    }
  }
  std::printf("PASS %u two-row softmax comparisons\n", cases);
}
