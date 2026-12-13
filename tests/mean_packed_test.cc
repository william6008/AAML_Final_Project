// Check packed and fallback rows against the scalar MEAN expression.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include "tensorflow/lite/micro/kernels/aaml_ew.h"

int main() {
  alignas(4) int8_t data[3 * 513 + 4];
  uint32_t rng = 47;
  int tested = 0;
  for (int width : {4, 511, 512, 513}) {
    for (int offset = 0; offset < 4; ++offset) {
      for (int pattern = 0; pattern < 264; ++pattern) {
        for (int i = 0; i < 3 * width; ++i) {
          rng = 1664525u * rng + 1013904223u;
          int value = static_cast<int>(rng >> 24) - 128;
          if (pattern < 256) value = pattern - 128;
          if (pattern == 256) value = (i % 4 < 2) ? -128 : 127;
          if (pattern == 257) value = (i % 4 < 2) ? 127 : -128;
          data[offset + i] = static_cast<int8_t>(value);
        }
        const int dims[] = {3, width}, axis = -1;
        for (float scale : {0.25f, 1.0f, 64.0f, 512.0f}) {
          int8_t out[3];
          if (!aaml_ew::TryMeanLastAxis(data + offset, dims, 2, &axis, 1, out,
                                        0, scale, -2, 1.f)) return 1;
          for (int r = 0; r < 3; ++r) {
            int sum = 0;
            for (int c = 0; c < width; ++c) sum += data[offset + r * width + c];
            int expected = std::round((float(sum) / width) * scale) - 2;
            if (out[r] != std::max(-128, std::min(127, expected))) return 2;
            ++tested;
          }
        }
      }
    }
  }
  std::printf("PASS %d row comparisons\n", tested);
}
