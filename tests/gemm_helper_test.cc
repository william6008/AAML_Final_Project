#include <stdint.h>
#include <stdio.h>

#include <vector>

#include "gemm.h"

int main() {
  const int depths[] = {1, 2, 3, 4, 5, 7, 15, 16, 125, 128, 255, 256, 1032};
  const int rows_list[] = {1, 3, 17};
  const int offsets[][2] = {{0, 0}, {2, -3}, {-128, 127}};
  unsigned seed = 0x12345678u;
  int cases = 0;

  for (int depth : depths) {
    for (int rows : rows_list) {
      for (const auto& pair : offsets) {
        std::vector<int8_t> a_storage(depth + 4);
        std::vector<int8_t> b_storage(rows * depth + 4);
        int8_t* a = a_storage.data() + (cases & 1);
        int8_t* b = b_storage.data() + ((cases >> 1) & 1);
        for (int k = 0; k < depth; ++k) {
          seed = seed * 1664525u + 1013904223u;
          a[k] = static_cast<int8_t>(seed >> 24);
        }
        for (int k = 0; k < rows * depth; ++k) {
          seed = seed * 1664525u + 1013904223u;
          b[k] = static_cast<int8_t>(seed >> 24);
        }

        aaml_gemm::InvalidateMatrixCache();
        const int32_t* got = aaml_gemm::DotRows(
            a, b, rows, depth, pair[0], pair[1]);
        if (!got) {
          fprintf(stderr, "unexpected fallback depth=%d rows=%d\n",
                  depth, rows);
          return 1;
        }
        for (int row = 0; row < rows; ++row) {
          int32_t expected = 0;
          for (int k = 0; k < depth; ++k) {
            expected += (int32_t(a[k]) + pair[0]) *
                        (int32_t(b[row * depth + k]) + pair[1]);
          }
          if (got[row] != expected) {
            fprintf(stderr,
                    "mismatch depth=%d rows=%d row=%d offsets=%d,%d "
                    "got=%d expected=%d\n",
                    depth, rows, row, pair[0], pair[1], got[row], expected);
            return 1;
          }
        }
        ++cases;
      }
    }
  }
  printf("PASS exact INT32 accumulators: %d cases\n", cases);
  return 0;
}
