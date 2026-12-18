// Exhaustive-ish checks of gemm/bmm_fast.h against memcmp / memcpy / a naive
// transpose, over all source/destination alignments and many lengths.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bmm_fast.h"
static unsigned rng = 12345;
static int8_t rb() { rng = rng * 1103515245u + 12345u; return (int8_t)(rng >> 16); }
int main() {
  long checks = 0, fails = 0;
  // Buffers end at the end of the last aligned word that holds a requested
  // byte, so ASan flags any read of a word with no requested byte in it.
#define R4(v) ((((v) + 3) / 4) * 4 + 4 * ((v) == 0))
  for (int n = 0; n <= 300; ++n)
    for (int ax = 0; ax < 4; ++ax)
      for (int ay = 0; ay < 4; ++ay)
        for (int diff = -1; diff < n; diff += (n > 40 ? 7 : 1)) {
          int8_t* bx = (int8_t*)malloc(R4(n + ax));
          int8_t* by = (int8_t*)malloc(R4(n + ay));
          int8_t* x = bx + ax; int8_t* y = by + ay;
          for (int i = 0; i < n; ++i) x[i] = y[i] = rb();
          if (diff >= 0) y[diff] ^= (int8_t)(1 << (rng % 8));
          const bool want = memcmp(x, y, n) == 0;
          if (aaml_bmm::RowsEqual(x, y, n) != want) { ++fails; if (fails < 5) printf("RowsEqual n=%d ax=%d ay=%d diff=%d\n", n, ax, ay, diff); }
          ++checks; free(bx); free(by);
        }
  // CopyFromAligned: src aligned, dst any alignment; check guard bytes.
  for (int n = 0; n <= 300; ++n)
    for (int ad = 0; ad < 4; ++ad) {
      int8_t* src = (int8_t*)malloc(R4(n));
      int8_t* bd = (int8_t*)malloc(n + 32);
      for (int i = 0; i < n; ++i) src[i] = rb();
      memset(bd, 0x5a, n + 32);
      aaml_bmm::CopyFromAligned(bd + 8 + ad, src, n);
      bool ok = memcmp(bd + 8 + ad, src, n) == 0;
      for (int i = 0; i < 8 + ad; ++i) ok &= bd[i] == 0x5a;
      for (int i = 8 + ad + n; i < n + 32; ++i) ok &= bd[i] == 0x5a;
      if (!ok) { ++fails; if (fails < 5) printf("Copy n=%d ad=%d\n", n, ad); }
      ++checks; free(src); free(bd);
    }
  // TransposeLast2: aligned and unaligned sources, cols % 4 = 0..3.
  const int dims[][3] = {{8, 125, 64}, {1, 1, 1}, {2, 3, 5}, {3, 17, 4}, {1, 64, 125},
                         {4, 125, 63}, {2, 7, 8}, {1, 125, 66}, {5, 1, 12}};
  for (const auto& d : dims)
    for (int as = 0; as < 2; ++as) {
      const int b = d[0], r = d[1], c = d[2], sz = b * r * c;
      int8_t* bin = (int8_t*)malloc(sz + as);
      int8_t* in = bin + as;
      int8_t* out = (int8_t*)malloc(sz);
      for (int i = 0; i < sz; ++i) in[i] = rb();
      aaml_bmm::TransposeLast2(in, out, b, r, c);
      bool ok = true;
      for (int bb = 0; bb < b; ++bb)
        for (int i = 0; i < r; ++i)
          for (int j = 0; j < c; ++j)
            ok &= out[bb * r * c + j * r + i] == in[bb * r * c + i * c + j];
      if (!ok) { ++fails; printf("Transpose %d %d %d as=%d\n", b, r, c, as); }
      ++checks; free(bin); free(out);
    }
  printf("%s: %ld checks, %ld failures\n", fails ? "FAIL" : "PASS", checks, fails);
  return fails != 0;
}
