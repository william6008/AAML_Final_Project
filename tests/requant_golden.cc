// O2-B P1: golden model of the FC requant the NPU would implement, checked
// against TFLM's own MultiplyByQuantizedMultiplier (double rounding, the
// variant compiled here because TFLITE_SINGLE_ROUNDING is not set).
// Hardware formula, for multiplier M in [0, 2^31) and shift <= 0:
//   p = (int64)acc * M                       (signed 32 x unsigned 31)
//   h = (p + 2^30) >> 31                     (arithmetic; equals SRDHM)
//   r = -shift; q = (h >> r) + ((h & mask) > (mask >> 1) + (h < 0))
//   out = clamp(q + out_zp, act_min, act_max)
// Build: see tests/run_requant_golden.sh
#include <stdint.h>
#include <stdio.h>

#include "tensorflow/lite/kernels/internal/common.h"

static int32_t HwRequant(int32_t acc, int32_t m, int shift) {
  const int64_t p = (int64_t)acc * (int64_t)m;
  const int32_t h = (int32_t)((p + (int64_t(1) << 30)) >> 31);
  const int r = -shift;
  const int32_t mask = (int32_t)((int64_t(1) << r) - 1);
  const int32_t rem = h & mask;
  const int32_t thr = (mask >> 1) + (h < 0 ? 1 : 0);
  return (h >> r) + (rem > thr ? 1 : 0);
}

static uint64_t s = 0x9e3779b97f4a7c15ull;
static uint32_t R() {
  s ^= s << 13; s ^= s >> 7; s ^= s << 17;
  return (uint32_t)(s >> 16);
}

int main() {
  const int32_t accs_edge[] = {INT32_MIN, INT32_MIN + 1, -1073741824, -65536,
                               -2, -1, 0, 1, 2, 65535, 1073741824,
                               INT32_MAX - 1, INT32_MAX};
  const int32_t mults_edge[] = {0, 1, 1 << 30, (1 << 30) + 1, 1077444564,
                                2029441691, INT32_MAX};
  uint64_t n = 0, bad = 0;
  for (int shift = -31; shift <= 0; ++shift) {
    for (int32_t a : accs_edge)
      for (int32_t m : mults_edge) {
        ++n;
        if (HwRequant(a, m, shift) !=
            tflite::MultiplyByQuantizedMultiplier(a, m, shift)) {
          if (bad++ < 10) printf("edge diff a=%d m=%d shift=%d\n", a, m, shift);
        }
      }
    for (int i = 0; i < 400000; ++i) {
      int32_t a = (int32_t)(R() << 16 | (R() & 0xffff));
      if (i & 1) a >>= (R() % 31);  // spread magnitudes
      int32_t m = (int32_t)((1u << 30) + (R() << 14 ^ R()) % (1u << 30));
      if ((i & 7) == 0) m = (int32_t)((R() << 16 ^ R()) & 0x7fffffff);
      ++n;
      if (HwRequant(a, m, shift) !=
          tflite::MultiplyByQuantizedMultiplier(a, m, shift)) {
        if (bad++ < 10) printf("diff a=%d m=%d shift=%d\n", a, m, shift);
      }
    }
  }
  printf("%s: %llu requant cases (shift -31..0), %llu differ\n",
         bad ? "FAIL" : "PASS", (unsigned long long)n,
         (unsigned long long)bad);
  return bad ? 1 : 0;
}
