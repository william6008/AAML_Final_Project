#ifndef AAML_GEMM_BMM_FAST_H_
#define AAML_GEMM_BMM_FAST_H_

// CPU helpers for BATCH_MATMUL. All are exact byte operations:
// - RowsEqual: equality of two byte rows (replaces memcmp(...) == 0).
// - TransposeLast2: out[b][c][r] = in[b][r][c] for INT8.
// - CopyFromAligned: memcpy from a 4-byte aligned source.
// newlib's memcmp/memcpy fall back to byte loops when the two pointers are
// not equally aligned, which is the common case for 125-byte BMM rows. These
// versions read aligned 32-bit words and recombine them with shifts. A word
// is read only when it holds at least one byte of the requested range.

#include <stddef.h>
#include <stdint.h>

namespace aaml_bmm {

typedef uint32_t __attribute__((may_alias)) word_t;

inline uint32_t LoadAligned(const int8_t* p) {
  return *reinterpret_cast<const word_t*>(p);
}

// Little-endian: the word that starts at byte address base + 4k + s, built
// from the aligned words w0 (covering base + 4k) and w1 (the next one).
inline uint32_t Funnel(uint32_t w0, uint32_t w1, unsigned shift_bits) {
  return (w0 >> shift_bits) | (w1 << (32u - shift_bits));
}

inline bool RowsEqual(const int8_t* x, const int8_t* y, int n) {
  // Bring y to a word boundary byte by byte.
  while (n > 0 && (reinterpret_cast<uintptr_t>(y) & 3u) != 0) {
    if (*x != *y) return false;
    ++x; ++y; --n;
  }
  const int words = n >> 2;
  const unsigned s = reinterpret_cast<uintptr_t>(x) & 3u;
  if (words > 0) {
    if (s == 0) {
      for (int k = 0; k < words; ++k)
        if (LoadAligned(x + 4 * k) != LoadAligned(y + 4 * k)) return false;
    } else {
      // x - s is aligned; chunk k uses aligned words k and k + 1, and the
      // last byte of chunk k (x + 4k + 3) lies in word k + 1.
      const int8_t* xa = x - s;
      const unsigned sb = 8u * s;
      uint32_t w0 = LoadAligned(xa);
      for (int k = 0; k < words; ++k) {
        const uint32_t w1 = LoadAligned(xa + 4 * (k + 1));
        if (Funnel(w0, w1, sb) != LoadAligned(y + 4 * k)) return false;
        w0 = w1;
      }
    }
  }
  for (int i = words * 4; i < n; ++i)
    if (x[i] != y[i]) return false;
  return true;
}

// dst may have any alignment; src must be 4-byte aligned.
inline void CopyFromAligned(int8_t* dst, const int8_t* src, int n) {
  // Head: bytes until dst is aligned.
  int h = static_cast<int>((4u - (reinterpret_cast<uintptr_t>(dst) & 3u)) & 3u);
  if (h > n) h = n;
  for (int i = 0; i < h; ++i) dst[i] = src[i];
  dst += h; n -= h;
  const int8_t* s = src + h;  // source now at offset h from an aligned word
  const int words = n >> 2;
  word_t* d = reinterpret_cast<word_t*>(dst);
  if (h == 0) {
    for (int k = 0; k < words; ++k) d[k] = LoadAligned(s + 4 * k);
  } else if (words > 0) {
    const unsigned sb = 8u * static_cast<unsigned>(h);
    uint32_t w0 = LoadAligned(src);
    for (int k = 0; k < words; ++k) {
      const uint32_t w1 = LoadAligned(src + 4 * (k + 1));
      d[k] = Funnel(w0, w1, sb);
      w0 = w1;
    }
  }
  for (int i = words * 4; i < n; ++i) dst[i] = s[i];
}

// in: batches x rows x cols, out: batches x cols x rows (INT8).
inline void TransposeLast2(const int8_t* in, int8_t* out, int batches,
                           int rows, int cols) {
  const int plane = rows * cols;
  for (int b = 0; b < batches; ++b) {
    const int8_t* src = in + b * plane;
    int8_t* dst = out + b * plane;
    int c = 0;
    if (((reinterpret_cast<uintptr_t>(src) | static_cast<unsigned>(cols)) & 3u) == 0) {
      // Every source row is word aligned: one load feeds four output rows.
      for (; c + 4 <= cols; c += 4) {
        int8_t* d0 = dst + c * rows;
        int8_t* d1 = d0 + rows;
        int8_t* d2 = d1 + rows;
        int8_t* d3 = d2 + rows;
        const int8_t* sp = src + c;
        for (int r = 0; r < rows; ++r, sp += cols) {
          const uint32_t w = LoadAligned(sp);
          d0[r] = static_cast<int8_t>(w);
          d1[r] = static_cast<int8_t>(w >> 8);
          d2[r] = static_cast<int8_t>(w >> 16);
          d3[r] = static_cast<int8_t>(w >> 24);
        }
      }
    }
    for (; c < cols; ++c)
      for (int r = 0; r < rows; ++r) dst[c * rows + r] = src[r * cols + c];
  }
}

}  // namespace aaml_bmm

#endif  // AAML_GEMM_BMM_FAST_H_
