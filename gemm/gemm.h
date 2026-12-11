#ifndef AAML_GEMM_GEMM_H_
#define AAML_GEMM_GEMM_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "cbo.h"
#include "cfu.h"
#include "tensorflow/lite/micro/aaml_op_profile.h"

namespace aaml_gemm {

struct Profile {
  uint64_t commands;
  uint64_t fully_connected;
  uint64_t batch_matmul;
  uint64_t packed_matrix;
  uint64_t fallback;
};

inline Profile& profile() {
  static Profile state = {};
  return state;
}

struct MatrixCache {
  alignas(32) int8_t packed[131072];
  const int8_t* original;
  int rows;
  int depth;
  bool valid;
  bool is_packed;
};

inline MatrixCache& matrix_cache() {
  static MatrixCache state = {};
  return state;
}

// Runtime switches (x86 A/B checks). Kept in a 32-byte .bss object.
struct Control {
  uint32_t disabled;        // every GEMM path returns nullptr (reference)
  uint32_t block_disabled;  // FC block mode off; per-row DotRows only
  uint32_t block_calls;     // DotRowsBlock commands issued
  uint32_t pad[5];
};

inline Control& control() {
  static Control state;
  return state;
}

// Dynamic BatchMatMul inputs may reuse an address with new contents on the
// next Invoke. The kernel calls this once for each new matrix batch.
inline void InvalidateMatrixCache() { matrix_cache().valid = false; }

// Compute one GEMM output row against a row-major INT8 matrix. A is one
// depth-element vector and B has rows rows, each with depth elements.
// Returned INT32 accumulators exclude bias and requantization.
inline const int32_t* DotRows(const int8_t* a, const int8_t* b, int rows,
                              int depth, int a_offset, int b_offset,
                              int source = 0) {
#if !defined(AAML_GEMM_EMULATE) && !defined(__riscv)
  // Host baseline builds retain the exact unmodified reference loop.
  (void)a; (void)b; (void)rows; (void)depth;
  (void)a_offset; (void)b_offset; (void)source;
  return nullptr;
#else
  if (control().disabled) return nullptr;
  const bool prof = g_aaml_op_profile.enabled;
  const int prof_src = (source == 1 || source == 2) ? source : 0;
  const uint64_t prof_t0 = prof ? aaml_prof_now() : 0;
  if (!a || !b || rows <= 0 || rows > 4096 ||
      depth <= 0 || depth > 8192 ||
      a_offset < -256 || a_offset > 255 ||
      b_offset < -256 || b_offset > 255) {
    ++profile().fallback;
    return nullptr;
  }

  const int padded_depth = (depth + 3) & ~3;
  const bool pack_a = ((uintptr_t)a & 3u) != 0 || padded_depth != depth;
  const bool pack_b = ((uintptr_t)b & 3u) != 0 || padded_depth != depth;
  if (pack_b && (size_t)rows * (size_t)padded_depth > 131072u) {
    ++profile().fallback;
    return nullptr;
  }
  alignas(32) static int8_t packed_a[8192];
  alignas(32) static int32_t result[4096];

  const int8_t* input = a;
  MatrixCache& cache = matrix_cache();
  const bool reuse_matrix =
      cache.valid && cache.original == b && cache.rows == rows &&
      cache.depth == depth && cache.is_packed == pack_b;
  const int8_t* matrix = pack_b ? cache.packed : b;
  if (pack_a) {
    memcpy(packed_a, a, depth);
    memset(packed_a + depth, 0, padded_depth - depth);
    input = packed_a;
  }
  if (!reuse_matrix) {
    if (pack_b) {
      for (int row = 0; row < rows; ++row) {
        memcpy(cache.packed + row * padded_depth, b + row * depth, depth);
        memset(cache.packed + row * padded_depth + depth, 0,
               padded_depth - depth);
      }
      ++profile().packed_matrix;
    }
    cache.original = b;
    cache.rows = rows;
    cache.depth = depth;
    cache.is_packed = pack_b;
    cache.valid = true;
  }

#if defined(AAML_GEMM_EMULATE)
  for (int row = 0; row < rows; ++row) {
    int32_t acc = 0;
    for (int k = 0; k < padded_depth; ++k) {
      acc += (int32_t(input[k]) + a_offset) *
             (int32_t(matrix[row * padded_depth + k]) + b_offset);
    }
    result[row] = acc;
  }
#elif defined(__riscv)
  // CPU and NPU access the same DDR through different caches/AXI masters.
  // Flush all source lines and discard stale result lines around the DMA.
  const uintptr_t a_first = (uintptr_t)input & ~(uintptr_t)31;
  const uintptr_t a_last =
      ((uintptr_t)input + padded_depth + 31u) & ~(uintptr_t)31;
  for (uintptr_t p = a_first; p < a_last; p += 32)
    cbo_clean((const void*)p);

  if (!reuse_matrix) {
    const uintptr_t b_first = (uintptr_t)matrix & ~(uintptr_t)31;
    const uintptr_t b_last =
        ((uintptr_t)matrix + (size_t)rows * padded_depth + 31u) &
        ~(uintptr_t)31;
    for (uintptr_t p = b_first; p < b_last; p += 32)
      cbo_clean((const void*)p);
  }

  const uintptr_t c_first = (uintptr_t)result;
  const uintptr_t c_last =
      (c_first + (size_t)rows * sizeof(int32_t) + 31u) & ~(uintptr_t)31;
  for (uintptr_t p = c_first; p < c_last; p += 32)
    cbo_clean((const void*)p);
  __asm__ volatile("fence rw,rw" ::: "memory");

  const uint64_t prof_t1 = prof ? aaml_prof_now() : 0;
  (void)cfu_op3_hw(0, (uintptr_t)input, (uintptr_t)matrix);
  (void)cfu_op3_hw(1, (uintptr_t)result,
                   ((uint32_t)rows << 16) | (uint32_t)padded_depth);
  (void)cfu_op3_hw(2, (uint32_t)a_offset, (uint32_t)b_offset);
  const uint32_t status = cfu_op3_hw(3, 0, 0);
  const uint64_t prof_t2 = prof ? aaml_prof_now() : 0;
  if (status != 0) {
    ++profile().fallback;
    return nullptr;
  }

  __asm__ volatile("fence rw,rw" ::: "memory");
  for (uintptr_t p = c_first; p < c_last; p += 32)
    cbo_invalidate((const void*)p);
  __asm__ volatile("fence rw,rw" ::: "memory");
#else
  return nullptr;
#endif

  // Zero-padded lanes contribute a_offset*b_offset; remove only that
  // artificial contribution. Valid model elements retain reference order.
  const int32_t tail_correction =
      (padded_depth - depth) * a_offset * b_offset;
  if (tail_correction != 0) {
    for (int row = 0; row < rows; ++row)
      result[row] -= tail_correction;
  }
#if defined(__riscv) && !defined(AAML_GEMM_EMULATE)
  if (prof) {
    const uint64_t prof_t3 = aaml_prof_now();
    g_aaml_op_profile.gemm_prep_cycles[prof_src] += prof_t1 - prof_t0;
    g_aaml_op_profile.gemm_npu_cycles[prof_src] += prof_t2 - prof_t1;
    g_aaml_op_profile.gemm_post_cycles[prof_src] += prof_t3 - prof_t2;
    g_aaml_op_profile.gemm_matrix_bytes[prof_src] +=
        (uint64_t)rows * (uint64_t)padded_depth;
    ++g_aaml_op_profile.gemm_calls[prof_src];
  }
#else
  (void)prof; (void)prof_src; (void)prof_t0;
#endif
  ++profile().commands;
  if (source == 1) ++profile().fully_connected;
  if (source == 2) ++profile().batch_matmul;
  return result;
#endif
}

// ---------------------------------------------------------------------------
// Block mode (NPU funct7=4/5): up to kBlockRows activation rows share every
// streamed weight word. Row r of the block is a + r * a_stride; weight row c
// is b + c * depth. The result holds C[c][r] at result[c * kBlockRows + r]
// (a 64-byte output row per weight row), INT32 without bias.
constexpr int kBlockRows = 16;
constexpr int kBlockMaxCols = 2048;
constexpr int kBlockMaxDepth = 2048;

inline bool BlockSupported(const int8_t* a, int a_stride, const int8_t* b,
                           int cols, int depth, int a_offset, int b_offset) {
#if !defined(AAML_GEMM_EMULATE) && !defined(__riscv)
  (void)a; (void)a_stride; (void)b; (void)cols; (void)depth;
  (void)a_offset; (void)b_offset;
  return false;
#else
  if (control().disabled || control().block_disabled) return false;
  return a && b && cols > 0 && cols <= kBlockMaxCols && depth > 0 &&
         depth <= kBlockMaxDepth && (depth & 3) == 0 &&
         (a_stride & 3) == 0 && a_stride >= depth && a_stride <= 65532 &&
         ((uintptr_t)a & 3u) == 0 && ((uintptr_t)b & 3u) == 0 &&
         a_offset >= -256 && a_offset <= 255 &&
         b_offset >= -256 && b_offset <= 255;
#endif
}

// Write back any CPU-cached lines of the weight matrix once per FC call.
inline void BlockPrepareMatrix(const int8_t* b, int cols, int depth) {
#if defined(__riscv) && !defined(AAML_GEMM_EMULATE)
  const uintptr_t first = (uintptr_t)b & ~(uintptr_t)31;
  const uintptr_t last =
      ((uintptr_t)b + (size_t)cols * depth + 31u) & ~(uintptr_t)31;
  for (uintptr_t p = first; p < last; p += 32) cbo_clean((const void*)p);
  __asm__ volatile("fence rw,rw" ::: "memory");
#else
  (void)b; (void)cols; (void)depth;
#endif
}

// Caller checked BlockSupported. Returns nullptr if the NPU reports an error.
inline const int32_t* DotRowsBlock(const int8_t* a, int a_stride, int m,
                                   const int8_t* b, int cols, int depth,
                                   int a_offset, int b_offset) {
#if !defined(AAML_GEMM_EMULATE) && !defined(__riscv)
  (void)a; (void)a_stride; (void)m; (void)b; (void)cols; (void)depth;
  (void)a_offset; (void)b_offset;
  return nullptr;
#else
  alignas(64) static int32_t result[kBlockMaxCols * kBlockRows];
  if (m <= 0 || m > kBlockRows) return nullptr;
  const bool prof = g_aaml_op_profile.enabled;
  const uint64_t prof_t0 = prof ? aaml_prof_now() : 0;
  ++control().block_calls;
#if defined(AAML_GEMM_EMULATE)
  for (int c = 0; c < cols; ++c) {
    for (int r = 0; r < m; ++r) {
      const int8_t* row = a + r * a_stride;
      int32_t acc = 0;
      for (int k = 0; k < depth; ++k)
        acc += (int32_t(row[k]) + a_offset) *
               (int32_t(b[c * depth + k]) + b_offset);
      result[c * kBlockRows + r] = acc;
    }
  }
  const uint64_t prof_t1 = prof_t0, prof_t2 = prof_t0;
#else
  for (int r = 0; r < m; ++r) {
    const uintptr_t first = (uintptr_t)(a + r * a_stride) & ~(uintptr_t)31;
    const uintptr_t last =
        ((uintptr_t)(a + r * a_stride) + depth + 31u) & ~(uintptr_t)31;
    for (uintptr_t p = first; p < last; p += 32) cbo_clean((const void*)p);
  }
  const uintptr_t c_first = (uintptr_t)result;
  const uintptr_t c_last =
      c_first + (size_t)cols * kBlockRows * sizeof(int32_t);
  for (uintptr_t p = c_first; p < c_last; p += 32)
    cbo_clean((const void*)p);
  __asm__ volatile("fence rw,rw" ::: "memory");

  const uint64_t prof_t1 = prof ? aaml_prof_now() : 0;
  (void)cfu_op3_hw(0, (uintptr_t)a, (uintptr_t)b);
  (void)cfu_op3_hw(1, (uintptr_t)result,
                   ((uint32_t)cols << 16) | (uint32_t)depth);
  (void)cfu_op3_hw(2, (uint32_t)a_offset, (uint32_t)b_offset);
  (void)cfu_op3_hw(4, (uint32_t)m, (uint32_t)a_stride);
  const uint32_t status = cfu_op3_hw(5, 0, 0);
  const uint64_t prof_t2 = prof ? aaml_prof_now() : 0;
  __asm__ volatile("fence rw,rw" ::: "memory");
  for (uintptr_t p = c_first; p < c_last; p += 32)
    cbo_invalidate((const void*)p);
  __asm__ volatile("fence rw,rw" ::: "memory");
  if (status != 0) {
    ++profile().fallback;
    return nullptr;
  }
#endif
  if (prof) {
    const uint64_t prof_t3 = aaml_prof_now();
    g_aaml_op_profile.gemm_prep_cycles[1] += prof_t1 - prof_t0;
    g_aaml_op_profile.gemm_npu_cycles[1] += prof_t2 - prof_t1;
    g_aaml_op_profile.gemm_post_cycles[1] += prof_t3 - prof_t2;
    g_aaml_op_profile.gemm_matrix_bytes[1] += (uint64_t)cols * depth;
    ++g_aaml_op_profile.gemm_calls[1];
  }
  ++profile().commands;
  ++profile().fully_connected;
  return result;
#endif
}

}  // namespace aaml_gemm

#endif  // AAML_GEMM_GEMM_H_
