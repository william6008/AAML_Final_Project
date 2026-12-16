#ifndef AAML_GEMM_BERT_VECTOR_H_
#define AAML_GEMM_BERT_VECTOR_H_

#include <stddef.h>
#include <stdint.h>

#include "cbo.h"
#include "cfu.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace bert_vector {

enum Op { kAdd, kSub, kMul, kSquaredDifference };
enum TransferOp { kReshape, kStridedSlice, kTranspose, kGather };

struct State {
  uint32_t enabled;
  uint32_t calls[4];
  uint32_t errors;
  uint32_t transfers[4];
  uint32_t lookup_calls[2];
  uint32_t mean_calls;
  uint32_t cast_calls, quantize_calls, dequantize_calls, softmax_calls;
  const uint32_t* active_breakpoints;
};
inline State& GetState() {
  static State state = {};
  return state;
}

#if defined(__riscv)
inline bool Overlaps(uintptr_t a, size_t a_size, uintptr_t b, size_t b_size) {
  return a <= b ? b - a < a_size : a - b < b_size;
}

inline void Clean(const void* ptr, size_t bytes) {
  const uintptr_t end = reinterpret_cast<uintptr_t>(ptr) + bytes;
  for (uintptr_t p = reinterpret_cast<uintptr_t>(ptr) & ~uintptr_t{31}; p < end; p += 32)
    cbo_clean(reinterpret_cast<const void*>(p));
}

inline void Invalidate(void* ptr, size_t bytes) {
  const uintptr_t end = reinterpret_cast<uintptr_t>(ptr) + bytes;
  for (uintptr_t p = reinterpret_cast<uintptr_t>(ptr) & ~uintptr_t{31}; p < end; p += 32)
    cbo_invalidate(reinterpret_cast<const void*>(p));
}

inline bool RightShiftFits(int shift) {
  return shift >= -31 && shift <= 0;
}

inline bool Try(Op operation, const tflite::ArithmeticParams& p,
                const int8_t* a, size_t a_bytes, const int8_t* b, size_t b_bytes,
                int8_t* result, int rows, int cols, int a_stride, int b_stride,
                bool a_increment, bool b_increment) {
  if (!GetState().enabled || rows <= 0 || rows > 65535 || cols <= 0 || cols > 65535 ||
      (a_stride < 0 || a_stride > 65535 || b_stride < 0 || b_stride > 65535) ||
      !RightShiftFits(p.output_shift)) return false;

  const size_t bytes = static_cast<size_t>(rows) * cols;
  // Small tensors are cheaper in the CPU path. Overlapping tensors need the
  // reference evaluation order, including recovery from a partial AXI write.
  if (bytes < 256 ||
      Overlaps(reinterpret_cast<uintptr_t>(result), bytes, reinterpret_cast<uintptr_t>(a), a_bytes) ||
      Overlaps(reinterpret_cast<uintptr_t>(result), bytes, reinterpret_cast<uintptr_t>(b), b_bytes))
    return false;

  const bool mul = operation == kMul;
  if (!mul && (!RightShiftFits(p.input1_shift) || !RightShiftFits(p.input2_shift) ||
               p.left_shift < 0 || p.left_shift > 23)) return false;

  Clean(a, a_bytes);
  Clean(b, b_bytes);
  Clean(result, bytes);
  __asm__ volatile("fence rw,rw" ::: "memory");

  cfu_op4_hw(0, a, b);
  cfu_op4_hw(1, result, (static_cast<uint32_t>(rows) << 16) | cols);
  cfu_op4_hw(2, (static_cast<uint32_t>(a_stride) << 16) | b_stride,
              static_cast<uint32_t>(operation) | (uint32_t{a_increment} << 2) |
              (uint32_t{b_increment} << 3));
  const uint32_t input_offsets = (static_cast<uint32_t>(static_cast<uint16_t>(p.input1_offset)) << 16) |
                                 static_cast<uint16_t>(p.input2_offset);
  const uint32_t limits_and_shift = (static_cast<uint32_t>(static_cast<uint8_t>(p.quantized_activation_max)) << 24) |
                                   (static_cast<uint32_t>(static_cast<uint8_t>(p.quantized_activation_min)) << 16) |
                                   (static_cast<uint32_t>(static_cast<uint8_t>(p.output_offset)) << 8) |
                                   (mul ? 0 : p.left_shift);
  cfu_op4_hw(3, input_offsets, limits_and_shift);
  cfu_op4_hw(4, mul ? 0 : p.input1_multiplier, mul ? 0 : p.input2_multiplier);
  const uint32_t right_shifts = (static_cast<uint32_t>(-p.output_shift) << 10) |
                                (mul ? 0 : (static_cast<uint32_t>(-p.input2_shift) << 5) |
                                           static_cast<uint32_t>(-p.input1_shift));
  cfu_op4_hw(5, p.output_multiplier, right_shifts);
  const uint32_t status = cfu_op4_hw(6, 0, 0);
  __asm__ volatile("fence rw,rw" ::: "memory");
  Invalidate(result, bytes);
  __asm__ volatile("fence rw,rw" ::: "memory");
  if (status != 0) {
    ++GetState().errors;
    return false;
  }
  ++GetState().calls[operation];
  return true;
}
inline bool Transfer(TransferOp op, const void* source, size_t source_bytes,
                     const int32_t* indices, void* output, int rows, int cols,
                     int stride, int groups, int group_stride, uint32_t index_limit,
                     bool source_read_only) {
  if (!GetState().enabled || rows <= 0 || rows > 65535 ||
      cols <= 0 || cols > 65535 || stride < 0 || stride > 65535 ||
      groups <= 0 || groups > 65535 || group_stride < 0 || group_stride > 65535)
    return false;
  const size_t output_bytes = static_cast<size_t>(rows) * cols * groups;
  if (output_bytes < 256 ||
      Overlaps(reinterpret_cast<uintptr_t>(source), source_bytes,
               reinterpret_cast<uintptr_t>(output), output_bytes)) return false;

  if (!source_read_only) Clean(source, source_bytes);
  if (indices != nullptr) Clean(indices, static_cast<size_t>(rows) * sizeof(*indices));
  Clean(output, output_bytes);
  __asm__ volatile("fence rw,rw" ::: "memory");
  cfu_op4_hw(0, source, indices);
  cfu_op4_hw(1, output, (static_cast<uint32_t>(rows) << 16) | cols);
  cfu_op4_hw(2, static_cast<uint32_t>(stride) << 16, 0);
  cfu_op4_hw(9, (static_cast<uint32_t>(groups) << 16) | group_stride, index_limit);
  uint32_t status;
  switch (op) {
    case kTranspose: status = cfu_op4_hw(8, 0, 0); break;
    case kGather: status = cfu_op4_hw(10, 0, 0); break;
    default: status = cfu_op4_hw(7, 0, 0); break;
  }
  __asm__ volatile("fence rw,rw" ::: "memory");
  Invalidate(output, output_bytes);
  __asm__ volatile("fence rw,rw" ::: "memory");
  if (status != 0) {
    ++GetState().errors;
    return false;
  }
  ++GetState().transfers[op];
  return true;
}
inline uint32_t FloatBits(float value) {
  uint32_t bits;
  __builtin_memcpy(&bits, &value, sizeof(bits));
  return bits;
}

inline float FloatFromBits(uint32_t bits) {
  float value;
  __builtin_memcpy(&value, &bits, sizeof(value));
  return value;
}

inline uint32_t FloatKey(uint32_t bits) {
  return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

inline float FloatFromKey(uint32_t key) {
  return FloatFromBits(key & 0x80000000u ? key ^ 0x80000000u : ~key);
}

inline bool Cast(const int32_t* input, float* result, int count) {
  if (!GetState().enabled || count <= 0) return false;
  for (int i = 0; i < count; ++i)
    result[i] = FloatFromBits(cfu_op6_hw(0, static_cast<uint32_t>(input[i]), 0));
  ++GetState().cast_calls;
  return true;
}

inline bool Dequantize(const int8_t* input, float* result, int count, float scale, int zero_point) {
  if (!GetState().enabled || count <= 0 || zero_point < -128 || zero_point > 127)
    return false;
  const uint32_t scale_bits = FloatBits(scale);
  const uint32_t exponent = (scale_bits >> 23) & 255;
  // These normal exponents keep every centered INT8 product in the normal range.
  if (scale_bits & 0x80000000u || exponent < 32 || exponent > 220) return false;
  for (int i = 0; i < count; ++i) {
    const int32_t centered = input[i] - zero_point;
    result[i] = FloatFromBits(cfu_op6_hw(1, static_cast<uint32_t>(centered), scale_bits));
  }
  ++GetState().dequantize_calls;
  return true;
}

inline bool Quantize(const float* input, int8_t* output, int count,
                     const uint32_t* breakpoints, float scale) {
  if (!GetState().enabled || breakpoints == nullptr || count <= 0) return false;
  // TFLM rounds to int32 before clamping. Leave operands outside that
  // representable range to its original path.
  const uint32_t limit = FloatBits(scale * 268435456.0f);
  for (int i = 0; i < count; ++i)
    if ((FloatBits(input[i]) & 0x7fffffffu) > limit) return false;
  if (GetState().active_breakpoints != breakpoints) {
    for (unsigned i = 1; i < 256; ++i) cfu_op6_hw(2, i, breakpoints[i]);
    GetState().active_breakpoints = breakpoints;
  }
  for (int i = 0; i < count; ++i)
    output[i] = static_cast<int8_t>(cfu_op6_hw(3, FloatBits(input[i]), 0));
  ++GetState().quantize_calls;
  return true;
}

inline bool Softmax(const int8_t* input, int8_t* output, int rows, int cols,
                    const int32_t* exp_table) {
  if (!GetState().enabled || exp_table == nullptr || rows <= 0 || rows > 65535 ||
      cols <= 0 || cols > 128) return false;
  const size_t bytes = static_cast<size_t>(rows) * cols;
  if (Overlaps(reinterpret_cast<uintptr_t>(input), bytes,
               reinterpret_cast<uintptr_t>(output), bytes)) return false;
  Clean(input, bytes);
  Clean(exp_table, 256 * sizeof(*exp_table));
  Clean(output, bytes);
  __asm__ volatile("fence rw,rw" ::: "memory");
  cfu_op4_hw(0, input, exp_table);
  cfu_op4_hw(1, output, (static_cast<uint32_t>(rows) << 16) | cols);
  cfu_op4_hw(2, static_cast<uint32_t>(cols) << 16, 0);
  const uint32_t status = cfu_op4_hw(13, 0, 0);
  __asm__ volatile("fence rw,rw" ::: "memory");
  Invalidate(output, bytes);
  __asm__ volatile("fence rw,rw" ::: "memory");
  if (status != 0) {
    ++GetState().errors;
    return false;
  }
  ++GetState().softmax_calls;
  return true;
}

inline bool Mean(const int8_t* input, int8_t* output, int rows, int cols,
                 const int32_t* thresholds) {
  if (!GetState().enabled || thresholds == nullptr ||
      rows <= 0 || rows > 65535 || cols <= 0 || cols > 65535) return false;
  const size_t input_bytes = static_cast<size_t>(rows) * cols;
  if (Overlaps(reinterpret_cast<uintptr_t>(input), input_bytes,
               reinterpret_cast<uintptr_t>(output), rows)) return false;
  Clean(input, input_bytes);
  Clean(thresholds, 256 * sizeof(*thresholds));
  Clean(output, rows);
  __asm__ volatile("fence rw,rw" ::: "memory");
  cfu_op4_hw(0, input, thresholds);
  cfu_op4_hw(1, output, (static_cast<uint32_t>(rows) << 16) | cols);
  cfu_op4_hw(2, static_cast<uint32_t>(cols) << 16, 0);
  const uint32_t status = cfu_op4_hw(14, 0, 0);
  __asm__ volatile("fence rw,rw" ::: "memory");
  Invalidate(output, rows);
  __asm__ volatile("fence rw,rw" ::: "memory");
  if (status != 0) {
    ++GetState().errors;
    return false;
  }
  ++GetState().mean_calls;
  return true;
}

inline bool Lookup(const int8_t* input, int8_t* output, int count,
                   const int8_t* table, int minimum_input, bool rsqrt) {
  if (!GetState().enabled || table == nullptr || count <= 0 || count > 65535 ||
      Overlaps(reinterpret_cast<uintptr_t>(input), count,
               reinterpret_cast<uintptr_t>(output), count)) return false;
  Clean(input, count);
  Clean(table, 256);
  Clean(output, count);
  __asm__ volatile("fence rw,rw" ::: "memory");
  cfu_op4_hw(0, input, table);
  cfu_op4_hw(1, output, (1u << 16) | static_cast<uint32_t>(count));
  cfu_op4_hw(3, 0, static_cast<uint32_t>(static_cast<uint8_t>(minimum_input)) << 16);
  const uint32_t status = cfu_op4_hw(11, 0, 0);
  __asm__ volatile("fence rw,rw" ::: "memory");
  Invalidate(output, count);
  __asm__ volatile("fence rw,rw" ::: "memory");
  if (status == 2) ++GetState().errors;
  if (status != 0) return false;
  ++GetState().lookup_calls[rsqrt ? 1 : 0];
  return true;
}

#else
inline bool Transfer(TransferOp, const void*, size_t, const int32_t*, void*, int, int,
                     int, int, int, uint32_t, bool) {
  return false;
}

#endif

}  // namespace bert_vector
#endif  // AAML_GEMM_BERT_VECTOR_H_
