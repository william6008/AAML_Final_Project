// AAML final project: exact fast paths for int8 elementwise ops
// (ADD, SUB, MUL, SQUARED_DIFFERENCE) and last-axis int8 MEAN.
//
// Exactness: every reference int8 function used by these ops has the form
//   out = clamp(off_o + R_o(g(R_1(x), R_2(y))))
// where R_1 / R_2 depend on one int8 operand only. They are tabulated over all
// 256 values with the same TFLM functions, so the tables equal the reference
// values bit for bit. The output requantization R_o uses the gemmlowp
// double-rounding formula written with 32-bit operations; it is checked against
// the reference for every (x, y) pair of every node on x86 (x86_sw --ew-verify).
// When one operand holds a single repeated value (scalar constant, or a
// broadcast vector whose values are all equal, checked at run time), a 256-entry
// output table is built from the same element function.
//
// Shapes are handled only for the broadcast patterns below; anything else
// returns false and the caller runs the TFLM reference kernel.
#ifndef TENSORFLOW_LITE_MICRO_KERNELS_AAML_EW_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_AAML_EW_H_

#include <stdint.h>

#include <type_traits>

#include "bert_vector.h"

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/max.h"
#include "tensorflow/lite/kernels/internal/min.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace aaml_ew {

// Runtime state. Kept in one object larger than 8 bytes on purpose: GCC puts
// small objects in .sbss, and this platform's linker script / crt0 do not
// clear .sbss (only .bss / .bss.*), so a lone bool starts with whatever DDR
// held. A board run with the flag in .sbss silently disabled every fast path.
struct State {
  uint32_t hits[5];  // nodes served: 0 ADD/SUB, 1 MUL, 2 SQDIFF, 3 MEAN, 4 LUT
  uint32_t disabled; // nonzero: use the TFLM reference kernels (x86 A/B)
  uint32_t pad[2];
};
inline State& GetState() {
  static State state;  // 32 bytes -> .bss, zeroed by crt0
  return state;
}
struct DisabledRef {
  operator bool() const { return GetState().disabled != 0; }
  DisabledRef& operator=(bool v) {
    GetState().disabled = v ? 1u : 0u;
    return *this;
  }
};
inline DisabledRef Disabled() { return DisabledRef(); }
inline uint32_t* Hits() { return GetState().hits; }

// gemmlowp SaturatingRoundingDoublingHighMul for b >= 0 (quantized
// multipliers are non-negative, so the INT32_MIN * INT32_MIN overflow case
// cannot occur). For any int64 ab, trunc((ab + nudge) / 2^31) with
// nudge = ab >= 0 ? 2^30 : 1 - 2^30 equals floor((ab + 2^30) / 2^31).
inline int32_t Srdhm(int32_t a, int32_t b) {
  const int64_t ab = static_cast<int64_t>(a) * static_cast<int64_t>(b);
  return static_cast<int32_t>((ab + (static_cast<int64_t>(1) << 30)) >> 31);
}

// gemmlowp RoundingDivideByPOT with exponent fixed per node.
struct Pot {
  int exponent;
  int32_t mask;
  int32_t half;
  void Init(int e) {
    exponent = e;
    mask = static_cast<int32_t>((static_cast<int64_t>(1) << e) - 1);
    half = mask >> 1;
  }
  inline int32_t Apply(int32_t x) const {
    const int32_t remainder = x & mask;
    const int32_t threshold = half + (x < 0 ? 1 : 0);
    return (x >> exponent) + (remainder > threshold ? 1 : 0);
  }
};

// Output requantization: MultiplyByQuantizedMultiplier (double rounding) with
// optional left shift, then offset and clamp.
struct Requant {
  int32_t multiplier;
  int left_shift;
  Pot pot;
  int32_t offset;
  int32_t act_min;
  int32_t act_max;
  // shift: TFLM convention (positive = left).
  void Init(int32_t m, int shift, int32_t off, int32_t amin, int32_t amax) {
    multiplier = m;
    left_shift = shift > 0 ? shift : 0;
    pot.Init(shift > 0 ? 0 : -shift);
    offset = off;
    act_min = amin;
    act_max = amax;
  }
  inline int8_t Apply(int32_t x) const {
    int32_t v = pot.Apply(Srdhm(x * (1 << left_shift), multiplier)) + offset;
    v = v < act_min ? act_min : v;
    v = v > act_max ? act_max : v;
    return static_cast<int8_t>(v);
  }
};

// ---------------------------------------------------------------------------
// Broadcast pattern of one input relative to the output, viewed as
// [outer, inner] with inner = last output dimension.
enum Pattern { kFull, kScalar, kRow, kCol, kUnsupported };

inline Pattern Classify(const tflite::RuntimeShape& in,
                        const tflite::RuntimeShape& out) {
  const int out_n = out.DimensionsCount();
  const int in_n = in.DimensionsCount();
  if (out_n < 1 || in_n > out_n) return kUnsupported;
  const int64_t in_flat = in.FlatSize();
  if (in_flat == 1) return kScalar;
  // Align from the right (numpy broadcasting).
  bool same = true, row = true, col = true;
  for (int i = 0; i < out_n; ++i) {
    const int oi = out_n - 1 - i;
    const int od = out.Dims(oi);
    const int id = (i < in_n) ? in.Dims(in_n - 1 - i) : 1;
    if (id != od) same = false;
    if (i == 0) {
      if (id != 1) row = false;
      if (id != od) col = false;
    } else {
      if (id != od) row = false;
      if (id != 1) col = false;
    }
  }
  if (same) return kFull;
  if (row) return kRow;
  if (col) return kCol;
  return kUnsupported;
}

// Element offset of input row r and column c for a pattern.
struct Access {
  const int8_t* base;
  int row_stride;
  int col_stride;
  void Init(const int8_t* p, Pattern pat, int inner) {
    base = p;
    switch (pat) {
      case kFull: row_stride = inner; col_stride = 1; break;
      case kRow: row_stride = 1; col_stride = 0; break;
      case kCol: row_stride = 0; col_stride = 1; break;
      default: row_stride = 0; col_stride = 0; break;
    }
  }
};

// True when every value of a (small) broadcast operand is the same.
inline bool AllEqual(const int8_t* p, int n) {
  for (int i = 1; i < n; ++i)
    if (p[i] != p[0]) return false;
  return true;
}

// Generic driver. Elem must provide: int8_t operator()(int8_t x, int8_t y).
template <typename Elem>
bool Run(const tflite::RuntimeShape& s1, const int8_t* d1,
         const tflite::RuntimeShape& s2, const int8_t* d2,
         const tflite::RuntimeShape& so, int8_t* out, const Elem& f) {
  const Pattern p1 = Classify(s1, so);
  const Pattern p2 = Classify(s2, so);
  if (p1 == kUnsupported || p2 == kUnsupported) return false;
  const int out_n = so.DimensionsCount();
  const int inner = so.Dims(out_n - 1);
  if (inner <= 0) return false;
  const int outer = static_cast<int>(so.FlatSize() / inner);
  const int n1 = static_cast<int>(s1.FlatSize());
  const int n2 = static_cast<int>(s2.FlatSize());
  if (n1 <= 0 || n2 <= 0 || outer <= 0) return false;  // empty tensors

  // Single repeated value in one operand: 256-entry output table.
  const bool c1 = (p1 != kFull) && AllEqual(d1, n1);
  const bool c2 = (p2 != kFull) && AllEqual(d2, n2);
  if (c2 && p1 == kFull) {
    int8_t lut[256];
    const int8_t k = d2[0];
    for (int v = -128; v <= 127; ++v)
      lut[v & 0xff] = f(static_cast<int8_t>(v), k);
    const int total = outer * inner;
    for (int i = 0; i < total; ++i)
      out[i] = lut[static_cast<uint8_t>(d1[i])];
    ++Hits()[4];
    return true;
  }
  if (c1 && p2 == kFull) {
    int8_t lut[256];
    const int8_t k = d1[0];
    for (int v = -128; v <= 127; ++v)
      lut[v & 0xff] = f(k, static_cast<int8_t>(v));
    const int total = outer * inner;
    for (int i = 0; i < total; ++i)
      out[i] = lut[static_cast<uint8_t>(d2[i])];
    ++Hits()[4];
    return true;
  }

  Access a1, a2;
  a1.Init(d1, p1, inner);
  a2.Init(d2, p2, inner);
  for (int r = 0; r < outer; ++r) {
    const int8_t* x = a1.base + r * a1.row_stride;
    const int8_t* y = a2.base + r * a2.row_stride;
    int8_t* o = out + r * inner;
    const int sx = a1.col_stride, sy = a2.col_stride;
    if (sx == 1 && sy == 1) {
      for (int c = 0; c < inner; ++c) o[c] = f(x[c], y[c]);
    } else if (sx == 1) {
      const int8_t yv = y[0];
      for (int c = 0; c < inner; ++c) o[c] = f(x[c], yv);
    } else if (sy == 1) {
      const int8_t xv = x[0];
      for (int c = 0; c < inner; ++c) o[c] = f(xv, y[c]);
    } else {
      const int8_t v = f(x[0], y[0]);
      for (int c = 0; c < inner; ++c) o[c] = v;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Element functions.

// R_i(v) = MultiplyByQuantizedMultiplierSmallerThanOneExp((v + off) << ls, m, s)
inline void BuildInputTable(int32_t* t, int32_t offset, int left_shift,
                            int32_t multiplier, int shift) {
  for (int v = -128; v <= 127; ++v) {
    const int32_t shifted = (offset + v) * (1 << left_shift);
    t[v + 128] = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
        shifted, multiplier, shift);
  }
}

// ADD (sign = +1) / SUB (sign = -1), reference AddFunc / SubElementwise.
struct AddSub {
  int32_t t1[256];
  int32_t t2[256];
  Requant rq;
  bool subtract;
  void Init(const tflite::ArithmeticParams& p, bool sub) {
    subtract = sub;
    BuildInputTable(t1, p.input1_offset, p.left_shift, p.input1_multiplier,
                    p.input1_shift);
    BuildInputTable(t2, p.input2_offset, p.left_shift, p.input2_multiplier,
                    p.input2_shift);
    // SmallerThanOneExp: shift <= 0, so Requant's left shift is 0.
    rq.Init(p.output_multiplier, p.output_shift, p.output_offset,
            p.quantized_activation_min, p.quantized_activation_max);
  }
  inline int8_t operator()(int8_t x, int8_t y) const {
    const int32_t a = t1[x + 128];
    const int32_t b = t2[y + 128];
    return rq.Apply(subtract ? a - b : a + b);
  }
};

// SQUARED_DIFFERENCE, reference squared_difference.cc SquaredDifference(int8).
struct SqDiff {
  int32_t t1[256];
  int32_t t2[256];
  Requant rq;
  void Init(const tflite::ArithmeticParams& p) {
    BuildInputTable(t1, p.input1_offset, p.left_shift, p.input1_multiplier,
                    p.input1_shift);
    BuildInputTable(t2, p.input2_offset, p.left_shift, p.input2_multiplier,
                    p.input2_shift);
    rq.Init(p.output_multiplier, p.output_shift, p.output_offset,
            p.quantized_activation_min, p.quantized_activation_max);
  }
  inline int8_t operator()(int8_t x, int8_t y) const {
    const int32_t d = t1[x + 128] - t2[y + 128];
    return rq.Apply(d * d);
  }
};

// MUL, reference MulElementwise / BroadcastMul4DSlow (int8).
struct Mul {
  int32_t o1, o2;
  Requant rq;
  void Init(const tflite::ArithmeticParams& p) {
    o1 = p.input1_offset;
    o2 = p.input2_offset;
    rq.Init(p.output_multiplier, p.output_shift, p.output_offset,
            p.quantized_activation_min, p.quantized_activation_max);
  }
  inline int8_t operator()(int8_t x, int8_t y) const {
    return rq.Apply((o1 + x) * (o2 + y));
  }
};

// The element functions hold 2 KB tables; keep one static instance per op type
// instead of putting them on the (small) stack. Not reentrant, which is fine
// for single-threaded TFLM.
// Must stay trivial (no constructors / default member initializers): this
// runtime does not run global constructors, and a trivial function-local
// static needs no guard variable.
static_assert(std::is_trivial<AddSub>::value, "AddSub must be trivial");
static_assert(std::is_trivial<SqDiff>::value, "SqDiff must be trivial");
inline AddSub& AddSubScratch() { static AddSub s; return s; }
inline SqDiff& SqDiffScratch() { static SqDiff s; return s; }

inline bool TryVector(const tflite::ArithmeticParams& p, bert_vector::Op operation,
                      const tflite::RuntimeShape& s1, const int8_t* d1,
                      const tflite::RuntimeShape& s2, const int8_t* d2,
                      const tflite::RuntimeShape& out_shape, int8_t* out) {
#if defined(__riscv)
  const Pattern p1 = Classify(s1, out_shape);
  const Pattern p2 = Classify(s2, out_shape);
  if (p1 == kUnsupported || p2 == kUnsupported || out_shape.DimensionsCount() == 0)
    return false;
  int cols = out_shape.Dims(out_shape.DimensionsCount() - 1);
  if (cols <= 0 || s1.FlatSize() <= 0 || s2.FlatSize() <= 0) return false;
  int rows = out_shape.FlatSize() / cols;
  // Full/scalar pairs have no row boundary. Let the AXI engine tile the flat
  // tensor directly instead of making a separate burst for each short row.
  if ((p1 == kFull || p1 == kScalar) && (p2 == kFull || p2 == kScalar) &&
      out_shape.FlatSize() <= 65535) {
    cols = out_shape.FlatSize();
    rows = 1;
  }
  Access a1, a2;
  a1.Init(d1, p1, cols);
  a2.Init(d2, p2, cols);
  return bert_vector::Try(operation, p, d1, s1.FlatSize(), d2, s2.FlatSize(),
                          out, rows, cols, a1.row_stride, a2.row_stride,
                          a1.col_stride != 0, a2.col_stride != 0);
#else
  (void)p; (void)operation; (void)s1; (void)d1; (void)s2; (void)d2;
  (void)out_shape; (void)out;
  return false;
#endif
}

inline bool TryAddSub(const tflite::ArithmeticParams& p, bool sub,
                      const tflite::RuntimeShape& s1, const int8_t* d1,
                      const tflite::RuntimeShape& s2, const int8_t* d2,
                      const tflite::RuntimeShape& so, int8_t* out) {
  if (Disabled()) return false;
  // SmallerThanOneExp requires a non-positive output shift.
  if (p.output_shift > 0) return false;
  if (Classify(s1, so) == kUnsupported || Classify(s2, so) == kUnsupported)
    return false;
  if (TryVector(p, sub ? bert_vector::kSub : bert_vector::kAdd, s1, d1, s2, d2, so, out))
    return true;
  AddSub& f = AddSubScratch();
  f.Init(p, sub);
  const bool ok = Run(s1, d1, s2, d2, so, out, f);
  Hits()[0] += ok;
  return ok;
}

inline bool TrySqDiff(const tflite::ArithmeticParams& p,
                      const tflite::RuntimeShape& s1, const int8_t* d1,
                      const tflite::RuntimeShape& s2, const int8_t* d2,
                      const tflite::RuntimeShape& so, int8_t* out) {
  if (Disabled()) return false;
  if (p.output_shift > 0) return false;
  if (Classify(s1, so) == kUnsupported || Classify(s2, so) == kUnsupported)
    return false;
  if (TryVector(p, bert_vector::kSquaredDifference, s1, d1, s2, d2, so, out))
    return true;
  SqDiff& f = SqDiffScratch();
  f.Init(p);
  const bool ok = Run(s1, d1, s2, d2, so, out, f);
  Hits()[2] += ok;
  return ok;
}

inline bool TryMul(const tflite::ArithmeticParams& p,
                   const tflite::RuntimeShape& s1, const int8_t* d1,
                   const tflite::RuntimeShape& s2, const int8_t* d2,
                   const tflite::RuntimeShape& so, int8_t* out) {
  if (Disabled()) return false;
  if (TryVector(p, bert_vector::kMul, s1, d1, s2, d2, so, out)) return true;
  Mul f;
  f.Init(p);
  const bool ok = Run(s1, d1, s2, d2, so, out, f);
  Hits()[1] += ok;
  return ok;
}

// ---------------------------------------------------------------------------
// MEAN over the last axis only, int8. Sums each row in int32 (exact, order
// independent), then applies the reference QuantizedMeanOrSum finalization
// expression unchanged. Returns false for any other axis configuration.
inline bool TryMeanLastAxis(const int8_t* in, const int* in_dims, int in_n,
                            const int* axis, int num_axis, int8_t* out,
                            int32_t input_zero_point, float input_scale,
                            int32_t output_zero_point, float output_scale) {
  if (Disabled()) return false;
  if (in_n < 1 || num_axis != 1) return false;
  int a = axis[0];
  if (a < 0) a += in_n;
  if (a != in_n - 1) return false;
  const int inner = in_dims[in_n - 1];
  if (inner <= 0) return false;
  int outer = 1;
  for (int i = 0; i < in_n - 1; ++i) {
    if (in_dims[i] <= 0) return false;
    outer *= in_dims[i];
  }
  const size_t num_elements_in_axis = static_cast<size_t>(inner);
  const float scale = input_scale / output_scale;
  const float bias = -input_zero_point * scale;
  for (int r = 0; r < outer; ++r) {
    const int8_t* p = in + r * inner;
    int32_t sum = 0;
    for (int c = 0; c < inner; ++c) sum += p[c];
    // Same expression as reference_ops::QuantizedMeanOrSum (compute_sum=false).
    float float_mean = static_cast<float>(sum) /
                       static_cast<float>(num_elements_in_axis);
    float result = tflite::TfLiteMin(
        tflite::TfLiteRound(float_mean * scale + bias) + output_zero_point,
        static_cast<float>(127));
    result = tflite::TfLiteMax(result, static_cast<float>(-128));
    out[r] = static_cast<int8_t>(result);
  }
  ++Hits()[3];
  return true;
}

}  // namespace aaml_ew

#endif  // TENSORFLOW_LITE_MICRO_KERNELS_AAML_EW_H_
