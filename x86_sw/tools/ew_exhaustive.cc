// rtl-loop P2 verifier for O1: aaml_ew fast paths vs. TFLM reference kernels.
//
// Input: the parameter dump of every int8 ADD/SUB/MUL/SQUARED_DIFFERENCE/MEAN
// node (x86_sw: ./build-gemm-emulate/main --ew-dump FILE).
// For every binary node:
//   E1 all 65,536 (x, y) pairs, flat shapes (arithmetic path)
//   E2 all 256 x 256 (operand, scalar) pairs, scalar on either side (LUT path)
//   B  10 broadcast layouts used by BERT (and variants) with seeded random data,
//      against the reference Broadcast*4DSlow kernels.
// For every MEAN node: seeded random rows plus extreme rows, two shapes.
// Reference functions are the TFLM ones, except SquaredDifference(int8), which
// lives in an anonymous namespace in squared_difference.cc and is transcribed
// below verbatim.
//
// Build/run: see tools/run_ew_verify.sh. Exit code 0 only if every compare
// passes. Mutation runs (same script) must fail.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <math.h>

#include <algorithm>
#include <vector>

#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/add.h"
#include "tensorflow/lite/kernels/internal/reference/binary_function.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/reduce.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"
#include "tensorflow/lite/micro/kernels/aaml_ew.h"

using tflite::ArithmeticParams;
using tflite::RuntimeShape;

namespace {

// Transcribed from tflite-micro squared_difference.cc (int8 overload).
int8_t RefSqDiff(int8_t x, int8_t y, const ArithmeticParams& params) {
  using tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp;
  const int32_t input1_val = params.input1_offset + x;
  const int32_t input2_val = params.input2_offset + y;
  const int32_t shifted_input1_val = input1_val * (1 << params.left_shift);
  const int32_t shifted_input2_val = input2_val * (1 << params.left_shift);
  const int32_t scaled_input1_val =
      MultiplyByQuantizedMultiplierSmallerThanOneExp(
          shifted_input1_val, params.input1_multiplier, params.input1_shift);
  const int32_t scaled_input2_val =
      MultiplyByQuantizedMultiplierSmallerThanOneExp(
          shifted_input2_val, params.input2_multiplier, params.input2_shift);
  const int32_t raw_diff = scaled_input1_val - scaled_input2_val;
  const int32_t squared_raw_diff = raw_diff * raw_diff;
  const int32_t raw_output =
      MultiplyByQuantizedMultiplierSmallerThanOneExp(
          squared_raw_diff, params.output_multiplier, params.output_shift) +
      params.output_offset;
  const int32_t clamped_output =
      std::min(params.quantized_activation_max,
               std::max(params.quantized_activation_min, raw_output));
  return static_cast<int8_t>(clamped_output);
}

enum Op { kAdd, kSub, kMul, kSq };
const char* kOpName[] = {"ADD", "SUB", "MUL", "SQDIFF"};

void Reference(Op op, const ArithmeticParams& p0, const RuntimeShape& s1,
               const int8_t* d1, const RuntimeShape& s2, const int8_t* d2,
               const RuntimeShape& so, int8_t* out) {
  ArithmeticParams p = p0;
  bool bc = s1.DimensionsCount() != s2.DimensionsCount();
  for (int i = 0; !bc && i < s1.DimensionsCount(); ++i)
    bc = s1.Dims(i) != s2.Dims(i);  // same rule as HaveSameShapes
  switch (op) {
    case kAdd:
      if (bc) tflite::reference_integer_ops::BroadcastAdd4DSlow(p, s1, d1, s2, d2, so, out);
      else tflite::reference_integer_ops::Add(p, s1, d1, s2, d2, so, out);
      break;
    case kSub:
      if (bc) tflite::reference_ops::BroadcastQuantSubSlow(p, s1, d1, s2, d2, so, out);
      else tflite::reference_ops::Sub(p, s1, d1, s2, d2, so, out);
      break;
    case kMul:
      if (bc) tflite::reference_integer_ops::BroadcastMul4DSlow(p, s1, d1, s2, d2, so, out);
      else tflite::reference_integer_ops::Mul(p, s1, d1, s2, d2, so, out);
      break;
    case kSq:
      if (bc) {
        tflite::reference_integer_ops::BroadcastBinaryFunction4DSlow(
            p, s1, d1, s2, d2, so, out,
            tflite::reference_integer_ops::CheckArithmeticParams, RefSqDiff);
      } else {
        tflite::reference_integer_ops::ElementWise(
            so.FlatSize(), p, d1, d2, out,
            tflite::reference_integer_ops::CheckArithmeticParams, RefSqDiff);
      }
      break;
  }
}

bool Fast(Op op, const ArithmeticParams& p, const RuntimeShape& s1,
          const int8_t* d1, const RuntimeShape& s2, const int8_t* d2,
          const RuntimeShape& so, int8_t* out) {
  switch (op) {
    case kAdd: return aaml_ew::TryAddSub(p, false, s1, d1, s2, d2, so, out);
    case kSub: return aaml_ew::TryAddSub(p, true, s1, d1, s2, d2, so, out);
    case kMul: return aaml_ew::TryMul(p, s1, d1, s2, d2, so, out);
    case kSq: return aaml_ew::TrySqDiff(p, s1, d1, s2, d2, so, out);
  }
  return false;
}

uint32_t g_rng = 12345;
uint32_t Rand() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 17;
  g_rng ^= g_rng << 5;
  return g_rng;
}

long g_checks = 0, g_fail = 0, g_fallback = 0;

// Returns number of differing bytes.
long Compare(Op op, const ArithmeticParams& p, const RuntimeShape& s1,
             const int8_t* d1, const RuntimeShape& s2, const int8_t* d2,
             const RuntimeShape& so, int node, const char* what,
             bool expect_decline = false) {
  const int n = so.FlatSize();
  std::vector<int8_t> r(n), f(n, 0x5a);
  if (expect_decline) {
    // Unsupported layout: the fast path must decline and write nothing.
    ++g_checks;
    if (Fast(op, p, s1, d1, s2, d2, so, f.data())) {
      ++g_fail;
      printf("  FAIL node %d %s %s: fast path accepted an unsupported layout\n",
             node, kOpName[op], what);
    }
    return 0;
  }
  Reference(op, p, s1, d1, s2, d2, so, r.data());
  if (!Fast(op, p, s1, d1, s2, d2, so, f.data())) {
    ++g_fallback;
    printf("  node %d %s %s: fast path declined (fallback)\n", node, kOpName[op], what);
    return 0;
  }
  long diff = 0;
  int first = -1;
  for (int i = 0; i < n; ++i)
    if (r[i] != f[i]) {
      if (first < 0) first = i;
      ++diff;
    }
  ++g_checks;
  if (diff) {
    ++g_fail;
    printf("  FAIL node %d %s %s: %ld/%d differ, first at %d ref %d fast %d\n", node,
           kOpName[op], what, diff, n, first, r[first], f[first]);
  }
  return diff;
}

RuntimeShape Shape(std::initializer_list<int32_t> d) {
  std::vector<int32_t> v(d);
  return RuntimeShape(static_cast<int>(v.size()), v.data());
}

void Fill(std::vector<int8_t>& v, bool all_equal) {
  const int8_t k = static_cast<int8_t>(Rand());
  for (auto& x : v) x = all_equal ? k : static_cast<int8_t>(Rand());
}

void CheckBinary(Op op, const ArithmeticParams& p, int node) {
  // E1: all pairs, flat.
  {
    std::vector<int8_t> x(65536), y(65536);
    for (int i = 0; i < 65536; ++i) {
      x[i] = static_cast<int8_t>((i >> 8) - 128);
      y[i] = static_cast<int8_t>((i & 255) - 128);
    }
    const RuntimeShape s = Shape({65536});
    Compare(op, p, s, x.data(), s, y.data(), s, node, "E1 all-pairs flat");
  }
  // E2: all pairs with a scalar operand on either side (LUT path).
  {
    std::vector<int8_t> v(256);
    for (int i = 0; i < 256; ++i) v[i] = static_cast<int8_t>(i - 128);
    const RuntimeShape sv = Shape({256});
    const RuntimeShape s1 = Shape({1});
    for (int k = -128; k <= 127; ++k) {
      const int8_t kk = static_cast<int8_t>(k);
      Compare(op, p, sv, v.data(), s1, &kk, sv, node, "E2 scalar rhs");
      Compare(op, p, s1, &kk, sv, v.data(), sv, node, "E2 scalar lhs");
    }
  }
  // B: broadcast layouts.
  struct Case {
    const char* name;
    RuntimeShape a, b, o;
    bool a_eq, b_eq;
  };
  const Case cases[] = {
      {"B1 [1,125,512]+[512]", Shape({1, 125, 512}), Shape({512}), Shape({1, 125, 512}), false, false},
      {"B2 [512]+[1,125,512]", Shape({512}), Shape({1, 125, 512}), Shape({1, 125, 512}), false, false},
      {"B3 [1,125,512]+[1,125,1]", Shape({1, 125, 512}), Shape({1, 125, 1}), Shape({1, 125, 512}), false, false},
      {"B4 [1,125,1]+[512]", Shape({1, 125, 1}), Shape({512}), Shape({1, 125, 512}), false, false},
      {"B5 [1,8,125,125]+[1,1,1,125]", Shape({1, 8, 125, 125}), Shape({1, 1, 1, 125}), Shape({1, 8, 125, 125}), false, false},
      {"B6 [1,8,125,125]+[]", Shape({1, 8, 125, 125}), Shape({}), Shape({1, 8, 125, 125}), false, false},
      {"B7 [125,512]+[1,125,512]", Shape({125, 512}), Shape({1, 125, 512}), Shape({1, 125, 512}), false, false},
      {"B8 B5 with equal mask", Shape({1, 8, 125, 125}), Shape({1, 1, 1, 125}), Shape({1, 8, 125, 125}), false, true},
      {"B9 B3 with equal rows", Shape({1, 125, 512}), Shape({1, 125, 1}), Shape({1, 125, 512}), false, true},
      {"B10 [1,125,1]+[1,125,512]", Shape({1, 125, 1}), Shape({1, 125, 512}), Shape({1, 125, 512}), false, false},
      {"B11 [512]+[1,125,1] outer", Shape({512}), Shape({1, 125, 1}), Shape({1, 125, 512}), false, false},
      {"B12 [7]+[1] rank1", Shape({7}), Shape({1}), Shape({7}), false, false},
      {"B13 [1,1]+[1,1]", Shape({1, 1}), Shape({1, 1}), Shape({1, 1}), false, false},
      {"B14 [1,125,1] eq + [1,125,512]", Shape({1, 125, 1}), Shape({1, 125, 512}), Shape({1, 125, 512}), true, false},
      {"B15 [3,1]+[3,5]", Shape({3, 1}), Shape({3, 5}), Shape({3, 5}), false, false},
  };
  for (const Case& c : cases) {
    std::vector<int8_t> a(c.a.FlatSize()), b(c.b.FlatSize());
    Fill(a, c.a_eq);
    Fill(b, c.b_eq);
    Compare(op, p, c.a, a.data(), c.b, b.data(), c.o, node, c.name);
  }
  // Unsupported layouts must fall back.
  {
    std::vector<int8_t> a(2 * 4), b(2 * 3 * 4);
    Fill(a, false);
    Fill(b, false);
    Compare(op, p, Shape({2, 1, 4}), a.data(), Shape({2, 3, 4}), b.data(),
            Shape({2, 3, 4}), node, "U1 middle-dim broadcast", true);
    std::vector<int8_t> c(3), d(3 * 4);
    Fill(c, false);
    Fill(d, false);
    Compare(op, p, Shape({3, 1, 1}), c.data(), Shape({1, 3, 4}), d.data(),
            Shape({3, 3, 4}), node, "U2 both-sides broadcast", true);
  }
}

void CheckMean(int node, int izp, float iscale, int ozp, float oscale) {
  struct Case {
    std::vector<int> in_dims, out_dims;
    int axis;
  };
  const Case cases[] = {{{1, 125, 512}, {1, 125, 1}, 2},
                        {{1, 125, 512}, {1, 125, 1}, -1},
                        {{1, 1, 512}, {1, 1, 1}, 2},
                        {{1, 125, 1}, {1, 125, 1}, 2},
                        {{7}, {1}, 0}};
  {
    // Non-last axis must fall back.
    std::vector<int8_t> in(125 * 512), out(512);
    const int dims[3] = {1, 125, 512};
    const int ax = 1;
    ++g_checks;
    if (aaml_ew::TryMeanLastAxis(in.data(), dims, 3, &ax, 1, out.data(), izp,
                                 iscale, ozp, oscale)) {
      ++g_fail;
      printf("  FAIL node %d MEAN: accepted a non-last axis\n", node);
    }
  }
  for (const Case& c : cases) {
    const int inner = c.in_dims.back();
    int outer = 1;
    for (size_t i = 0; i + 1 < c.in_dims.size(); ++i) outer *= c.in_dims[i];
    for (int trial = 0; trial < 6; ++trial) {
      std::vector<int8_t> in(outer * inner);
      for (int r = 0; r < outer; ++r) {
        for (int i = 0; i < inner; ++i) {
          int8_t v;
          switch ((trial + r) % 6) {
            case 0: v = -128; break;
            case 1: v = 127; break;
            case 2: v = (i & 1) ? 127 : -128; break;
            case 3: v = static_cast<int8_t>(Rand() & 7) - 4; break;
            default: v = static_cast<int8_t>(Rand()); break;
          }
          in[r * inner + i] = v;
        }
      }
      std::vector<int8_t> ref(outer), fast(outer, 0x5a);
      std::vector<int32_t> temp_sum(outer);
      int temp_index[8], resolved_axis[8];
      const int axis = c.axis;
      tflite::reference_ops::QuantizedMeanOrSum<int8_t, int32_t>(
          in.data(), izp, iscale, c.in_dims.data(), (int)c.in_dims.size(),
          ref.data(), ozp, oscale, c.out_dims.data(), (int)c.out_dims.size(),
          &axis, 1, true, temp_index, resolved_axis, temp_sum.data(), false);
      if (!aaml_ew::TryMeanLastAxis(in.data(), c.in_dims.data(),
                                    (int)c.in_dims.size(), &axis, 1,
                                    fast.data(), izp, iscale, ozp, oscale)) {
        ++g_fallback;
        printf("  node %d MEAN: fast path declined\n", node);
        continue;
      }
      ++g_checks;
      int diff = 0;
      for (int r = 0; r < outer; ++r) diff += ref[r] != fast[r];
      if (diff) {
        ++g_fail;
        printf("  FAIL node %d MEAN axis %d trial %d: %d/%d rows differ\n", node,
               c.axis, trial, diff, outer);
      }
    }
  }
}

// Synthetic parameter sweep: random scales / zero points / activation ranges,
// turned into kernel parameters with the same formulas as the TFLM Prepare
// functions (add_common.cc, sub_common.cc, mul_common.cc,
// squared_difference.cc, reduce_common.cc).
double RandScale() {
  // log-uniform in [2^-12, 2^4]
  const double e = -12.0 + 16.0 * (Rand() % 100000) / 100000.0;
  return pow(2.0, e);
}
int RandZp() {
  switch (Rand() % 4) {
    case 0: return -128;
    case 1: return 127;
    default: return static_cast<int>(Rand() % 256) - 128;
  }
}
void RandAct(int ozp, double oscale, ArithmeticParams* p) {
  p->quantized_activation_min = -128;
  p->quantized_activation_max = 127;
  if (Rand() % 3 == 0) p->quantized_activation_min = std::max(-128, ozp);  // ReLU
  if (Rand() % 4 == 0) {
    const long hi = ozp + lround(6.0 / oscale);  // ReLU6
    p->quantized_activation_max = static_cast<int>(std::min(127L, hi));
  }
  if (p->quantized_activation_max < p->quantized_activation_min)
    p->quantized_activation_max = p->quantized_activation_min;
}

int RandomSweep(int iters) {
  for (int it = 0; it < iters; ++it) {
    const Op op = static_cast<Op>(Rand() % 4);
    const double s1 = RandScale(), s2 = RandScale();
    double so = RandScale();
    const int z1 = RandZp(), z2 = RandZp(), zo = RandZp();
    ArithmeticParams p = {};
    p.input1_offset = -z1;
    p.input2_offset = -z2;
    p.output_offset = zo;
    if (op == kAdd || op == kSub) {
      p.left_shift = 20;
      const double twice = 2.0 * std::max(s1, s2);
      // Keep the output multiplier < 1 as the TFLM Prepare requires.
      while (twice / ((1 << p.left_shift) * so) >= 1.0) so *= 2.0;
      tflite::QuantizeMultiplierSmallerThanOneExp(s1 / twice, &p.input1_multiplier, &p.input1_shift);
      tflite::QuantizeMultiplierSmallerThanOneExp(s2 / twice, &p.input2_multiplier, &p.input2_shift);
      tflite::QuantizeMultiplierSmallerThanOneExp(twice / ((1 << p.left_shift) * so),
                                                  &p.output_multiplier, &p.output_shift);
    } else if (op == kSq) {
      p.left_shift = 7;
      const double twice = 2.0 * std::max(s1, s2);
      double real_out = (twice * twice) / ((1 << (p.left_shift * 2)) * so);
      while (real_out >= 1.0) { so *= 2.0; real_out /= 2.0; }
      tflite::QuantizeMultiplierSmallerThanOneExp(s1 / twice, &p.input1_multiplier, &p.input1_shift);
      tflite::QuantizeMultiplierSmallerThanOneExp(s2 / twice, &p.input2_multiplier, &p.input2_shift);
      tflite::QuantizeMultiplierSmallerThanOneExp(real_out, &p.output_multiplier, &p.output_shift);
    } else {  // MUL, real multiplier may exceed 1 (positive shift)
      tflite::QuantizeMultiplier(s1 * s2 / so, &p.output_multiplier, &p.output_shift);
      if (p.output_shift > 30) continue;
    }
    RandAct(zo, so, &p);
    CheckBinary(op, p, -1000 - it);
  }
  int nm = 0;
  for (int it = 0; it < iters / 4; ++it) {
    CheckMean(-2000 - it, RandZp(), (float)RandScale(), RandZp(), (float)RandScale());
    ++nm;
  }
  return nm;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && strcmp(argv[1], "--random") == 0) {
    const int iters = atoi(argv[2]);
    const int nm = RandomSweep(iters);
    printf("ew_exhaustive --random: %d binary param sets, %d MEAN param sets, %ld compares, %ld fallbacks, %ld FAIL -> %s\n",
           iters, nm, g_checks, g_fallback, g_fail,
           (g_fail == 0 && g_fallback == 0) ? "PASS" : "FAIL");
    return (g_fail == 0 && g_fallback == 0) ? 0 : 1;
  }
  if (argc != 2) {
    fprintf(stderr, "usage: %s ew_params.txt\n", argv[0]);
    return 2;
  }
  FILE* f = fopen(argv[1], "r");
  if (!f) {
    perror(argv[1]);
    return 2;
  }
  char line[512];
  int nodes = 0;
  int count[5] = {0};
  while (fgets(line, sizeof(line), f)) {
    char op[16];
    int node;
    if (sscanf(line, "%15s %d", op, &node) != 2) continue;
    if (strcmp(op, "MEAN") == 0) {
      int izp, ozp;
      double iscale, oscale;
      if (sscanf(line, "%*s %*d izp %d iscale %la ozp %d oscale %la", &izp,
                 &iscale, &ozp, &oscale) != 4) {
        printf("parse error: %s", line);
        return 2;
      }
      CheckMean(node, izp, (float)iscale, ozp, (float)oscale);
      ++count[4];
      ++nodes;
      continue;
    }
    ArithmeticParams p = {};
    int v[12];
    if (sscanf(line,
               "%*s %*d i1off %d i2off %d ooff %d omul %d oshift %d i1mul %d "
               "i1shift %d i2mul %d i2shift %d ls %d amin %d amax %d",
               &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8],
               &v[9], &v[10], &v[11]) != 12) {
      printf("parse error: %s", line);
      return 2;
    }
    p.input1_offset = v[0];
    p.input2_offset = v[1];
    p.output_offset = v[2];
    p.output_multiplier = v[3];
    p.output_shift = v[4];
    p.input1_multiplier = v[5];
    p.input1_shift = v[6];
    p.input2_multiplier = v[7];
    p.input2_shift = v[8];
    p.left_shift = v[9];
    p.quantized_activation_min = v[10];
    p.quantized_activation_max = v[11];
    Op o;
    if (!strcmp(op, "ADD")) o = kAdd;
    else if (!strcmp(op, "SUB")) o = kSub;
    else if (!strcmp(op, "MUL")) o = kMul;
    else if (!strcmp(op, "SQDIFF")) o = kSq;
    else continue;
    CheckBinary(o, p, node);
    ++count[o];
    ++nodes;
  }
  fclose(f);
  printf("ew_exhaustive: %d nodes (ADD %d SUB %d MUL %d SQDIFF %d MEAN %d), %ld compares, %ld fallbacks, %ld FAIL -> %s\n",
         nodes, count[0], count[1], count[2], count[3], count[4], g_checks,
         g_fallback, g_fail, (g_fail == 0 && g_fallback == 0) ? "PASS" : "FAIL");
  return (g_fail == 0 && g_fallback == 0) ? 0 : 1;
}
