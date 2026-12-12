// rtl-loop P2 for O1 (elementwise fast paths), x86 only.
//
//   ./build-gemm-emulate/main --ew-dump FILE
//       One Invoke of public_test_1; writes the Prepare-time parameters of
//       every int8 ADD/SUB/MUL/SQUARED_DIFFERENCE/MEAN node to FILE, for the
//       standalone exhaustive checker (tools/ew_exhaustive.cc).
//   ./build-gemm-emulate/main --ew-ab N
//       For the five public samples and then deterministic token reversals:
//       Invoke with the fast paths disabled
//       (TFLM reference kernels) and enabled, and compare the output bytes of
//       every node. Prints mismatching nodes and a final PASS/FAIL line.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>

#include "gemm.h"
#include "model_data.h"
#include "model_io.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/micro/aaml_op_profile.h"
#include "tensorflow/lite/micro/kernels/aaml_ew.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/fully_connected.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/kernels/sub.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"

namespace {

alignas(16) uint8_t ew_arena[8 * 1024 * 1024];

// Same layout as the OpData in squared_difference.cc (anonymous namespace).
struct SqDiffOpData {
  bool requires_broadcast;
  tflite::ArithmeticParams arithmetic_params;
};

FILE* g_dump = nullptr;

void print_params(const char* op, int node, const tflite::ArithmeticParams& p) {
  fprintf(g_dump,
          "%s %d i1off %d i2off %d ooff %d omul %d oshift %d i1mul %d i1shift "
          "%d i2mul %d i2shift %d ls %d amin %d amax %d\n",
          op, node, (int)p.input1_offset, (int)p.input2_offset,
          (int)p.output_offset, (int)p.output_multiplier, p.output_shift,
          (int)p.input1_multiplier, p.input1_shift, (int)p.input2_multiplier,
          p.input2_shift, p.left_shift, (int)p.quantized_activation_min,
          (int)p.quantized_activation_max);
}

template <typename D>
tflite::ArithmeticParams add_like(const D& d) {
  tflite::ArithmeticParams p = {};
  p.left_shift = d.left_shift;
  p.input1_offset = d.input1_offset;
  p.input1_multiplier = d.input1_multiplier;
  p.input1_shift = d.input1_shift;
  p.input2_offset = d.input2_offset;
  p.input2_multiplier = d.input2_multiplier;
  p.input2_shift = d.input2_shift;
  p.output_offset = d.output_offset;
  p.output_multiplier = d.output_multiplier;
  p.output_shift = d.output_shift;
  tflite::SetActivationParams(d.output_activation_min, d.output_activation_max,
                              &p);
  return p;
}

void dump_hook(int node, int code, void* node_ptr, void* out_ptr) {
  const TfLiteNode* n = static_cast<const TfLiteNode*>(node_ptr);
  const TfLiteEvalTensor* o = static_cast<const TfLiteEvalTensor*>(out_ptr);
  if (o->type != kTfLiteInt8) return;
  switch (code) {
    case tflite::BuiltinOperator_FULLY_CONNECTED: {
      // O2-B: per-tensor requant parameters of every int8 FC.
      const tflite::OpDataFullyConnected& d =
          *static_cast<const tflite::OpDataFullyConnected*>(n->user_data);
      fprintf(g_dump,
              "FC node %d out_elems %d mult %d shift %d in_zp %d filt_zp %d "
              "out_zp %d act %d %d\n",
              node, (int)(o->dims->size ? o->dims->data[o->dims->size - 1] : 0),
              (int)d.output_multiplier, d.output_shift,
              (int)d.input_zero_point, (int)d.filter_zero_point,
              (int)d.output_zero_point, (int)d.output_activation_min,
              (int)d.output_activation_max);
      break;
    }
    case tflite::BuiltinOperator_ADD:
      print_params("ADD", node,
                   add_like(*static_cast<const tflite::OpDataAdd*>(n->user_data)));
      break;
    case tflite::BuiltinOperator_SUB:
      print_params("SUB", node,
                   add_like(*static_cast<const tflite::OpDataSub*>(n->user_data)));
      break;
    case tflite::BuiltinOperator_MUL: {
      const tflite::OpDataMul* d =
          static_cast<const tflite::OpDataMul*>(n->user_data);
      tflite::ArithmeticParams p = {};
      p.quantized_activation_min = d->output_activation_min;
      p.quantized_activation_max = d->output_activation_max;
      p.input1_offset = -d->input1_zero_point;
      p.input2_offset = -d->input2_zero_point;
      p.output_offset = d->output_zero_point;
      p.output_multiplier = d->output_multiplier;
      p.output_shift = d->output_shift;
      print_params("MUL", node, p);
      break;
    }
    case tflite::BuiltinOperator_SQUARED_DIFFERENCE:
      print_params("SQDIFF", node,
                   static_cast<const SqDiffOpData*>(n->user_data)
                       ->arithmetic_params);
      break;
    case tflite::BuiltinOperator_MEAN: {
      const tflite::OpDataReduce* d =
          static_cast<const tflite::OpDataReduce*>(n->user_data);
      fprintf(g_dump, "MEAN %d izp %d iscale %a ozp %d oscale %a\n", node,
              d->input_zp, (double)d->input_scale, d->output_zp,
              (double)d->output_scale);
      break;
    }
    default:
      break;
  }
}

// ---- per-node A/B ----
constexpr int kMaxNodes = 512;
struct NodeOut {
  uint64_t hash;
  uint32_t bytes;
  int code;
  bool seen;
};
NodeOut g_ref[kMaxNodes], g_fast[kMaxNodes];
NodeOut* g_cur = nullptr;

uint64_t fnv1a(const uint8_t* p, size_t n) {
  uint64_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

void ab_hook(int node, int code, void* node_ptr, void* out_ptr) {
  (void)node_ptr;
  if (node < 0 || node >= kMaxNodes) return;
  const TfLiteEvalTensor* o = static_cast<const TfLiteEvalTensor*>(out_ptr);
  size_t elems = 1;
  for (int d = 0; d < o->dims->size; ++d) elems *= o->dims->data[d];
  size_t bytes = elems;
  if (o->type == kTfLiteInt32 || o->type == kTfLiteFloat32) bytes = elems * 4;
  if (o->type == kTfLiteInt16) bytes = elems * 2;
  g_cur[node].hash = fnv1a(static_cast<const uint8_t*>(o->data.data), bytes);
  g_cur[node].bytes = (uint32_t)bytes;
  g_cur[node].code = code;
  g_cur[node].seen = true;
}

bool run_once(int sample, bool disable_fast, float* out2) {
  const tflite::Model* model = tflite::GetModel(g_model);
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  tflite::MicroInterpreter interpreter(model, resolver, ew_arena,
                                       sizeof(ew_arena));
  if (interpreter.AllocateTensors() != kTfLiteOk) return false;
  const size_t public_count = model_io_sample_count();
  for (int input_index = 0; input_index < 2; ++input_index) {
    TfLiteTensor* input = interpreter.input(input_index);
    model_io_prepare_input(input, sample % public_count);
    if (static_cast<size_t>(sample) >= public_count &&
        input->type == kTfLiteInt32 && input->bytes == 125 * sizeof(int32_t)) {
      bool is_mask = true;
      for (int i = 0; i < 125; ++i)
        if (input->data.i32[i] != 0 && input->data.i32[i] != 1) is_mask = false;
      if (!is_mask) {
        for (int i = 0; i < 62; ++i)
          std::swap(input->data.i32[i], input->data.i32[124 - i]);
      }
    }
  }
  aaml_ew::Disabled() = disable_fast;
  // The reference run also turns off every GEMM path (DotRows and the FC
  // block mode), so with GEMM_EMULATE=1 the A/B covers FC/BMM as well.
  aaml_gemm::control().disabled = disable_fast;
  g_aaml_op_profile.after_node = g_cur ? ab_hook : dump_hook;
  const TfLiteStatus st = interpreter.Invoke();
  g_aaml_op_profile.after_node = nullptr;
  aaml_ew::Disabled() = false;
  aaml_gemm::control().disabled = 0;
  if (st != kTfLiteOk) return false;
  if (out2) {
    const TfLiteTensor* o = interpreter.output(0);
    out2[0] = o->data.f[0];
    out2[1] = o->data.f[1];
  }
  return true;
}

}  // namespace

int ew_dump(const char* path) {
  g_dump = fopen(path, "w");
  if (!g_dump) {
    printf("cannot open %s\n", path);
    return 2;
  }
  g_cur = nullptr;
  const bool ok = run_once(1, /*disable_fast=*/true, nullptr);
  fclose(g_dump);
  g_dump = nullptr;
  printf("ew-dump: invoke %s, written %s\n", ok ? "ok" : "FAILED", path);
  return ok ? 0 : 2;
}

int ew_ab(int samples) {
  int bad_nodes_total = 0, bad_outputs = 0, compared_total = 0;
  for (int s = 0; s < samples; ++s) {
    float ref_out[2] = {0, 0}, fast_out[2] = {0, 0};
    memset(g_ref, 0, sizeof(g_ref));
    memset(g_fast, 0, sizeof(g_fast));
    g_cur = g_ref;
    const bool ok_ref = run_once(s, /*disable_fast=*/true, ref_out);
    g_cur = g_fast;
    memset(aaml_ew::Hits(), 0, 5 * sizeof(uint32_t));
    aaml_ew::GetState().pair_lut_hits = 0;
    aaml_ew::GetState().mul_pair_lut_hits = 0;
    aaml_ew::GetState().sqdiff_pair_lut_hits = 0;
    aaml_ew::GetState().sub_pair_lut_hits = 0;
    aaml_gemm::control().block_calls = 0;
    aaml_gemm::control().requant_calls = 0;
    aaml_gemm::control().bmm_block_calls = 0;
    const bool ok_fast = run_once(s, /*disable_fast=*/false, fast_out);
    const uint32_t* h = aaml_ew::Hits();
    printf("sample %d fast-path hits: add/sub %u (of which LUT counted below), mul %u, sqdiff %u, mean %u, single-value LUT %u\n",
           s, h[0], h[1], h[2], h[3], h[4]);
    printf("sample %d pair-LUT ADD nodes: %u\n", s,
           aaml_ew::GetState().pair_lut_hits);
    printf("sample %d pair-LUT MUL nodes: %u\n", s,
           aaml_ew::GetState().mul_pair_lut_hits);
    printf("sample %d pair-LUT SQDIFF nodes: %u\n", s,
           aaml_ew::GetState().sqdiff_pair_lut_hits);
    printf("sample %d pair-LUT SUB nodes: %u\n", s,
           aaml_ew::GetState().sub_pair_lut_hits);
    printf("sample %d FC block commands: %u (CPU requant), %u (NPU requant)\n",
           s, aaml_gemm::control().block_calls,
           aaml_gemm::control().requant_calls);
    printf("sample %d BMM block commands: %u\n", s,
           aaml_gemm::control().bmm_block_calls);
    g_cur = nullptr;
    if (!ok_ref || !ok_fast) {
      printf("sample %d: invoke failed (ref %d fast %d)\n", s, ok_ref, ok_fast);
      return 2;
    }
    int bad = 0, compared = 0;
    for (int n = 0; n < kMaxNodes; ++n) {
      if (g_ref[n].seen != g_fast[n].seen) {
        printf("sample %d node %d: invoked in only one run\n", s, n);
        ++bad;
        continue;
      }
      if (!g_ref[n].seen) continue;
      ++compared;
      if (g_ref[n].hash != g_fast[n].hash || g_ref[n].bytes != g_fast[n].bytes) {
        printf("sample %d node %d (op %d): output differs\n", s, n,
               g_ref[n].code);
        ++bad;
      }
    }
    const bool same_out = memcmp(ref_out, fast_out, sizeof(ref_out)) == 0;
    printf("sample %d: %d nodes compared, %d differ, logits ref %08x %08x fast %08x %08x %s\n",
           s, compared, bad, *reinterpret_cast<uint32_t*>(&ref_out[0]),
           *reinterpret_cast<uint32_t*>(&ref_out[1]),
           *reinterpret_cast<uint32_t*>(&fast_out[0]),
           *reinterpret_cast<uint32_t*>(&fast_out[1]),
           same_out ? "same" : "DIFFERENT");
    bad_nodes_total += bad;
    compared_total += compared;
    if (!same_out) ++bad_outputs;
  }
  printf("ew-ab: %d samples, %d node outputs compared, %d differ, %d logits differ: %s\n",
         samples, compared_total, bad_nodes_total, bad_outputs,
         (bad_nodes_total == 0 && bad_outputs == 0) ? "PASS" : "FAIL");
  return (bad_nodes_total == 0 && bad_outputs == 0) ? 0 : 1;
}
