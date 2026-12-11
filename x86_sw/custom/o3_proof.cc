// rtl-loop P1 proof for O3 (padded-row skip), x86 only.
// Run: ./build-gemm-emulate/main --o3-proof
//
// Claim: in every attention layer, for ANY int8 attention score, a masked
// column's softmax input is strictly below (row max + diff_min), so the
// reference int8 softmax assigns it exp = 0 exactly (it contributes nothing to
// the row sum and outputs the zero point). Then restricting attention to the
// L valid key columns is bit-exact.
//
// Method: run one Invoke with a mixed mask (public_test_1, L=2) and capture,
// through the after_node hook, the Prepare-time OpData of each mask ADD, the
// following scalar ADD, and the SOFTMAX, plus the quantized mask values. Then
// enumerate all 256 score values with the exact TFLM AddFunc.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "model_data.h"
#include "model_io.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/micro/aaml_op_profile.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"

namespace {

constexpr int kMaxLayers = 16;

struct Captured {
  int mask_add_node[kMaxLayers];
  tflite::OpDataAdd mask_add[kMaxLayers];
  int scalar_add_node[kMaxLayers];
  tflite::OpDataAdd scalar_add[kMaxLayers];
  int softmax_node[kMaxLayers];
  tflite::SoftmaxParams softmax[kMaxLayers];
  int n_mask_add, n_scalar_add, n_softmax;
  int8_t mask_q[125];
  bool have_mask;
};

Captured cap;

bool dims_are(const TfLiteEvalTensor* t, int a, int b, int c, int d) {
  return t->dims->size == 4 && t->dims->data[0] == a && t->dims->data[1] == b &&
         t->dims->data[2] == c && t->dims->data[3] == d;
}

int g_hook_calls = 0;
void hook(int node, int code, void* node_ptr, void* out_ptr) {
  ++g_hook_calls;
  if (node == 2 || node == 3) {
    const TfLiteEvalTensor* o = static_cast<const TfLiteEvalTensor*>(out_ptr);
    int hist[256] = {0};
    for (int c = 0; c < 125; ++c) hist[o->data.int8[c] + 128]++;
    printf("node %d output int8 values:", node);
    for (int v = 0; v < 256; ++v)
      if (hist[v]) printf(" %d(x%d)", v - 128, hist[v]);
    printf("\n");
  }
  if (code == tflite::BuiltinOperator_SOFTMAX && cap.n_softmax < 8) {
    const TfLiteEvalTensor* o = static_cast<const TfLiteEvalTensor*>(out_ptr);
    // row 0 of head 0: print columns 0..3 and 120..124
    const int8_t* r = o->data.int8;
    printf("softmax node %d head0 row0 cols0-3: %d %d %d %d  cols121-124: %d %d %d %d\n",
           node, r[0], r[1], r[2], r[3], r[121], r[122], r[123], r[124]);
  }
  const TfLiteNode* n = static_cast<const TfLiteNode*>(node_ptr);
  const TfLiteEvalTensor* out = static_cast<const TfLiteEvalTensor*>(out_ptr);
  if (code == tflite::BuiltinOperator_MUL && dims_are(out, 1, 1, 1, 125) &&
      out->type == kTfLiteInt8) {
    memcpy(cap.mask_q, out->data.int8, 125);
    cap.have_mask = true;
  }
  if (code == tflite::BuiltinOperator_ADD && dims_are(out, 1, 8, 125, 125)) {
    const tflite::OpDataAdd* d =
        static_cast<const tflite::OpDataAdd*>(n->user_data);
    // The mask ADD comes first in each layer, then the scalar ADD.
    if (cap.n_mask_add == cap.n_scalar_add) {
      cap.mask_add_node[cap.n_mask_add] = node;
      cap.mask_add[cap.n_mask_add++] = *d;
    } else {
      cap.scalar_add_node[cap.n_scalar_add] = node;
      cap.scalar_add[cap.n_scalar_add++] = *d;
    }
  }
  if (code == tflite::BuiltinOperator_SOFTMAX) {
    cap.softmax_node[cap.n_softmax] = node;
    cap.softmax[cap.n_softmax++] =
        *static_cast<const tflite::SoftmaxParams*>(n->user_data);
  }
}

tflite::ArithmeticParams to_params(const tflite::OpDataAdd& d) {
  tflite::ArithmeticParams p;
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
  tflite::SetActivationParams(d.output_activation_min,
                              d.output_activation_max, &p);
  return p;
}

}  // namespace

alignas(16) static uint8_t proof_arena[8000000];

int o3_proof(void) {
  memset(&cap, 0, sizeof(cap));
  const tflite::Model* model = tflite::GetModel(g_model);
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  tflite::MicroInterpreter interpreter(model, resolver, proof_arena,
                                       sizeof(proof_arena));
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("AllocateTensors failed\n");
    return 2;
  }
  model_io_prepare_input(interpreter.input(0), 1);
  model_io_prepare_input(interpreter.input(1), 1);
  g_aaml_op_profile.after_node = hook;
  const TfLiteStatus st = interpreter.Invoke();
  g_aaml_op_profile.after_node = nullptr;
  if (st != kTfLiteOk || !cap.have_mask) {
    printf("Invoke status=%d have_mask=%d mask_add=%d softmax=%d\n", (int)st,
           (int)cap.have_mask, cap.n_mask_add, cap.n_softmax);
    return 2;
  }

  // Distinct quantized mask values: valid (mask=1) and masked (mask=0).
  int8_t valid_q = cap.mask_q[0], masked_q = cap.mask_q[124];
  int n_valid = 0, n_masked = 0;
  for (int c = 0; c < 125; ++c) {
    if (cap.mask_q[c] == valid_q) ++n_valid;
    else if (cap.mask_q[c] == masked_q) ++n_masked;
  }
  printf("mask q: valid=%d (x%d) masked=%d (x%d)\n", valid_q, n_valid,
         masked_q, n_masked);
  printf("layers: mask_add=%d scalar_add=%d softmax=%d\n", cap.n_mask_add,
         cap.n_scalar_add, cap.n_softmax);
  if (n_valid + n_masked != 125 || cap.n_mask_add != cap.n_softmax ||
      cap.n_scalar_add != cap.n_softmax || cap.n_softmax == 0) {
    printf("RESULT: FAIL (unexpected structure)\n");
    return 1;
  }

  bool all_ok = true;
  for (int l = 0; l < cap.n_softmax; ++l) {
    const tflite::ArithmeticParams pm = to_params(cap.mask_add[l]);
    const tflite::ArithmeticParams ps = to_params(cap.scalar_add[l]);
    // The scalar ADD's second operand is a model constant. Enumerating all
    // 256 values of it makes the claim stronger than needed (conservative).
    int masked_max = -1000, valid_min = 1000, valid_max = -1000;
    for (int k = -128; k <= 127; ++k) {
      int mmax = -1000, vmin = 1000, vmax = -1000;
      for (int s = -128; s <= 127; ++s) {
        const int8_t m = tflite::reference_integer_ops::AddFunc(
            tflite::reference_integer_ops::AddFunc((int8_t)s, masked_q, pm),
            (int8_t)k, ps);
        const int8_t v = tflite::reference_integer_ops::AddFunc(
            tflite::reference_integer_ops::AddFunc((int8_t)s, valid_q, pm),
            (int8_t)k, ps);
        if (m > mmax) mmax = m;
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
      }
      if (mmax > masked_max) masked_max = mmax;
      if (vmin < valid_min) valid_min = vmin;
      if (vmax > valid_max) valid_max = vmax;
    }
    const int diff_min = cap.softmax[l].diff_min;
    // Row max >= valid_min (at least one valid column, L >= 1).
    // Masked diff = masked - row_max <= masked_max - valid_min.
    const int worst_diff = masked_max - valid_min;
    const bool ok = worst_diff < diff_min;
    all_ok = all_ok && ok;
    printf("layer %d (nodes add %d, add %d, softmax %d): masked_max=%d "
           "valid=[%d,%d] diff_min=%d worst_masked_diff=%d -> %s\n",
           l, cap.mask_add_node[l], cap.scalar_add_node[l],
           cap.softmax_node[l], masked_max, valid_min, valid_max, diff_min,
           worst_diff, ok ? "exp=0 for every input" : "NOT PROVEN");
  }
  printf("RESULT: %s\n", all_ok ? "PROVEN" : "FAIL");
  return all_ok ? 0 : 1;
}
