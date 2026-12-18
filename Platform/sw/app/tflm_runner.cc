#include "bert_vector.h"
#include "tflm_runner.h"

#include <stdint.h>
#include <stdio.h>

#include "model_data.h"
#include "model_io.h"
#include "perf.h"
#include "platform_config.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"
#include "tensorflow/lite/micro/aaml_op_profile.h"
#include "tensorflow/lite/micro/kernels/aaml_ew.h"
#include <string.h>

extern void reset_profile_state();
extern void print_profile_summary();

#ifndef TENSOR_ARENA_SIZE
#define TENSOR_ARENA_SIZE PLATFORM_DEFAULT_TENSOR_ARENA_SIZE
#endif

#ifndef MODEL_NAME
#define MODEL_NAME "unknown"
#endif

namespace {

alignas(16) uint8_t tensor_arena[TENSOR_ARENA_SIZE];

void print_duration(uint64_t cycles) {
  printf("Cycles: ");
  perf_print_cycles(cycles);
  putchar('\n');
  perf_print_time_ms(cycles);
}

}  // namespace

static void run_inference(bool vector_hardware) {
  reset_profile_state();
  bert_vector::GetState() = {};
  bert_vector::GetState().enabled = vector_hardware;

  printf("\n=== TFLM Functional Verification ===\n");
  printf("Model: %s (%d bytes)\n", MODEL_NAME, g_model_len);
  printf("Tensor arena: %u bytes\n", (unsigned)sizeof(tensor_arena));
  model_io_print_profile();

  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    printf("Model schema mismatch: got %d, expected %d\n", model->version(),
           TFLITE_SCHEMA_VERSION);
    return;
  }

  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);

  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       sizeof(tensor_arena));
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("AllocateTensors failed.\n");
    return;
  }

  TfLiteTensor* input_0 = interpreter.input(0);
  TfLiteTensor* input_1 = interpreter.input(1);
  TfLiteTensor* output = interpreter.output(0);

  if (input_0 == nullptr || input_1 == nullptr || output == nullptr) {
    printf("Model tensors are not available.\n");
    return;
  }

  const size_t sample_count = model_io_sample_count();
  uint64_t total_cycles = 0;

  for (size_t sample_index = 0; sample_index < sample_count; ++sample_index) {
    printf("\n========== Running Test Case %u ==========\n", (unsigned)sample_index);
    
    model_io_prepare_input(input_0, sample_index);
    model_io_prepare_input(input_1, sample_index);

    printf("Running inference...\n");
    uint64_t start_cycles = perf_get_mcycle64();
    TfLiteStatus status = interpreter.Invoke();
    uint64_t cycles = perf_get_mcycle64() - start_cycles;
    
    total_cycles += cycles;

    if (status != kTfLiteOk) {
      printf("Invoke failed.\n");
      print_duration(cycles);
      return;
    }

    printf("Inference complete.\n");
    printf("Output type: %d\n", (int)output->type);
    printf("Output bytes: %u\n", (unsigned)output->bytes);
        
    model_io_verify_output(output, sample_index);
    printf("Output bytes hex:");
    const auto* bytes = reinterpret_cast<const uint8_t*>(output->data.data);
    for (size_t i = 0; i < output->bytes; ++i)
      printf(" %02x", (unsigned)bytes[i]);
    putchar('\n');
    print_duration(cycles);
  }

  print_profile_summary();
  if (sample_count > 1) {
    printf("\nTotal for %u samples:\n", (unsigned)sample_count);
    print_duration(total_cycles);
  }
  const auto& vector = bert_vector::GetState();
  printf("Vector NPU calls (ADD SUB MUL SQDIFF): %u %u %u %u, errors %u\n",
         (unsigned)vector.calls[0], (unsigned)vector.calls[1],
         (unsigned)vector.calls[2], (unsigned)vector.calls[3],
         (unsigned)vector.errors);
  printf("Vector transfers (RESHAPE SLICE TRANSPOSE GATHER): %u %u %u %u\n",
         (unsigned)vector.transfers[0], (unsigned)vector.transfers[1],
         (unsigned)vector.transfers[2], (unsigned)vector.transfers[3]);
  printf("Vector NPU calls (TANH RSQRT MEAN): %u %u %u\n",
         (unsigned)vector.lookup_calls[0], (unsigned)vector.lookup_calls[1],
         (unsigned)vector.mean_calls);
  printf("Scalar NPU calls (CAST QUANTIZE DEQUANTIZE): %u %u %u\n",
         (unsigned)vector.cast_calls, (unsigned)vector.quantize_calls,
         (unsigned)vector.dequantize_calls);
  printf("Softmax NPU calls: %u\n", (unsigned)vector.softmax_calls);

}

void tflm_run_inference(void) { run_inference(true); }
void tflm_run_vector_baseline(void) { run_inference(false); }
// ---------------------------------------------------------------------------
// Per-op mcycle profile (menu l -> o). Not part of the graded `t` flow.
// Profiling adds two mcycle reads per node and per GEMM command, so the
// profiled Invoke is slightly slower than the `t` measurement.
// ---------------------------------------------------------------------------
namespace {

// cycles * 1000 / total, as an integer per-mille.
uint32_t permille(uint64_t part, uint64_t total) {
  return total ? (uint32_t)((part * 1000ULL) / total) : 0;
}

void print_permille(uint32_t pm) {
  printf("%3u.%u%%", (unsigned)(pm / 10), (unsigned)(pm % 10));
}

void print_cycles_padded(uint64_t c) {
  // Right-align to 12 characters without 64-bit printf.
  char buf[24];
  int n = 0;
  if (c == 0) buf[n++] = '0';
  while (c > 0 && n < 23) { buf[n++] = (char)('0' + (c % 10)); c /= 10; }
  for (int i = n; i < 12; ++i) putchar(' ');
  while (n > 0) putchar(buf[--n]);
}

const char* op_name(int code) {
  return tflite::EnumNameBuiltinOperator(
      static_cast<tflite::BuiltinOperator>(code));
}

void print_op_profile(uint64_t invoke_cycles) {
  const AamlOpProfile& p = g_aaml_op_profile;
  uint64_t node_sum = 0;
  for (int c = 0; c < kAamlProfMaxOpCodes; ++c) node_sum += p.op_cycles[c];

  printf("\n--- Per-op profile ---\n");
  {
    const uint32_t* h = aaml_ew::Hits();
    printf("Elementwise fast path: %s, nodes served add/sub %u mul %u sqdiff %u mean %u lut %u\n",
           aaml_ew::Disabled() ? "DISABLED" : "enabled", (unsigned)h[0],
           (unsigned)h[1], (unsigned)h[2], (unsigned)h[3], (unsigned)h[4]);
  }
  printf("Invoke cycles:       "); print_cycles_padded(invoke_cycles); putchar('\n');
  printf("Sum of node cycles:  "); print_cycles_padded(node_sum); putchar('\n');
  printf("Graph overhead:      ");
  print_cycles_padded(invoke_cycles > node_sum ? invoke_cycles - node_sum : 0);
  putchar('\n');
  printf("Nodes skipped: %u, constant-filled: %u\n",
         (unsigned)p.nodes_skipped, (unsigned)p.nodes_filled);

  // Op types sorted by cycles (selection sort over the small code table).
  bool used[kAamlProfMaxOpCodes];
  memset(used, 0, sizeof(used));
  printf("\n%-22s %6s %12s %8s\n", "op", "calls", "cycles", "share");
  for (;;) {
    int best = -1;
    for (int c = 0; c < kAamlProfMaxOpCodes; ++c) {
      if (used[c] || p.op_calls[c] == 0) continue;
      if (best < 0 || p.op_cycles[c] > p.op_cycles[best]) best = c;
    }
    if (best < 0) break;
    used[best] = true;
    printf("%-22s %6u ", op_name(best), (unsigned)p.op_calls[best]);
    print_cycles_padded(p.op_cycles[best]);
    putchar(' ');
    print_permille(permille(p.op_cycles[best], invoke_cycles));
    putchar('\n');
  }

  // GEMM helper breakdown.
  const char* src_name[3] = {"other", "FC", "BMM"};
  printf("\nGEMM (DotRows) breakdown, share of Invoke:\n");
  printf("%-5s %7s %12s %12s %12s %13s %9s\n", "src", "calls", "prep",
         "npu", "post", "matrix_bytes", "B/kcycle");
  for (int s = 0; s < 3; ++s) {
    if (p.gemm_calls[s] == 0) continue;
    printf("%-5s %7u ", src_name[s], (unsigned)p.gemm_calls[s]);
    print_cycles_padded(p.gemm_prep_cycles[s]); putchar(' ');
    print_cycles_padded(p.gemm_npu_cycles[s]); putchar(' ');
    print_cycles_padded(p.gemm_post_cycles[s]); putchar(' ');
    putchar(' ');
    print_cycles_padded(p.gemm_matrix_bytes[s]); putchar(' ');
    // NPU matrix streaming rate in bytes per 1000 cycles (4000 = 4 B/cycle).
    printf("%9u\n", p.gemm_npu_cycles[s]
                        ? (unsigned)((p.gemm_matrix_bytes[s] * 1000ULL) /
                                     p.gemm_npu_cycles[s])
                        : 0u);
    printf("      share: prep "); print_permille(permille(p.gemm_prep_cycles[s], invoke_cycles));
    printf("  npu "); print_permille(permille(p.gemm_npu_cycles[s], invoke_cycles));
    printf("  post "); print_permille(permille(p.gemm_post_cycles[s], invoke_cycles));
    putchar('\n');
  }

  // BATCH_MATMUL breakdown (reference/batch_matmul.h, kernels/batch_matmul.cc).
  {
    static const char* const kBucket[kAamlBmmBuckets] = {
        "transpose", "setup", "reuse_check", "reuse_copy", "group",
        "block_cmd", "block_requant", "row_gemm", "row_requant"};
    static const char* const kCount[9] = {
        "calls", "rows_reused", "blocks", "block_rows", "single_rows",
        "cpu_mac_rows", "cpu_requant_out", "transpose_bytes", "npu_requant_rows"};
    printf("\nBATCH_MATMUL breakdown, share of Invoke:\n");
    for (int b = 0; b < kAamlBmmBuckets; ++b) {
      printf("%-14s ", kBucket[b]);
      print_cycles_padded(p.bmm_cycles[b]);
      putchar(' ');
      print_permille(permille(p.bmm_cycles[b], invoke_cycles));
      putchar('\n');
    }
    for (int c = 0; c < 9; ++c)
      printf("%-16s %u\n", kCount[c], (unsigned)p.bmm_count[c]);
  }

  // Every profiled node: cycles, output elements, cycles per element x10.
  printf("\nAll nodes:\n%5s %-20s %12s %8s %9s\n", "node", "op", "cycles",
         "elems", "cyc/el*10");
  for (int n = 0; n < kAamlProfMaxNodes; ++n) {
    if (p.node_cycles[n] == 0) continue;
    printf("%5d %-20s ", n, op_name(p.node_code[n]));
    print_cycles_padded(p.node_cycles[n]);
    printf(" %8u %9u\n", (unsigned)p.node_elems[n],
           p.node_elems[n] ? (unsigned)((p.node_cycles[n] * 10ULL) /
                                        p.node_elems[n])
                           : 0u);
  }
  printf("--- end profile ---\n");
}

}  // namespace

void tflm_run_op_profile(void) {
  reset_profile_state();
  printf("\n=== Per-op mcycle profile ===\n");

  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    printf("Model schema mismatch.\n");
    return;
  }
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       sizeof(tensor_arena));
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("AllocateTensors failed.\n");
    return;
  }
  TfLiteTensor* input_0 = interpreter.input(0);
  TfLiteTensor* input_1 = interpreter.input(1);
  TfLiteTensor* output = interpreter.output(0);
  if (input_0 == nullptr || input_1 == nullptr || output == nullptr) {
    printf("Model tensors are not available.\n");
    return;
  }

  // Cycles do not depend on the sample (the mask is a no-op in this model),
  // so one sample is enough.
  const size_t wanted[1] = {1};
  for (size_t w = 0; w < 1; ++w) {
    const size_t sample_index = wanted[w];
    if (sample_index >= model_io_sample_count()) continue;
    printf("\n========== Profiling Test Case %u ==========\n",
           (unsigned)sample_index);
    model_io_prepare_input(input_0, sample_index);
    model_io_prepare_input(input_1, sample_index);

    memset(&g_aaml_op_profile, 0, sizeof(g_aaml_op_profile));
    g_aaml_op_profile.enabled = true;
    memset(aaml_ew::Hits(), 0, 5 * sizeof(uint32_t));
    const uint64_t start = perf_get_mcycle64();
    const TfLiteStatus status = interpreter.Invoke();
    const uint64_t cycles = perf_get_mcycle64() - start;
    g_aaml_op_profile.enabled = false;

    if (status != kTfLiteOk) {
      printf("Invoke failed.\n");
      return;
    }
    model_io_verify_output(output, sample_index);
    print_duration(cycles);
    print_op_profile(cycles);
  }
}

// ---------------------------------------------------------------------------
// Elementwise microbenchmark (menu l -> m), rtl-loop P3 data collection.
// Uses real activations captured from one Invoke of public_test_1:
//   A) node 16 ADD, [1,125,512] + [1,125,512] (no broadcast)
//   B) node 26 ADD, [1,8,125,125] + scalar constant (broadcast path)
// For each: reference kernel cycles/element, lookup-table build cycles,
// lookup-table apply cycles/element (two passes), and exact byte compares
// against both the reference rerun and the node's real output.
// ---------------------------------------------------------------------------
#include "tensorflow/lite/kernels/internal/reference/add.h"
#include "tensorflow/lite/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/micro/kernels/add.h"

namespace {

constexpr int kNodeResidual = 16, kResA = 13, kResB = 15;
constexpr int kNodeScalar = 26, kScalarIn = 25;
constexpr int kResElems = 125 * 512, kAttElems = 8 * 125 * 125;

struct MicroCapture {
  bool got_res_a, got_res_b, got_res_out, got_sc_in, got_sc_out;
  tflite::OpDataAdd res_op, sc_op;
  int sc_const_tensor;
};
MicroCapture mc;
alignas(32) int8_t mb_res_a[kResElems], mb_res_b[kResElems],
    mb_res_node[kResElems], mb_res_ref[kResElems], mb_res_lut[kResElems];
alignas(32) int8_t mb_sc_in[kAttElems], mb_sc_node[kAttElems],
    mb_sc_ref[kAttElems], mb_sc_lut[kAttElems];
alignas(32) int8_t mb_lut2d[65536];
alignas(32) int8_t mb_lut1d[256];

void mb_hook(int node, int code, void* node_ptr, void* out_ptr) {
  (void)code;
  const TfLiteNode* n = static_cast<const TfLiteNode*>(node_ptr);
  const TfLiteEvalTensor* o = static_cast<const TfLiteEvalTensor*>(out_ptr);
  if (node == kResA) { memcpy(mb_res_a, o->data.int8, kResElems); mc.got_res_a = true; }
  if (node == kResB) { memcpy(mb_res_b, o->data.int8, kResElems); mc.got_res_b = true; }
  if (node == kNodeResidual) {
    memcpy(mb_res_node, o->data.int8, kResElems);
    mc.res_op = *static_cast<const tflite::OpDataAdd*>(n->user_data);
    mc.got_res_out = true;
  }
  if (node == kScalarIn) { memcpy(mb_sc_in, o->data.int8, kAttElems); mc.got_sc_in = true; }
  if (node == kNodeScalar) {
    memcpy(mb_sc_node, o->data.int8, kAttElems);
    mc.sc_op = *static_cast<const tflite::OpDataAdd*>(n->user_data);
    mc.sc_const_tensor = n->inputs->data[1];
    mc.got_sc_out = true;
  }
}

tflite::ArithmeticParams mb_params(const tflite::OpDataAdd& d) {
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

int count_diff(const int8_t* a, const int8_t* b, int n) {
  int d = 0;
  for (int i = 0; i < n; ++i) d += (a[i] != b[i]);
  return d;
}

void print_rate(const char* label, uint64_t cycles, uint32_t elems) {
  printf("  %-34s cycles ", label);
  perf_print_cycles(cycles);
  printf("  per elem x10: %u\n",
         elems ? (unsigned)((cycles * 10ULL) / elems) : 0u);
}

}  // namespace

void tflm_run_ew_microbench(void) {
  reset_profile_state();
  memset(&mc, 0, sizeof(mc));
  printf("\n=== Elementwise microbenchmark ===\n");
  const tflite::Model* model = tflite::GetModel(g_model);
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       sizeof(tensor_arena));
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("AllocateTensors failed.\n");
    return;
  }
  model_io_prepare_input(interpreter.input(0), 1);
  model_io_prepare_input(interpreter.input(1), 1);
  g_aaml_op_profile.after_node = mb_hook;
  const TfLiteStatus st = interpreter.Invoke();
  g_aaml_op_profile.after_node = nullptr;
  printf("capture: invoke=%d resA=%d resB=%d res=%d scIn=%d sc=%d\n", (int)st,
         mc.got_res_a, mc.got_res_b, mc.got_res_out, mc.got_sc_in,
         mc.got_sc_out);
  if (st != kTfLiteOk || !mc.got_res_a || !mc.got_res_b || !mc.got_res_out ||
      !mc.got_sc_in || !mc.got_sc_out) {
    printf("RESULT: capture failed\n");
    return;
  }

  // ---- A) residual ADD, no broadcast ----
  {
    const tflite::ArithmeticParams p = mb_params(mc.res_op);
    const int32_t res_dims[3] = {1, 125, 512};
    const tflite::RuntimeShape shape(3, res_dims);
    uint64_t t0 = perf_get_mcycle64();
    tflite::reference_integer_ops::Add(p, shape, mb_res_a, shape, mb_res_b,
                                       shape, mb_res_ref);
    uint64_t t1 = perf_get_mcycle64();
    for (int x = -128; x <= 127; ++x)
      for (int y = -128; y <= 127; ++y)
        mb_lut2d[((x & 0xff) << 8) | (y & 0xff)] =
            tflite::reference_integer_ops::AddFunc((int8_t)x, (int8_t)y, p);
    uint64_t t2 = perf_get_mcycle64();
    for (int i = 0; i < kResElems; ++i)
      mb_res_lut[i] = mb_lut2d[((uint8_t)mb_res_a[i] << 8) | (uint8_t)mb_res_b[i]];
    uint64_t t3 = perf_get_mcycle64();
    for (int i = 0; i < kResElems; ++i)
      mb_res_lut[i] = mb_lut2d[((uint8_t)mb_res_a[i] << 8) | (uint8_t)mb_res_b[i]];
    uint64_t t4 = perf_get_mcycle64();
    printf("\nA) node %d ADD [1,125,512]+[1,125,512], %d elems\n",
           kNodeResidual, kResElems);
    print_rate("reference Add (no broadcast)", t1 - t0, kResElems);
    print_rate("2D LUT build (65536 AddFunc)", t2 - t1, 65536);
    print_rate("2D LUT apply, pass 1", t3 - t2, kResElems);
    print_rate("2D LUT apply, pass 2", t4 - t3, kResElems);
    printf("  diff ref vs node output: %d\n",
           count_diff(mb_res_ref, mb_res_node, kResElems));
    printf("  diff LUT vs node output: %d\n",
           count_diff(mb_res_lut, mb_res_node, kResElems));
  }

  // ---- B) scalar ADD on attention scores, broadcast path ----
  {
    const tflite::SubGraph* sg = model->subgraphs()->Get(0);
    const tflite::Tensor* ct = sg->tensors()->Get(mc.sc_const_tensor);
    const int8_t k = (int8_t)model->buffers()->Get(ct->buffer())->data()->Get(0);
    tflite::ArithmeticParams p = mb_params(mc.sc_op);
    const int32_t att_dims[4] = {1, 8, 125, 125};
    const tflite::RuntimeShape s1(4, att_dims);
    const tflite::RuntimeShape s2;  // scalar
    const bool bc = tflite::reference_ops::ProcessBroadcastShapes(s1, s2, &p);
    uint64_t t0 = perf_get_mcycle64();
    if (bc) {
      tflite::reference_integer_ops::BroadcastAdd4DSlow(p, s1, mb_sc_in, s2, &k,
                                                        s1, mb_sc_ref);
    } else {
      tflite::reference_integer_ops::Add(p, s1, mb_sc_in, s1, mb_sc_in, s1,
                                         mb_sc_ref);
    }
    uint64_t t1 = perf_get_mcycle64();
    for (int x = -128; x <= 127; ++x)
      mb_lut1d[x & 0xff] = tflite::reference_integer_ops::AddFunc((int8_t)x, k, p);
    uint64_t t2 = perf_get_mcycle64();
    for (int i = 0; i < kAttElems; ++i)
      mb_sc_lut[i] = mb_lut1d[(uint8_t)mb_sc_in[i]];
    uint64_t t3 = perf_get_mcycle64();
    printf("\nB) node %d ADD [1,8,125,125]+scalar(%d), %d elems, broadcast=%d\n",
           kNodeScalar, (int)k, kAttElems, (int)bc);
    print_rate("reference BroadcastAdd4DSlow", t1 - t0, kAttElems);
    print_rate("1D LUT build (256 AddFunc)", t2 - t1, 256);
    print_rate("1D LUT apply", t3 - t2, kAttElems);
    printf("  diff ref vs node output: %d\n",
           count_diff(mb_sc_ref, mb_sc_node, kAttElems));
    printf("  diff LUT vs node output: %d\n",
           count_diff(mb_sc_lut, mb_sc_node, kAttElems));
  }
  printf("=== end microbenchmark ===\n");
}
