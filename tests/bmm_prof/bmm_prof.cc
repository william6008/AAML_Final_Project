// x86 BATCH_MATMUL breakdown for one public input (GEMM-emulate build).
#include <stdio.h>
#include <string.h>
#include "model_data.h"
#include "public_testbench.h"
#include "tensorflow/lite/micro/aaml_op_profile.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tflm_ops.h"
alignas(16) static uint8_t arena[8000000];
int main(int argc, char** argv) {
  const int sample = argc > 1 ? atoi(argv[1]) : 1;
  const tflite::Model* model = tflite::GetModel(g_model);
  static ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  static tflite::MicroInterpreter interp(model, resolver, arena, sizeof(arena));
  if (interp.AllocateTensors() != kTfLiteOk) return 3;
  memcpy(interp.input(0)->data.i32, public_attention_mask[sample], 500);
  memcpy(interp.input(1)->data.i32, public_input_ids[sample], 500);
  memset(&g_aaml_op_profile, 0, sizeof(g_aaml_op_profile));
  g_aaml_op_profile.enabled = true;
  const uint64_t t0 = aaml_prof_now();
  if (interp.Invoke() != kTfLiteOk) return 4;
  const uint64_t inv = aaml_prof_now() - t0;
  g_aaml_op_profile.enabled = false;
  const AamlOpProfile& p = g_aaml_op_profile;
  const char* b[] = {"transpose", "setup", "reuse_check", "reuse_copy", "group",
                     "block_gemm", "block_requant", "row_gemm", "row_requant"};
  const char* c[] = {"calls", "rows_reused", "blocks", "block_rows",
                     "single_rows", "cpu_mac_rows", "outputs", "transpose_bytes", "requant_rows"};
  uint64_t sum = 0;
  for (int i = 0; i < kAamlBmmBuckets; ++i) sum += p.bmm_cycles[i];
  printf("invoke_tsc %llu bmm_bucket_sum %llu\n", (unsigned long long)inv,
         (unsigned long long)sum);
  for (int i = 0; i < kAamlBmmBuckets; ++i)
    printf("bucket %-14s %12llu %5.1f%%\n", b[i], (unsigned long long)p.bmm_cycles[i],
           100.0 * p.bmm_cycles[i] / sum);
  for (int i = 0; i < 9; ++i) printf("count  %-16s %u\n", c[i], p.bmm_count[i]);
  const float* o = interp.output(0)->data.f;
  printf("logits %.6f %.6f\n", o[0], o[1]);
  return 0;
}
