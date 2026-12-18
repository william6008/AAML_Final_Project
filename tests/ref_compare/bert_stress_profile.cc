// Board stress profile: new inputs with outputs from unmodified TFLM
// (tests/ref_compare). Copy this file and the generated stress_testbench.h
// into Platform/sw/models/, then run with MODEL_PROFILE=bert_stress.
// The check is exact: both output floats must match bit for bit.
#include "model_profile.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "platform_config.h"
#include "stress_testbench.h"

void reset_profile_state();
void print_profile_summary();

namespace {
int pass_count = 0;
int fail_count = 0;

void stress_prepare_input(TfLiteTensor* input, size_t k) {
  if (input == nullptr || k >= STRESS_COUNT) return;
  const size_t bytes = 125 * sizeof(int32_t);
  if (input->type != kTfLiteInt32 || input->bytes != bytes) {
    memset(input->data.raw, 0, input->bytes);
    return;
  }
  // Unnamed inputs: the runner calls input(0) then input(1); input 0 is the
  // attention mask and input 1 the token ids, as in bert_stream_fe_profile.
  static int counter = 0;
  memcpy(input->data.i32, (counter++ % 2 == 0) ? stress_mask[k] : stress_ids[k], bytes);
}

void stress_verify_output(const TfLiteTensor* output, size_t k) {
  if (output == nullptr || k >= STRESS_COUNT) return;
  const bool ok = output->bytes == 8 && memcmp(output->data.raw, stress_golden[k], 8) == 0;
  if (ok) ++pass_count; else ++fail_count;
  printf("[%s] stress %u (%s)\n", ok ? "PASS" : "FAIL", (unsigned)k, stress_tags[k]);
}
}  // namespace

void reset_profile_state() { pass_count = fail_count = 0; }

void print_profile_summary() {
  printf("\n========== Summary ==========\n");
  printf("Total PASS: %d\n", pass_count);
  printf("Total FAIL: %d\n", fail_count);
}

const ModelProfile* model_profile_get(void) {
  static const ModelProfile kProfile = {
      "bert_medium_stress", "new inputs", "exact output bytes",
      stress_prepare_input, stress_verify_output,
      0, 0, 0, 0, MODEL_TOLERANCE, STRESS_COUNT,
  };
  return &kProfile;
}
