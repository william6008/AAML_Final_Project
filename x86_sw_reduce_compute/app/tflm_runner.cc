#include "tflm_runner.h"

#include <stdint.h>
#include <inttypes.h>
#include <stdlib.h>
#include <stdio.h>

#include "model_data.h"
#include "model_io.h"
#include "perf.h"
#include "platform_config.h"
#include "profiler.h"
#include "reduce_compute.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"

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
#if defined(__riscv)
  printf("Cycles: ");
  perf_print_cycles(cycles);
  putchar('\n');
  perf_print_time_ms(cycles);
#else
  printf("x86 TSC ticks: %" PRIu64 "\n", cycles);
#endif
}

}  // namespace

void tflm_run_inference(void) {
  reset_profile_state();
  reset_op_profile();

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

  std::vector<uint8_t> reduced_model;
  if (getenv("AAML_DISABLE_REDUCE_COMPUTE") == nullptr) {
    reduced_model = ReduceBertCompute(*model);
    if (!reduced_model.empty()) model = tflite::GetModel(reduced_model.data());
  }

  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);

  OpProfiler op_profiler;
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       sizeof(tensor_arena), nullptr, &op_profiler);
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
#if defined(__riscv)
    uint64_t start_cycles = perf_get_mcycle64();
#else
    uint64_t start_cycles = get_tick();
#endif
    TfLiteStatus status = interpreter.Invoke();
#if defined(__riscv)
    uint64_t cycles = perf_get_mcycle64() - start_cycles;
#else
    uint64_t cycles = get_tick() - start_cycles;
#endif
    
    total_cycles += cycles;

    if (status != kTfLiteOk) {
      printf("Invoke failed.\n");
      print_duration(cycles);
      return;
    }

    printf("Inference complete.\n");
    printf("Output type: %d\n", (int)output->type);
    printf("Output bytes: %u\n", (unsigned)output->bytes);
        
    if (getenv("AAML_DUMP_OUTPUT_BYTES") != nullptr) {
      printf("Output bytes hex:");
      const uint8_t* bytes = reinterpret_cast<const uint8_t*>(output->data.data);
      for (size_t i = 0; i < output->bytes; ++i)
        printf(" %02x", static_cast<unsigned>(bytes[i]));
      printf("\n");
    }
    model_io_verify_output(output, sample_index);
    print_duration(cycles);
  }

  print_profile_summary();
  print_op_profile();
  if (sample_count > 1) {
    printf("\nTotal for %u samples:\n", (unsigned)sample_count);
    print_duration(total_cycles);
  }
}
