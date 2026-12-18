// Runs the BERT model on inputs from a binary file with one interpreter,
// as the board does, and prints the output bytes of each sample.
// File: N records of {int32 ids[125]; int32 mask[125]}.
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"
extern "C" { extern const uint8_t g_model[]; }
alignas(16) static uint8_t arena[8000000];
int main(int argc, char** argv) {
  FILE* f = fopen(argv[1], "rb");
  if (!f) return 2;
  const tflite::Model* model = tflite::GetModel(g_model);
  static ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  static tflite::MicroInterpreter interp(model, resolver, arena, sizeof(arena));
  if (interp.AllocateTensors() != kTfLiteOk) { printf("alloc fail\n"); return 3; }
  int32_t rec[250];
  int n = 0;
  while (fread(rec, sizeof(rec), 1, f) == 1) {
    for (int k = 0; k < 2; ++k) {
      TfLiteTensor* t = interp.input(k);
      // Unnamed inputs: the profile loads the mask into input 0, ids into 1.
      memcpy(t->data.i32, k == 1 ? rec : rec + 125, 125 * 4);
    }
    if (interp.Invoke() != kTfLiteOk) { printf("%d invoke fail\n", n); return 4; }
    TfLiteTensor* o = interp.output(0);
    printf("%d", n);
    for (size_t i = 0; i < o->bytes; ++i) printf(" %02x", o->data.uint8[i]);
    if (o->type == kTfLiteFloat32) printf("  %.6f %.6f", o->data.f[0], o->data.f[1]);
    printf("\n");
    ++n;
  }
  return 0;
}
