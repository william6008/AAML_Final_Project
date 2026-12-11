// Static model inspection for the rtl-loop P1 analysis (x86 only).
// Run: ./build-gemm-emulate/main --inspect > model_ops.tsv
// Prints one line per operator: node, op, then each input/output tensor as
// id:type:shape:scale:zero_point. Weights/constants are marked with '*'.
#include <stdio.h>
#include <string.h>

#include "model_data.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

const char* type_name(tflite::TensorType t) {
  return tflite::EnumNameTensorType(t);
}

void print_tensor(const tflite::Model* model, const tflite::SubGraph* sg,
                  int id) {
  if (id < 0) {
    printf(" -");
    return;
  }
  const tflite::Tensor* t = sg->tensors()->Get(id);
  const tflite::Buffer* buf = model->buffers()->Get(t->buffer());
  const bool is_const = buf && buf->data() && buf->data()->size() > 0;
  printf(" %d%s:%s:[", id, is_const ? "*" : "", type_name(t->type()));
  if (t->shape()) {
    for (size_t i = 0; i < t->shape()->size(); ++i)
      printf("%s%d", i ? "," : "", t->shape()->Get(i));
  }
  printf("]");
  const tflite::QuantizationParameters* q = t->quantization();
  if (q && q->scale() && q->scale()->size() > 0) {
    printf(":%.9g:%lld", q->scale()->Get(0),
           (long long)(q->zero_point() && q->zero_point()->size()
                           ? q->zero_point()->Get(0)
                           : 0));
    if (q->scale()->size() > 1) printf(":perch%u", q->scale()->size());
  }
}

}  // namespace

void model_inspect(void) {
  const tflite::Model* model = tflite::GetModel(g_model);
  const tflite::SubGraph* sg = model->subgraphs()->Get(0);
  printf("# inputs:");
  for (size_t i = 0; i < sg->inputs()->size(); ++i)
    print_tensor(model, sg, sg->inputs()->Get(i));
  printf("\n# outputs:");
  for (size_t i = 0; i < sg->outputs()->size(); ++i)
    print_tensor(model, sg, sg->outputs()->Get(i));
  printf("\n");
  for (size_t n = 0; n < sg->operators()->size(); ++n) {
    const tflite::Operator* op = sg->operators()->Get(n);
    const tflite::OperatorCode* code =
        model->operator_codes()->Get(op->opcode_index());
    int builtin = code->builtin_code();
    if (builtin < code->deprecated_builtin_code())
      builtin = code->deprecated_builtin_code();
    printf("%zu\t%s\tin", n,
           tflite::EnumNameBuiltinOperator((tflite::BuiltinOperator)builtin));
    for (size_t i = 0; i < op->inputs()->size(); ++i)
      print_tensor(model, sg, op->inputs()->Get(i));
    printf("\tout");
    for (size_t i = 0; i < op->outputs()->size(); ++i)
      print_tensor(model, sg, op->outputs()->Get(i));
    printf("\n");
  }
}
