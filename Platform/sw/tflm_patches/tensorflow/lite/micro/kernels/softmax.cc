/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "bert_vector.h"

#include "tensorflow/lite/micro/kernels/softmax.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/kernels/op_macros.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {
namespace {

struct SoftmaxWithTable {
  SoftmaxParams params;
  const int32_t* exp_table;
};

void* VectorSoftmaxInit(TfLiteContext* context, const char*, size_t) {
  return context->AllocatePersistentBuffer(context, sizeof(SoftmaxWithTable));
}

TfLiteStatus VectorSoftmaxPrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_STATUS(SoftmaxPrepare(context, node));
  auto& data = *static_cast<SoftmaxWithTable*>(node->user_data);
  data.exp_table = nullptr;
#if defined(__riscv)
  const auto* input = tflite::micro::GetEvalInput(context, node, 0);
  const auto* output = tflite::micro::GetEvalOutput(context, node, 0);
  if (input->type == kTfLiteInt8 && output->type == kTfLiteInt8) {
    void* buffer = context->AllocatePersistentBuffer(context, 2047);
    if (buffer != nullptr) {
      auto* table = reinterpret_cast<int32_t*>(
          (reinterpret_cast<uintptr_t>(buffer) + 1023u) & ~uintptr_t{1023});
      for (int distance = 0; distance < 256; ++distance) {
        const int diff = -distance;
        if (diff < data.params.diff_min) {
          table[distance] = 0;
        } else {
          const int32_t input_rescaled = MultiplyByQuantizedMultiplierGreaterThanOne(
              diff, data.params.input_multiplier, data.params.input_left_shift);
          using Diff = gemmlowp::FixedPoint<int32_t, 5>;
          table[distance] = gemmlowp::exp_on_negative_values(Diff::FromRaw(input_rescaled)).raw();
        }
      }
      data.exp_table = table;
    }
  }
#endif
  return kTfLiteOk;
}

void SoftmaxQuantized(const TfLiteEvalTensor* input, TfLiteEvalTensor* output,
                      const SoftmaxParams& op_data) {
  if (input->type == kTfLiteInt8) {
    if (output->type == kTfLiteInt16) {
      tflite::reference_ops::Softmax(
          op_data, tflite::micro::GetTensorShape(input),
          tflite::micro::GetTensorData<int8_t>(input),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<int16_t>(output));
    } else {
      tflite::reference_ops::Softmax(
          op_data, tflite::micro::GetTensorShape(input),
          tflite::micro::GetTensorData<int8_t>(input),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<int8_t>(output));
    }
  } else {
    tflite::reference_ops::SoftmaxInt16(
        op_data, tflite::micro::GetTensorShape(input),
        tflite::micro::GetTensorData<int16_t>(input),
        tflite::micro::GetTensorShape(output),
        tflite::micro::GetTensorData<int16_t>(output));
  }
}

TfLiteStatus SoftmaxEval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);

  TFLITE_DCHECK(node->user_data != nullptr);
  const auto& data = *static_cast<const SoftmaxWithTable*>(node->user_data);
  const SoftmaxParams& op_data = data.params;
#if defined(__riscv)
  if (input->type == kTfLiteInt8 && output->type == kTfLiteInt8 && data.exp_table) {
    const auto shape = tflite::micro::GetTensorShape(input);
    if (shape.DimensionsCount() > 0) {
      const int depth = shape.Dims(shape.DimensionsCount() - 1);
      if (depth > 0 && bert_vector::Softmax(input->data.int8, output->data.int8,
                                          shape.FlatSize() / depth, depth, data.exp_table))
        return kTfLiteOk;
    }
  }
#endif

  switch (input->type) {
    case kTfLiteFloat32: {
      tflite::reference_ops::Softmax(
          op_data, tflite::micro::GetTensorShape(input),
          tflite::micro::GetTensorData<float>(input),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<float>(output));
      return kTfLiteOk;
    }
    case kTfLiteInt8:
    case kTfLiteInt16: {
      SoftmaxQuantized(input, output, op_data);
      return kTfLiteOk;
    }
    default:
      MicroPrintf("Type %s (%d) not supported.", TfLiteTypeGetName(input->type),
                  input->type);
      return kTfLiteError;
  }
}
}  // namespace

TfLiteRegistration Register_SOFTMAX() {
  return tflite::micro::RegisterOp(VectorSoftmaxInit, VectorSoftmaxPrepare, SoftmaxEval);
}

}  // namespace tflite
