/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/lite/micro/kernels/quantize.h"

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_utils.h"

namespace tflite {
namespace {

struct QuantizeWithBreakpoints {
  OpDataQuantizeReference reference;
  uint32_t* breakpoints;
};

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context,
                                           sizeof(QuantizeWithBreakpoints));
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_STATUS(PrepareQuantizeReference(context, node));
  auto* data = static_cast<QuantizeWithBreakpoints*>(node->user_data);
  data->breakpoints = nullptr;
#if defined(__riscv)
  const auto* input = tflite::micro::GetEvalInput(context, node, 0);
  const auto* output = tflite::micro::GetEvalOutput(context, node, 0);
  const float scale = data->reference.quantization_params.scale;
  const int zero_point = data->reference.quantization_params.zero_point;
  const uint32_t bits = bert_vector::FloatBits(scale);
  const uint32_t exponent = (bits >> 23) & 255;
  if (input->type == kTfLiteFloat32 && output->type == kTfLiteInt8 &&
      !(bits & 0x80000000u) && exponent >= 32 && exponent <= 220 &&
      zero_point >= -128 && zero_point <= 127) {
    auto* table = static_cast<uint32_t*>(
        context->AllocatePersistentBuffer(context, 256 * sizeof(uint32_t)));
    if (table != nullptr) {
      const uint32_t lower = bert_vector::FloatKey(bert_vector::FloatBits(-512.0f * scale));
      const uint32_t upper = bert_vector::FloatKey(bert_vector::FloatBits(512.0f * scale));
      for (int q = -127; q <= 127; ++q) {
        uint32_t lo = lower, hi = upper;
        while (lo < hi) {
          const uint32_t mid = lo + (hi - lo) / 2;
          const float value = bert_vector::FloatFromKey(mid);
          const int quantized = static_cast<int32_t>(TfLiteRound(value / scale)) + zero_point;
          if (quantized >= q) hi = mid;
          else lo = mid + 1;
        }
        table[q + 128] = lo;
      }
      data->breakpoints = table;
    }
  }
#endif
  return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
#if defined(__riscv)
  const auto& data = *static_cast<const QuantizeWithBreakpoints*>(node->user_data);
  const auto* input = tflite::micro::GetEvalInput(context, node, 0);
  auto* output = tflite::micro::GetEvalOutput(context, node, 0);
  if (bert_vector::Quantize(input->data.f, output->data.int8,
                            tflite::micro::GetTensorShape(input).FlatSize(),
                            data.breakpoints, data.reference.quantization_params.scale))
    return kTfLiteOk;
#endif
  return EvalQuantizeReference(context, node);
}

}  // namespace

TfLiteRegistration Register_QUANTIZE() {
  return tflite::micro::RegisterOp(Init, Prepare, Eval);
}

}  // namespace tflite
