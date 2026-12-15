/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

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
#include "tensorflow/lite/kernels/internal/cppmath.h"

#include "tensorflow/lite/kernels/internal/reference/reduce.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mean.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/micro_utils.h"

namespace tflite {

void* InitReduce(TfLiteContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpDataReduce));
}

TfLiteStatus PrepareMax(TfLiteContext* context, TfLiteNode* node) {
  return PrepareMaxHelper(context, node,
                          static_cast<OpDataReduce*>(node->user_data));
}

TfLiteStatus PrepareMeanOrSum(TfLiteContext* context, TfLiteNode* node) {
  return PrepareMeanOrSumHelper(context, node,
                                static_cast<OpDataReduce*>(node->user_data));
}

TfLiteStatus EvalMean(TfLiteContext* context, TfLiteNode* node) {
  return EvalMeanHelper(context, node,
                        static_cast<OpDataReduce*>(node->user_data));
}

TfLiteStatus EvalMax(TfLiteContext* context, TfLiteNode* node) {
  OpDataReduce* op_data = static_cast<OpDataReduce*>(node->user_data);
  return EvalMaxHelper(context, node, op_data);
}

TfLiteStatus EvalSum(TfLiteContext* context, TfLiteNode* node) {
  return EvalSumHelper(context, node,
                       static_cast<OpDataReduce*>(node->user_data));
}

namespace {

struct MeanWithThresholds {
  OpDataReduce params;
  const int32_t* thresholds;
  int cols;
};

void* MeanInit(TfLiteContext* context, const char*, size_t) {
  return context->AllocatePersistentBuffer(context, sizeof(MeanWithThresholds));
}

TfLiteStatus MeanPrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_STATUS(PrepareMeanOrSum(context, node));
  auto& data = *static_cast<MeanWithThresholds*>(node->user_data);
  data.thresholds = nullptr;
#if defined(__riscv)
  const auto* input = tflite::micro::GetEvalInput(context, node, 0);
  const auto* axis = tflite::micro::GetEvalInput(context, node, 1);
  const auto shape = tflite::micro::GetTensorShape(input);
  if (input->type == kTfLiteInt8 && shape.DimensionsCount() > 0 &&
      data.params.num_axis == 1 && data.params.input_scale > 0.0f &&
      data.params.output_scale > 0.0f &&
      (data.params.input_scale != data.params.output_scale ||
       data.params.input_zp != data.params.output_zp)) {
    const int rank = shape.DimensionsCount();
    const int axis_value = axis->data.i32[0];
    const int cols = shape.Dims(rank - 1);
    if ((axis_value == -1 || axis_value == rank - 1) && cols > 0 && cols <= 65535) {
      void* memory = context->AllocatePersistentBuffer(context, 2047);
      if (memory != nullptr) {
        auto* table = reinterpret_cast<int32_t*>(
            (reinterpret_cast<uintptr_t>(memory) + 1023u) & ~uintptr_t{1023});
        const float scale = data.params.input_scale / data.params.output_scale;
        const float bias = -data.params.input_zp * scale;
        for (int q = -127; q <= 127; ++q) {
          int lo = -128 * cols, hi = 127 * cols + 1;
          while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            const float average = static_cast<float>(mid) / static_cast<float>(cols);
            const float quantized = TfLiteRound(average * scale + bias) + data.params.output_zp;
            if (quantized >= q) hi = mid;
            else lo = mid + 1;
          }
          table[q + 128] = lo;
        }
        table[0] = -128 * cols;
        data.cols = cols;
        data.thresholds = table;
      }
    }
  }
#endif
  return kTfLiteOk;
}

TfLiteStatus VectorMeanEval(TfLiteContext* context, TfLiteNode* node) {
#if defined(__riscv)
  const auto& data = *static_cast<const MeanWithThresholds*>(node->user_data);
  if (data.thresholds != nullptr) {
    const auto* input = tflite::micro::GetEvalInput(context, node, 0);
    const auto* axis = tflite::micro::GetEvalInput(context, node, 1);
    auto* output = tflite::micro::GetEvalOutput(context, node, 0);
    const auto shape = tflite::micro::GetTensorShape(input);
    const int rank = shape.DimensionsCount();
    if (rank > 0 && shape.Dims(rank - 1) == data.cols &&
        (axis->data.i32[0] == -1 || axis->data.i32[0] == rank - 1) &&
        bert_vector::Mean(input->data.int8, output->data.int8,
                          shape.FlatSize() / data.cols, data.cols, data.thresholds))
      return kTfLiteOk;
  }
#endif
  return EvalMean(context, node);
}

}  // namespace

TfLiteRegistration Register_MEAN() {
  return tflite::micro::RegisterOp(MeanInit, MeanPrepare, VectorMeanEval);
}

TfLiteRegistration Register_REDUCE_MAX() {
  return tflite::micro::RegisterOp(InitReduce, PrepareMax, EvalMax);
}
/*
TfLiteRegistration Register_SUM() {
  return tflite::micro::RegisterOp(InitReduce, PrepareMeanOrSum, EvalSum);
}
*/
TfLiteRegistration Register_SUM() {
  return {/*init=*/InitReduce,
          /*free=*/nullptr,
          /*prepare=*/PrepareMeanOrSum,
          /*invoke=*/EvalSum,
          /*profiling_string=*/nullptr,
          /*builtin_code=*/0,
          /*custom_name=*/nullptr,
          /*version=*/0};
}


}  // namespace tflite
