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

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/mul.h"
#include "tensorflow/lite/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/kernels/aaml_ew.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include <string.h>

namespace tflite {

namespace {
struct MulDataWithPairLut {
  OpDataMul op;
  const int8_t* pair_lut;
};
constexpr int kMaxMulPairLuts = 48;
int8_t mul_pair_luts[kMaxMulPairLuts][65536];
struct MulPairKey { int32_t v[7]; };
MulPairKey mul_pair_keys[kMaxMulPairLuts];
int mul_pair_count;

struct PairLookup {
  const int8_t* table;
  inline int8_t operator()(int8_t x, int8_t y) const {
    return table[(uint16_t(uint8_t(x)) << 8) | uint8_t(y)];
  }
};
bool FullOrRowMulShape(const TfLiteTensor* in, const TfLiteTensor* out) {
  if (in->dims->size != out->dims->size || in->dims->size < 1) return false;
  const int last = in->dims->size - 1;
  for (int i = 0; i < last; ++i)
    if (in->dims->data[i] != out->dims->data[i]) return false;
  return in->dims->data[last] == out->dims->data[last] ||
         in->dims->data[last] == 1;
}
}  // namespace

const int kMulInput1Tensor = 0;
const int kMulInput2Tensor = 1;
const int kMulOutputTensor = 0;

void* MulInit(TfLiteContext* context, const char* buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  auto* data = static_cast<MulDataWithPairLut*>(
      context->AllocatePersistentBuffer(context, sizeof(MulDataWithPairLut)));
  if (data) data->pair_lut = nullptr;
  return data;
}

TfLiteStatus CalculateOpDataMul(TfLiteContext* context, TfLiteNode* node,
                                TfLiteMulParams* params, OpDataMul* data) {
  MicroContext* micro_context = GetMicroContext(context);

  TfLiteTensor* input1 =
      micro_context->AllocateTempInputTensor(node, kMulInput1Tensor);
  TF_LITE_ENSURE(context, input1 != nullptr);
  TfLiteTensor* input2 =
      micro_context->AllocateTempInputTensor(node, kMulInput2Tensor);
  TF_LITE_ENSURE(context, input2 != nullptr);
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kMulOutputTensor);
  TF_LITE_ENSURE(context, output != nullptr);

  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  TF_LITE_ENSURE_TYPES_EQ(context, input1->type, input2->type);

  if (output->type == kTfLiteInt8) {
    TF_LITE_ENSURE_STATUS(CalculateActivationRangeQuantized(
        context, params->activation, output, &data->output_activation_min,
        &data->output_activation_max));

    double real_multiplier = static_cast<double>(input1->params.scale) *
                             static_cast<double>(input2->params.scale) /
                             static_cast<double>(output->params.scale);
    QuantizeMultiplier(real_multiplier, &data->output_multiplier,
                       &data->output_shift);

    data->input1_zero_point = input1->params.zero_point;
    data->input2_zero_point = input2->params.zero_point;
    data->output_zero_point = output->params.zero_point;
  } else if (output->type == kTfLiteInt32) {
    CalculateActivationRange(params->activation, &data->output_activation_min,
                             &data->output_activation_max);
  } else {
    CalculateActivationRange(params->activation,
                             &data->output_activation_min_f32,
                             &data->output_activation_max_f32);
  }

  micro_context->DeallocateTempTfLiteTensor(input1);
  micro_context->DeallocateTempTfLiteTensor(input2);
  micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

TfLiteStatus MulPrepare(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<TfLiteMulParams*>(node->builtin_data);

  TFLITE_DCHECK(node->user_data != nullptr);
  OpDataMul* data = static_cast<OpDataMul*>(node->user_data);

  TF_LITE_ENSURE_STATUS(CalculateOpDataMul(context, node, params, data));
  auto* extra = static_cast<MulDataWithPairLut*>(node->user_data);
  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* x = micro_context->AllocateTempInputTensor(node, kMulInput1Tensor);
  TfLiteTensor* y = micro_context->AllocateTempInputTensor(node, kMulInput2Tensor);
  TfLiteTensor* out = micro_context->AllocateTempOutputTensor(node, kMulOutputTensor);
  if (x && y && out && x->type == kTfLiteInt8 && y->type == kTfLiteInt8 &&
      out->type == kTfLiteInt8 && FullOrRowMulShape(x, out) &&
      FullOrRowMulShape(y, out) && out->bytes >= 1024) {
    const MulPairKey key = {{data->input1_zero_point,
                             data->input2_zero_point, data->output_zero_point,
                             data->output_multiplier, data->output_shift,
                             data->output_activation_min,
                             data->output_activation_max}};
    int slot = 0;
    for (; slot < mul_pair_count; ++slot)
      if (memcmp(&mul_pair_keys[slot], &key, sizeof(key)) == 0) break;
    if (slot == mul_pair_count && mul_pair_count < kMaxMulPairLuts) {
      mul_pair_keys[slot] = key;
      tflite::ArithmeticParams p = {};
      p.input1_offset = -data->input1_zero_point;
      p.input2_offset = -data->input2_zero_point;
      p.output_offset = data->output_zero_point;
      p.output_multiplier = data->output_multiplier;
      p.output_shift = data->output_shift;
      p.quantized_activation_min = data->output_activation_min;
      p.quantized_activation_max = data->output_activation_max;
      aaml_ew::Mul f;
      f.Init(p);
      int8_t* table = mul_pair_luts[mul_pair_count++];
      for (int a = 0; a < 256; ++a)
        for (int b = 0; b < 256; ++b)
          table[(a << 8) | b] = f(static_cast<int8_t>(a), static_cast<int8_t>(b));
    }
    if (slot < mul_pair_count) extra->pair_lut = mul_pair_luts[slot];
  }
  if (x) micro_context->DeallocateTempTfLiteTensor(x);
  if (y) micro_context->DeallocateTempTfLiteTensor(y);
  if (out) micro_context->DeallocateTempTfLiteTensor(out);
  return kTfLiteOk;
}

TfLiteStatus EvalMulQuantizedReference(TfLiteContext* context, TfLiteNode* node,
                                       const OpDataMul* data,
                                       const TfLiteEvalTensor* input1,
                                       const TfLiteEvalTensor* input2,
                                       TfLiteEvalTensor* output) {
  tflite::ArithmeticParams op_params = {};
  op_params.quantized_activation_min = data->output_activation_min;
  op_params.quantized_activation_max = data->output_activation_max;
  op_params.float_activation_max = data->output_activation_max_f32;
  op_params.input1_offset = -data->input1_zero_point;
  op_params.input2_offset = -data->input2_zero_point;
  op_params.output_offset = data->output_zero_point;
  op_params.output_multiplier = data->output_multiplier;
  op_params.output_shift = data->output_shift;

  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      tflite::micro::GetTensorShape(input1),
      tflite::micro::GetTensorShape(input2), &op_params);

  const auto* extra = reinterpret_cast<const MulDataWithPairLut*>(data);
  if (input1->type == kTfLiteInt8 && !aaml_ew::Disabled() &&
      !aaml_ew::GetState().pair_lut_disabled &&
      !aaml_ew::GetState().mul_pair_lut_disabled && extra->pair_lut &&
      (!need_broadcast ||
       !aaml_ew::GetState().mul_broadcast_pair_lut_disabled)) {
    const PairLookup lookup = {extra->pair_lut};
    if (aaml_ew::Run(tflite::micro::GetTensorShape(input1),
                     tflite::micro::GetTensorData<int8_t>(input1),
                     tflite::micro::GetTensorShape(input2),
                     tflite::micro::GetTensorData<int8_t>(input2),
                     tflite::micro::GetTensorShape(output),
                     tflite::micro::GetTensorData<int8_t>(output), lookup)) {
      ++aaml_ew::Hits()[1];
      ++aaml_ew::GetState().mul_pair_lut_hits;
      return kTfLiteOk;
    }
  }
  if (input1->type == kTfLiteInt8 &&
      aaml_ew::TryMul(op_params, tflite::micro::GetTensorShape(input1),
                      tflite::micro::GetTensorData<int8_t>(input1),
                      tflite::micro::GetTensorShape(input2),
                      tflite::micro::GetTensorData<int8_t>(input2),
                      tflite::micro::GetTensorShape(output),
                      tflite::micro::GetTensorData<int8_t>(output))) {
    return kTfLiteOk;
  }
  if (input1->type == kTfLiteInt8) {
    if (need_broadcast) {
      reference_integer_ops::BroadcastMul4DSlow(
          op_params, tflite::micro::GetTensorShape(input1),
          tflite::micro::GetTensorData<int8_t>(input1),
          tflite::micro::GetTensorShape(input2),
          tflite::micro::GetTensorData<int8_t>(input2),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<int8_t>(output));
    } else {
      reference_integer_ops::Mul(op_params,
                                 tflite::micro::GetTensorShape(input1),
                                 tflite::micro::GetTensorData<int8_t>(input1),
                                 tflite::micro::GetTensorShape(input2),
                                 tflite::micro::GetTensorData<int8_t>(input2),
                                 tflite::micro::GetTensorShape(output),
                                 tflite::micro::GetTensorData<int8_t>(output));
    }
  } else if (input1->type == kTfLiteInt32) {
    if (need_broadcast) {
      reference_ops::BroadcastMul4DSlow(
          op_params, tflite::micro::GetTensorShape(input1),
          tflite::micro::GetTensorData<int32_t>(input1),
          tflite::micro::GetTensorShape(input2),
          tflite::micro::GetTensorData<int32_t>(input2),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<int32_t>(output));
    } else {
      reference_ops::Mul(op_params, tflite::micro::GetTensorShape(input1),
                         tflite::micro::GetTensorData<int32_t>(input1),
                         tflite::micro::GetTensorShape(input2),
                         tflite::micro::GetTensorData<int32_t>(input2),
                         tflite::micro::GetTensorShape(output),
                         tflite::micro::GetTensorData<int32_t>(output));
    }
  } else if (input1->type == kTfLiteInt16) {
    TF_LITE_ENSURE_EQ(context, op_params.input1_offset, 0.0);
    TF_LITE_ENSURE_EQ(context, op_params.input2_offset, 0.0);
    TF_LITE_ENSURE_EQ(context, op_params.output_offset, 0.0);

    if (need_broadcast) {
      reference_integer_ops::BroadcastMul4DSlow(
          op_params, tflite::micro::GetTensorShape(input1),
          tflite::micro::GetTensorData<int16_t>(input1),
          tflite::micro::GetTensorShape(input2),
          tflite::micro::GetTensorData<int16_t>(input2),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<int16_t>(output));
    } else {
      reference_integer_ops::Mul(op_params,
                                 tflite::micro::GetTensorShape(input1),
                                 tflite::micro::GetTensorData<int16_t>(input1),
                                 tflite::micro::GetTensorShape(input2),
                                 tflite::micro::GetTensorData<int16_t>(input2),
                                 tflite::micro::GetTensorShape(output),
                                 tflite::micro::GetTensorData<int16_t>(output));
    }
  }
  return kTfLiteOk;
}

void EvalMulFloatReference(TfLiteContext* context, TfLiteNode* node,
                           TfLiteMulParams* params, const OpDataMul* data,
                           const TfLiteEvalTensor* input1,
                           const TfLiteEvalTensor* input2,
                           TfLiteEvalTensor* output) {
  tflite::ArithmeticParams op_params = {};
  op_params.float_activation_min = data->output_activation_min_f32;
  op_params.float_activation_max = data->output_activation_max_f32;

  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      tflite::micro::GetTensorShape(input1),
      tflite::micro::GetTensorShape(input2), &op_params);

  if (need_broadcast) {
    reference_ops::BroadcastMul4DSlow(
        op_params, tflite::micro::GetTensorShape(input1),
        tflite::micro::GetTensorData<float>(input1),
        tflite::micro::GetTensorShape(input2),
        tflite::micro::GetTensorData<float>(input2),
        tflite::micro::GetTensorShape(output),
        tflite::micro::GetTensorData<float>(output));
  } else {
    reference_ops::Mul(op_params, tflite::micro::GetTensorShape(input1),
                       tflite::micro::GetTensorData<float>(input1),
                       tflite::micro::GetTensorShape(input2),
                       tflite::micro::GetTensorData<float>(input2),
                       tflite::micro::GetTensorShape(output),
                       tflite::micro::GetTensorData<float>(output));
  }
}

}  // namespace tflite
