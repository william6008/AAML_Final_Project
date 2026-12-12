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

#include "tensorflow/lite/micro/kernels/sub.h"
#include "tensorflow/lite/micro/kernels/aaml_ew.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/add.h"
#include "tensorflow/lite/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/kernels/op_macros.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"
#include <string.h>

namespace tflite {

namespace {
struct SubDataWithPairLut {
  OpDataSub op;
  const int8_t* pair_lut;
};
constexpr int kMaxSubPairLuts = 24;
int8_t sub_pair_luts[kMaxSubPairLuts][65536];
struct SubPairKey { int32_t v[12]; };
SubPairKey sub_pair_keys[kMaxSubPairLuts];
int sub_pair_count;
struct PairLookup {
  const int8_t* table;
  inline int8_t operator()(int8_t x, int8_t y) const {
    return table[(uint16_t(uint8_t(x)) << 8) | uint8_t(y)];
  }
};
}  // namespace

void* SubInit(TfLiteContext* context, const char* buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  auto* data = static_cast<SubDataWithPairLut*>(
      context->AllocatePersistentBuffer(context, sizeof(SubDataWithPairLut)));
  if (data) data->pair_lut = nullptr;
  return data;
}

TfLiteStatus SubPreparePairLut(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_STATUS(SubPrepare(context, node));
  auto* data = static_cast<SubDataWithPairLut*>(node->user_data);
  auto* micro_context = tflite::GetMicroContext(context);
  TfLiteTensor* out =
      micro_context->AllocateTempOutputTensor(node, kSubOutputTensor);
  if (out && out->type == kTfLiteInt8 && out->bytes >= 1024 &&
      data->op.output_shift <= 0) {
    const OpDataSub& d = data->op;
    const SubPairKey key = {{d.left_shift, d.input1_offset,
                             d.input1_multiplier, d.input1_shift,
                             d.input2_offset, d.input2_multiplier,
                             d.input2_shift, d.output_offset,
                             d.output_multiplier, d.output_shift,
                             d.output_activation_min,
                             d.output_activation_max}};
    int slot = 0;
    for (; slot < sub_pair_count; ++slot)
      if (memcmp(&sub_pair_keys[slot], &key, sizeof(key)) == 0) break;
    if (slot == sub_pair_count && sub_pair_count < kMaxSubPairLuts) {
      sub_pair_keys[slot] = key;
      tflite::ArithmeticParams p = {};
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
      p.quantized_activation_min = d.output_activation_min;
      p.quantized_activation_max = d.output_activation_max;
      auto& f = aaml_ew::AddSubScratch();
      f.Init(p, true);
      int8_t* table = sub_pair_luts[sub_pair_count++];
      for (int a = 0; a < 256; ++a)
        for (int b = 0; b < 256; ++b)
          table[(a << 8) | b] = f(static_cast<int8_t>(a), static_cast<int8_t>(b));
    }
    if (slot < sub_pair_count) data->pair_lut = sub_pair_luts[slot];
  }
  if (out) micro_context->DeallocateTempTfLiteTensor(out);
  return kTfLiteOk;
}

void EvalSub(TfLiteContext* context, TfLiteNode* node, TfLiteSubParams* params,
             const OpDataSub* data, const TfLiteEvalTensor* input1,
             const TfLiteEvalTensor* input2, TfLiteEvalTensor* output) {
  float output_activation_min, output_activation_max;
  CalculateActivationRange(params->activation, &output_activation_min,
                           &output_activation_max);
  tflite::ArithmeticParams op_params;
  SetActivationParams(output_activation_min, output_activation_max, &op_params);
  if (data->requires_broadcast) {
    tflite::reference_ops::BroadcastSubSlow(
        op_params, tflite::micro::GetTensorShape(input1),
        tflite::micro::GetTensorData<float>(input1),
        tflite::micro::GetTensorShape(input2),
        tflite::micro::GetTensorData<float>(input2),
        tflite::micro::GetTensorShape(output),
        tflite::micro::GetTensorData<float>(output));
  } else {
    tflite::reference_ops::SubWithActivation(
        op_params, tflite::micro::GetTensorShape(input1),
        tflite::micro::GetTensorData<float>(input1),
        tflite::micro::GetTensorShape(input2),
        tflite::micro::GetTensorData<float>(input2),
        tflite::micro::GetTensorShape(output),
        tflite::micro::GetTensorData<float>(output));
  }
}

TfLiteStatus EvalSubQuantized(TfLiteContext* context, TfLiteNode* node,
                              TfLiteSubParams* params, const OpDataSub* data,
                              const TfLiteEvalTensor* input1,
                              const TfLiteEvalTensor* input2,
                              TfLiteEvalTensor* output) {
  tflite::ArithmeticParams op_params;
  op_params.left_shift = data->left_shift;
  op_params.input1_offset = data->input1_offset;
  op_params.input1_multiplier = data->input1_multiplier;
  op_params.input1_shift = data->input1_shift;
  op_params.input2_offset = data->input2_offset;
  op_params.input2_multiplier = data->input2_multiplier;
  op_params.input2_shift = data->input2_shift;
  op_params.output_offset = data->output_offset;
  op_params.output_multiplier = data->output_multiplier;
  op_params.output_shift = data->output_shift;
  SetActivationParams(data->output_activation_min, data->output_activation_max,
                      &op_params);
  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      tflite::micro::GetTensorShape(input1),
      tflite::micro::GetTensorShape(input2), &op_params);

  switch (output->type) {
    case kTfLiteInt8: {
      const auto* extra = reinterpret_cast<const SubDataWithPairLut*>(data);
      if (!aaml_ew::Disabled() && !aaml_ew::GetState().pair_lut_disabled &&
          !aaml_ew::GetState().sub_pair_lut_disabled && extra->pair_lut) {
        const PairLookup lookup = {extra->pair_lut};
        if (aaml_ew::Run(tflite::micro::GetTensorShape(input1),
                         tflite::micro::GetTensorData<int8_t>(input1),
                         tflite::micro::GetTensorShape(input2),
                         tflite::micro::GetTensorData<int8_t>(input2),
                         tflite::micro::GetTensorShape(output),
                         tflite::micro::GetTensorData<int8_t>(output), lookup)) {
          ++aaml_ew::Hits()[0];
          ++aaml_ew::GetState().sub_pair_lut_hits;
          break;
        }
      }
      if (aaml_ew::TryAddSub(op_params, /*sub=*/true,
                             tflite::micro::GetTensorShape(input1),
                             tflite::micro::GetTensorData<int8_t>(input1),
                             tflite::micro::GetTensorShape(input2),
                             tflite::micro::GetTensorData<int8_t>(input2),
                             tflite::micro::GetTensorShape(output),
                             tflite::micro::GetTensorData<int8_t>(output))) {
        break;
      }
      if (need_broadcast) {
        tflite::reference_ops::BroadcastQuantSubSlow(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int8_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int8_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int8_t>(output));
      } else {
        tflite::reference_ops::Sub(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int8_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int8_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int8_t>(output));
      }
      break;
    }
    case kTfLiteInt16: {
      if (need_broadcast) {
        tflite::reference_ops::BroadcastQuantSubSlow(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int16_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int16_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int16_t>(output));
      } else {
        tflite::reference_ops::Sub(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int16_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int16_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int16_t>(output));
      }
      break;
    }
    default:
      MicroPrintf("Quantized type %s not currently supported.",
                  TfLiteTypeGetName(output->type));
      return kTfLiteError;
  }
  return kTfLiteOk;
}

TfLiteStatus SubEval(TfLiteContext* context, TfLiteNode* node) {
  auto* params = reinterpret_cast<TfLiteSubParams*>(node->builtin_data);

  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kSubInputTensor1);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kSubInputTensor2);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kSubOutputTensor);

  TFLITE_DCHECK(node->user_data != nullptr);
  const OpDataSub& data = *(static_cast<const OpDataSub*>(node->user_data));

  if (output->type == kTfLiteFloat32) {
    EvalSub(context, node, params, &data, input1, input2, output);
  } else if (output->type == kTfLiteInt8 || output->type == kTfLiteInt16) {
    TF_LITE_ENSURE_OK(context, EvalSubQuantized(context, node, params, &data,
                                                input1, input2, output));
  } else {
    MicroPrintf("Type %s (%d) not supported.", TfLiteTypeGetName(output->type),
                output->type);
    return kTfLiteError;
  }

  return kTfLiteOk;
}

TfLiteRegistration Register_SUB() {
  return tflite::micro::RegisterOp(SubInit, SubPreparePairLut, SubEval);
}

}  // namespace tflite
