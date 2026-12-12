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

#include "tensorflow/lite/kernels/internal/reference/add.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/kernels/op_macros.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/aaml_ew.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_log.h"
#include <string.h>

namespace tflite {

namespace {
struct AddDataWithPairLut {
  OpDataAdd op;
  const int8_t* pair_lut;
};

// Tables are built during Prepare, outside the timed Invoke. A fixed cap
// bounds DDR use; unmatched nodes retain the existing exact fast path.
constexpr int kMaxPairLuts = 40;
int8_t pair_luts[kMaxPairLuts][65536];
struct PairKey { int32_t v[12]; };
PairKey pair_keys[kMaxPairLuts];
int pair_lut_count;

bool SameShape(const TfLiteTensor* a, const TfLiteTensor* b) {
  if (a->dims->size != b->dims->size) return false;
  for (int i = 0; i < a->dims->size; ++i)
    if (a->dims->data[i] != b->dims->data[i]) return false;
  return true;
}
bool FullOrColumnShape(const TfLiteTensor* in, const TfLiteTensor* out) {
  if (SameShape(in, out)) return true;
  if (in->dims->size != out->dims->size || in->dims->size < 1) return false;
  const int last = in->dims->size - 1;
  if (in->dims->data[last] != out->dims->data[last]) return false;
  for (int i = 0; i < last; ++i)
    if (in->dims->data[i] != 1) return false;
  return true;
}
struct PairLookup {
  const int8_t* table;
  inline int8_t operator()(int8_t x, int8_t y) const {
    return table[(uint16_t(uint8_t(x)) << 8) | uint8_t(y)];
  }
};
}  // namespace

void EvalAdd(TfLiteContext* context, TfLiteNode* node, TfLiteAddParams* params,
             const OpDataAdd* data, const TfLiteEvalTensor* input1,
             const TfLiteEvalTensor* input2, TfLiteEvalTensor* output) {
  tflite::ArithmeticParams op_params;
  SetActivationParams(data->output_activation_min_f32,
                      data->output_activation_max_f32, &op_params);
  if (data->requires_broadcast) {
    reference_ops::BroadcastAdd4DSlow(
        op_params, tflite::micro::GetTensorShape(input1),
        tflite::micro::GetTensorData<float>(input1),
        tflite::micro::GetTensorShape(input2),
        tflite::micro::GetTensorData<float>(input2),
        tflite::micro::GetTensorShape(output),
        tflite::micro::GetTensorData<float>(output));
  } else {
    reference_ops::Add(op_params, tflite::micro::GetTensorShape(input1),
                       tflite::micro::GetTensorData<float>(input1),
                       tflite::micro::GetTensorShape(input2),
                       tflite::micro::GetTensorData<float>(input2),
                       tflite::micro::GetTensorShape(output),
                       tflite::micro::GetTensorData<float>(output));
  }
}

TfLiteStatus EvalAddQuantized(TfLiteContext* context, TfLiteNode* node,
                              TfLiteAddParams* params, const OpDataAdd* data,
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
      const auto* extra = reinterpret_cast<const AddDataWithPairLut*>(data);
      const auto s1 = tflite::micro::GetTensorShape(input1);
      const auto s2 = tflite::micro::GetTensorShape(input2);
      const auto so = tflite::micro::GetTensorShape(output);
      if (!aaml_ew::Disabled() && !aaml_ew::GetState().pair_lut_disabled &&
          (!need_broadcast ||
           !aaml_ew::GetState().add_column_pair_lut_disabled) &&
          extra->pair_lut) {
        const PairLookup lookup = {extra->pair_lut};
        if (aaml_ew::Run(s1, tflite::micro::GetTensorData<int8_t>(input1),
                         s2, tflite::micro::GetTensorData<int8_t>(input2),
                         so, tflite::micro::GetTensorData<int8_t>(output),
                         lookup)) {
          ++aaml_ew::Hits()[0];
          ++aaml_ew::GetState().pair_lut_hits;
          break;
        }
      }
      if (aaml_ew::TryAddSub(op_params, /*sub=*/false,
                             tflite::micro::GetTensorShape(input1),
                             tflite::micro::GetTensorData<int8_t>(input1),
                             tflite::micro::GetTensorShape(input2),
                             tflite::micro::GetTensorData<int8_t>(input2),
                             tflite::micro::GetTensorShape(output),
                             tflite::micro::GetTensorData<int8_t>(output))) {
        break;
      }
      if (need_broadcast) {
        reference_integer_ops::BroadcastAdd4DSlow(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int8_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int8_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int8_t>(output));
      } else {
        reference_integer_ops::Add(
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
        reference_ops::BroadcastAdd4DSlow(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int16_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int16_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int16_t>(output));
      } else {
        reference_ops::Add(op_params, tflite::micro::GetTensorShape(input1),
                           tflite::micro::GetTensorData<int16_t>(input1),
                           tflite::micro::GetTensorShape(input2),
                           tflite::micro::GetTensorData<int16_t>(input2),
                           tflite::micro::GetTensorShape(output),
                           tflite::micro::GetTensorData<int16_t>(output),
                           false);
      }
      break;
    }
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  TfLiteTypeGetName(output->type), output->type);
      return kTfLiteError;
  }

  return kTfLiteOk;
}

void* AddInit(TfLiteContext* context, const char* buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  auto* data = static_cast<AddDataWithPairLut*>(
      context->AllocatePersistentBuffer(context, sizeof(AddDataWithPairLut)));
  if (data) data->pair_lut = nullptr;
  return data;
}

TfLiteStatus AddPreparePairLut(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_STATUS(AddPrepare(context, node));
  auto* data = static_cast<AddDataWithPairLut*>(node->user_data);
  auto* micro_context = tflite::GetMicroContext(context);
  TfLiteTensor* x = micro_context->AllocateTempInputTensor(node, kAddInputTensor1);
  TfLiteTensor* y = micro_context->AllocateTempInputTensor(node, kAddInputTensor2);
  TfLiteTensor* out = micro_context->AllocateTempOutputTensor(node, kAddOutputTensor);
  if (x && y && out && x->type == kTfLiteInt8 && y->type == kTfLiteInt8 &&
      out->type == kTfLiteInt8 && FullOrColumnShape(x, out) &&
      FullOrColumnShape(y, out) &&
      out->bytes >= 1024 && data->op.output_shift <= 0) {
    tflite::ArithmeticParams p;
    p.left_shift = data->op.left_shift;
    p.input1_offset = data->op.input1_offset;
    p.input1_multiplier = data->op.input1_multiplier;
    p.input1_shift = data->op.input1_shift;
    p.input2_offset = data->op.input2_offset;
    p.input2_multiplier = data->op.input2_multiplier;
    p.input2_shift = data->op.input2_shift;
    p.output_offset = data->op.output_offset;
    p.output_multiplier = data->op.output_multiplier;
    p.output_shift = data->op.output_shift;
    p.quantized_activation_min = data->op.output_activation_min;
    p.quantized_activation_max = data->op.output_activation_max;
    const PairKey key = {{p.left_shift, p.input1_offset, p.input1_multiplier,
                          p.input1_shift, p.input2_offset, p.input2_multiplier,
                          p.input2_shift, p.output_offset, p.output_multiplier,
                          p.output_shift, p.quantized_activation_min,
                          p.quantized_activation_max}};
    int slot = 0;
    for (; slot < pair_lut_count; ++slot)
      if (memcmp(&pair_keys[slot], &key, sizeof(key)) == 0) break;
    if (slot == pair_lut_count && pair_lut_count < kMaxPairLuts) {
      pair_keys[slot] = key;
      auto& f = aaml_ew::AddSubScratch();
      f.Init(p, false);
      int8_t* table = pair_luts[pair_lut_count++];
      for (int a = 0; a < 256; ++a)
        for (int b = 0; b < 256; ++b)
          table[(a << 8) | b] = f(static_cast<int8_t>(a), static_cast<int8_t>(b));
    }
    if (slot < pair_lut_count) data->pair_lut = pair_luts[slot];
  }
  if (x) micro_context->DeallocateTempTfLiteTensor(x);
  if (y) micro_context->DeallocateTempTfLiteTensor(y);
  if (out) micro_context->DeallocateTempTfLiteTensor(out);
  return kTfLiteOk;
}

TfLiteStatus AddEval(TfLiteContext* context, TfLiteNode* node) {
  auto* params = reinterpret_cast<TfLiteAddParams*>(node->builtin_data);

  TFLITE_DCHECK(node->user_data != nullptr);
  const OpDataAdd* data = static_cast<const OpDataAdd*>(node->user_data);

  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kAddInputTensor1);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kAddInputTensor2);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kAddOutputTensor);

  if (output->type == kTfLiteFloat32) {
    EvalAdd(context, node, params, data, input1, input2, output);
  } else if (output->type == kTfLiteInt8 || output->type == kTfLiteInt16) {
    TF_LITE_ENSURE_OK(context, EvalAddQuantized(context, node, params, data,
                                                input1, input2, output));
  } else {
    MicroPrintf("Type %s (%d) not supported.", TfLiteTypeGetName(output->type),
                output->type);
    return kTfLiteError;
  }

  return kTfLiteOk;
}

TfLiteRegistration Register_ADD() {
  return tflite::micro::RegisterOp(AddInit, AddPreparePairLut, AddEval);
}

}  // namespace tflite
