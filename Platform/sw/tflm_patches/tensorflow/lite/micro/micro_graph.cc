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

#include "tensorflow/lite/micro/micro_graph.h"

#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/compatibility.h"
#include "tensorflow/lite/micro/flatbuffer_utils.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_profiler.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace tflite {
namespace {

enum PruneAction : uint8_t { kInvoke = 0, kSkip = 1, kFillConstant = 2 };

// Only pure operators may be removed when their outputs are no longer read.
bool CanSkipUnusedOperator(int builtin_code) {
  switch (builtin_code) {
    case BuiltinOperator_FULLY_CONNECTED:
    case BuiltinOperator_BATCH_MATMUL:
    case BuiltinOperator_RESHAPE:
    case BuiltinOperator_TRANSPOSE:
      return true;
    default:
      return false;
  }
}

// Use the same integer formula as reference_integer_ops::MulElementwise.
// Exhausting all 256 INT8 inputs proves the output is input-independent;
// it does not assume anything about the five public input samples.
bool ConstantInt8Mul(const Model* model, const SubGraph* graph,
                     const Operator* op, const OpDataMul* data,
                     int8_t* constant_value) {
  if (!data || !op->inputs() || op->inputs()->size() != 2 ||
      !op->outputs() || op->outputs()->size() != 1) return false;
  const int out_id = op->outputs()->Get(0);
  if (out_id < 0 || graph->tensors()->Get(out_id)->type() != TensorType_INT8)
    return false;

  for (int scalar_input = 0; scalar_input < 2; ++scalar_input) {
    const int scalar_id = op->inputs()->Get(scalar_input);
    const int other_id = op->inputs()->Get(1 - scalar_input);
    if (scalar_id < 0 || other_id < 0) continue;
    const Tensor* scalar = graph->tensors()->Get(scalar_id);
    const Tensor* other = graph->tensors()->Get(other_id);
    if (scalar->type() != TensorType_INT8 ||
        other->type() != TensorType_INT8 || scalar->is_variable()) continue;
    size_t scalar_elements = 1;
    if (scalar->shape()) {
      for (unsigned d = 0; d < scalar->shape()->size(); ++d)
        scalar_elements *= scalar->shape()->Get(d);
    }
    const Buffer* buffer = model->buffers()->Get(scalar->buffer());
    if (scalar_elements != 1 || !buffer->data() ||
        buffer->data()->size() != 1) continue;

    const int32_t scalar_value =
        static_cast<int8_t>(buffer->data()->Get(0));
    int32_t first_output = 0;
    bool all_equal = true;
    for (int32_t x = -128; x <= 127; ++x) {
      const int32_t a = (scalar_input == 0 ? scalar_value : x) -
                        data->input1_zero_point;
      const int32_t b = (scalar_input == 1 ? scalar_value : x) -
                        data->input2_zero_point;
      int32_t y = data->output_zero_point + MultiplyByQuantizedMultiplier(
          a * b, data->output_multiplier, data->output_shift);
      if (y < data->output_activation_min) y = data->output_activation_min;
      if (y > data->output_activation_max) y = data->output_activation_max;
      if (x == -128) first_output = y;
      else if (y != first_output) { all_equal = false; break; }
    }
    if (all_equal) {
      *constant_value = static_cast<int8_t>(first_output);
      return true;
    }
  }
  return false;
}

const char* OpNameFromRegistration(const TfLiteRegistration* registration) {
  if (registration->builtin_code == BuiltinOperator_CUSTOM) {
    return registration->custom_name;
  } else {
    return EnumNameBuiltinOperator(BuiltinOperator(registration->builtin_code));
  }
}

}  // namespace

MicroGraph::MicroGraph(TfLiteContext* context, const Model* model,
                       MicroAllocator* allocator,
                       MicroResourceVariables* resource_variables)
    : context_(context),
      model_(model),
      allocator_(allocator),
      current_subgraph_index_(0),
      resource_variables_(resource_variables) {
  if (model != nullptr) {
    subgraphs_ = model->subgraphs();
  }
}

MicroGraph::~MicroGraph() {}

TfLiteStatus MicroGraph::InitSubgraphs() {
  int previous_subgraph_idx = current_subgraph_index_;

  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    current_subgraph_index_ = subgraph_idx;
    uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
    for (size_t i = 0; i < operators_size; ++i) {
      TfLiteNode* node =
          &(subgraph_allocations_[subgraph_idx].node_and_registrations[i].node);
      const TfLiteRegistration* registration =
          subgraph_allocations_[subgraph_idx]
              .node_and_registrations[i]
              .registration;
      size_t init_data_size;
      const char* init_data;
      if (registration->builtin_code == BuiltinOperator_CUSTOM) {
        init_data = reinterpret_cast<const char*>(node->custom_initial_data);
        init_data_size = node->custom_initial_data_size;
      } else {
        init_data = reinterpret_cast<const char*>(node->builtin_data);
        init_data_size = 0;
      }
      if (registration->init) {
        node->user_data =
            registration->init(context_, init_data, init_data_size);
      }
    }
  }
  current_subgraph_index_ = previous_subgraph_idx;

  return kTfLiteOk;
}

TfLiteStatus MicroGraph::PrepareSubgraphs() {
  int previous_subgraph_idx = current_subgraph_index_;

  prune_plans_ = static_cast<PrunePlan*>(context_->AllocatePersistentBuffer(
      context_, sizeof(PrunePlan) * subgraphs_->size()));
  TF_LITE_ENSURE(context_, prune_plans_ != nullptr);
  memset(prune_plans_, 0, sizeof(PrunePlan) * subgraphs_->size());

  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    current_subgraph_index_ = subgraph_idx;
    uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
    for (size_t i = 0; i < operators_size; ++i) {
      TfLiteNode* node =
          &(subgraph_allocations_[subgraph_idx].node_and_registrations[i].node);
      const TfLiteRegistration* registration =
          subgraph_allocations_[subgraph_idx]
              .node_and_registrations[i]
              .registration;
      if (registration->prepare != nullptr) {
        TfLiteStatus prepare_status = registration->prepare(context_, node);
        if (prepare_status != kTfLiteOk) {
          MicroPrintf("Node %s (number %df) failed to prepare with status %d",
                      OpNameFromRegistration(registration), i, prepare_status);
          return kTfLiteError;
        }
      }
      allocator_->FinishPrepareNodeAllocations(/*node_id=*/i);
    }
    TF_LITE_ENSURE_STATUS(BuildPrunePlan(subgraph_idx));
  }
  current_subgraph_index_ = previous_subgraph_idx;

  return kTfLiteOk;
}

TfLiteStatus MicroGraph::BuildPrunePlan(int subgraph_idx) {
  const SubGraph* graph = subgraphs_->Get(subgraph_idx);
  const size_t op_count = graph->operators()->size();
  const size_t tensor_count = graph->tensors()->size();
  PrunePlan& plan = prune_plans_[subgraph_idx];
  plan.actions = static_cast<uint8_t*>(
      context_->AllocatePersistentBuffer(context_, op_count));
  plan.constant_values = static_cast<int8_t*>(
      context_->AllocatePersistentBuffer(context_, op_count));
  uint8_t* needed = static_cast<uint8_t*>(
      context_->AllocatePersistentBuffer(context_, tensor_count));
  TF_LITE_ENSURE(context_, plan.actions && plan.constant_values && needed);
  memset(plan.actions, kInvoke, op_count);
  memset(needed, 0, tensor_count);

  for (size_t i = 0; i < op_count; ++i) {
    const auto* registration =
        subgraph_allocations_[subgraph_idx].node_and_registrations[i].registration;
    if (registration->builtin_code != BuiltinOperator_MUL) continue;
    const auto* node =
        &subgraph_allocations_[subgraph_idx].node_and_registrations[i].node;
    int8_t value = 0;
    if (ConstantInt8Mul(model_, graph, graph->operators()->Get(i),
                        static_cast<const OpDataMul*>(node->user_data),
                        &value)) {
      plan.actions[i] = kFillConstant;
      plan.constant_values[i] = value;
    }
  }

  for (unsigned j = 0; j < graph->outputs()->size(); ++j) {
    const int id = graph->outputs()->Get(j);
    if (id >= 0) needed[id] = 1;
  }
  for (size_t reverse = op_count; reverse > 0; --reverse) {
    const size_t i = reverse - 1;
    const Operator* op = graph->operators()->Get(i);
    bool output_needed = false;
    for (unsigned j = 0; j < op->outputs()->size(); ++j) {
      const int id = op->outputs()->Get(j);
      if (id >= 0 && needed[id]) output_needed = true;
    }
    const auto* registration =
        subgraph_allocations_[subgraph_idx].node_and_registrations[i].registration;
    if (!output_needed &&
        (plan.actions[i] == kFillConstant ||
         CanSkipUnusedOperator(registration->builtin_code))) {
      plan.actions[i] = kSkip;
      continue;
    }
    if (plan.actions[i] == kFillConstant) continue;
    if (!op->inputs()) continue;
    for (unsigned j = 0; j < op->inputs()->size(); ++j) {
      const int id = op->inputs()->Get(j);
      if (id >= 0) needed[id] = 1;
    }
  }
  return kTfLiteOk;
}

TfLiteStatus MicroGraph::FreeSubgraphs() {
  int previous_subgraph_idx = current_subgraph_index_;

  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    current_subgraph_index_ = subgraph_idx;
    uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
    for (size_t i = 0; i < operators_size; ++i) {
      TfLiteNode* node =
          &(subgraph_allocations_[subgraph_idx].node_and_registrations[i].node);
      const TfLiteRegistration* registration =
          subgraph_allocations_[subgraph_idx]
              .node_and_registrations[i]
              .registration;
      // registration is allocated outside the interpreter, so double check to
      // make sure it's not nullptr;
      if (registration != nullptr && registration->free != nullptr) {
        registration->free(context_, node->user_data);
      }
    }
  }
  current_subgraph_index_ = previous_subgraph_idx;

  return kTfLiteOk;
}

TfLiteStatus MicroGraph::InvokeSubgraph(int subgraph_idx) {
  int previous_subgraph_idx = current_subgraph_index_;
  current_subgraph_index_ = subgraph_idx;

  if (static_cast<size_t>(subgraph_idx) >= subgraphs_->size()) {
    MicroPrintf("Accessing subgraph %d but only %d subgraphs found",
                subgraph_idx, subgraphs_->size());
    return kTfLiteError;
  }
  uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
  for (size_t i = 0; i < operators_size; ++i) {
    const PrunePlan& plan = prune_plans_[subgraph_idx];
    if (plan.actions[i] == kSkip) continue;
    if (plan.actions[i] == kFillConstant) {
      const Operator* op = subgraphs_->Get(subgraph_idx)->operators()->Get(i);
      const int output_id = op->outputs()->Get(0);
      TfLiteEvalTensor* output =
          &subgraph_allocations_[subgraph_idx].tensors[output_id];
      size_t output_bytes = 0;
      TF_LITE_ENSURE_STATUS(TfLiteEvalTensorByteLength(output, &output_bytes));
      memset(output->data.int8, plan.constant_values[i], output_bytes);
      allocator_->ResetTempAllocations();
      continue;
    }
    TfLiteNode* node =
        &(subgraph_allocations_[subgraph_idx].node_and_registrations[i].node);
    const TfLiteRegistration* registration = subgraph_allocations_[subgraph_idx]
                                                 .node_and_registrations[i]
                                                 .registration;

// This ifdef is needed (even though ScopedMicroProfiler itself is a no-op with
// -DTF_LITE_STRIP_ERROR_STRINGS) because the function OpNameFromRegistration is
// only defined for builds with the error strings.
#if !defined(TF_LITE_STRIP_ERROR_STRINGS)
    ScopedMicroProfiler scoped_profiler(
        OpNameFromRegistration(registration),
        reinterpret_cast<MicroProfilerInterface*>(context_->profiler));
#endif

    TFLITE_DCHECK(registration->invoke);
    TfLiteStatus invoke_status = registration->invoke(context_, node);

    // All TfLiteTensor structs used in the kernel are allocated from temp
    // memory in the allocator. This creates a chain of allocations in the
    // temp section. The call below resets the chain of allocations to
    // prepare for the next call.
    allocator_->ResetTempAllocations();

    if (invoke_status == kTfLiteError) {
      MicroPrintf("Node %s (number %d) failed to invoke with status %d",
                  OpNameFromRegistration(registration), i, invoke_status);
      return kTfLiteError;
    } else if (invoke_status != kTfLiteOk) {
      return invoke_status;
    }
  }
  current_subgraph_index_ = previous_subgraph_idx;
  return kTfLiteOk;
}

TfLiteStatus MicroGraph::ResetVariableTensors() {
  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    const SubGraph* subgraph = (*subgraphs_)[subgraph_idx];
    for (size_t i = 0; i < subgraph->tensors()->size(); ++i) {
      auto* tensor = subgraph->tensors()->Get(i);
      if (tensor->is_variable()) {
        size_t buffer_size;
        TF_LITE_ENSURE_STATUS(TfLiteEvalTensorByteLength(
            &subgraph_allocations_[subgraph_idx].tensors[i], &buffer_size));

        int value = 0;
        if (tensor->type() == tflite::TensorType_INT8) {
          value = tensor->quantization()->zero_point()->Get(0);
        }
        memset(subgraph_allocations_[subgraph_idx].tensors[i].data.raw, value,
               buffer_size);
      }
    }
  }
  if (resource_variables_ != nullptr) {
    resource_variables_->ResetAll();
  }

  return kTfLiteOk;
}

int MicroGraph::NumSubgraphs() { return model_->subgraphs()->size(); }

void MicroGraph::SetSubgraphAllocations(
    SubgraphAllocations* subgraph_allocations) {
  subgraph_allocations_ = subgraph_allocations;
}

size_t MicroGraph::NumSubgraphInputs(int subgraph_idx) {
  return model_->subgraphs()->Get(subgraph_idx)->inputs()->size();
}

TfLiteEvalTensor* MicroGraph::GetSubgraphInput(int subgraph_idx,
                                               int input_idx) {
  int tensor_idx =
      model_->subgraphs()->Get(subgraph_idx)->inputs()->Get(input_idx);
  return &subgraph_allocations_[subgraph_idx].tensors[tensor_idx];
}

size_t MicroGraph::NumSubgraphOutputs(int subgraph_idx) {
  return model_->subgraphs()->Get(subgraph_idx)->outputs()->size();
}

TfLiteEvalTensor* MicroGraph::GetSubgraphOutput(int subgraph_idx,
                                                int output_idx) {
  int tensor_idx =
      model_->subgraphs()->Get(subgraph_idx)->outputs()->Get(output_idx);
  return &subgraph_allocations_[subgraph_idx].tensors[tensor_idx];
}

}  // namespace tflite
