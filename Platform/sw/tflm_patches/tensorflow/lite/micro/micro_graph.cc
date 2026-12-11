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
#include "tensorflow/lite/micro/aaml_op_profile.h"

// Zero-initialized in BSS (plain aggregate, no constructor): profiling off.
AamlOpProfile g_aaml_op_profile;

namespace tflite {
namespace {

enum PruneAction : uint8_t {
  kInvoke = 0, kSkip = 1, kFillConstant = 2, kFirstRowFC = 3
};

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

bool TensorShapeIs(const Tensor* tensor, int a, int b, int c = -1) {
  const auto* shape = tensor->shape();
  if (!shape || shape->size() != (c < 0 ? 2u : 3u) ||
      shape->Get(0) != a || shape->Get(1) != b) return false;
  return c < 0 || shape->Get(2) == c;
}

bool ConstantInt32Is(const Model* model, const SubGraph* graph, int tensor_id,
                     const int32_t* expected, size_t count) {
  const Tensor* tensor = graph->tensors()->Get(tensor_id);
  if (tensor->type() != TensorType_INT32 || tensor->is_variable()) return false;
  const Buffer* buffer = model->buffers()->Get(tensor->buffer());
  if (!buffer->data() || buffer->data()->size() != count * sizeof(int32_t))
    return false;
  int32_t value;
  for (size_t i = 0; i < count; ++i) {
    memcpy(&value, buffer->data()->Data() + i * sizeof(int32_t),
           sizeof(int32_t));
    if (value != expected[i]) return false;
  }
  return true;
}

// This exact model tail is row-separable up to the final first-row slice.
// Check its topology, tensor shapes, reduction axis and slice parameters at
// Prepare. A changed model takes the ordinary full-row execution path.
bool HasClsOnlyTail(const Model* model, const SubGraph* graph) {
  if (model->subgraphs()->size() != 1 ||
      graph->operators()->size() != 358 || graph->tensors()->size() != 508 ||
      !graph->outputs() || graph->outputs()->size() != 1 ||
      graph->outputs()->Get(0) != 507) return false;

  struct TailOp {
    int code;
    int input_count;
    int inputs[4];
  };
  static const TailOp kTail[] = {
      {BuiltinOperator_ADD, 2, {478, 460}},
      {BuiltinOperator_MEAN, 2, {479, 3}},
      {BuiltinOperator_SQUARED_DIFFERENCE, 2, {479, 480}},
      {BuiltinOperator_MEAN, 2, {481, 3}},
      {BuiltinOperator_ADD, 2, {482, 145}},
      {BuiltinOperator_RSQRT, 1, {483}},
      {BuiltinOperator_MUL, 2, {484, 20}},
      {BuiltinOperator_MUL, 2, {479, 485}},
      {BuiltinOperator_MUL, 2, {480, 485}},
      {BuiltinOperator_SUB, 2, {19, 487}},
      {BuiltinOperator_ADD, 2, {486, 488}},
      {BuiltinOperator_FULLY_CONNECTED, 3, {489, 18, 17}},
      {BuiltinOperator_FULLY_CONNECTED, 3, {490, 16, 15}},
      {BuiltinOperator_ADD, 2, {491, 489}},
      {BuiltinOperator_MEAN, 2, {492, 3}},
      {BuiltinOperator_SQUARED_DIFFERENCE, 2, {492, 493}},
      {BuiltinOperator_MEAN, 2, {494, 3}},
      {BuiltinOperator_ADD, 2, {495, 145}},
      {BuiltinOperator_RSQRT, 1, {496}},
      {BuiltinOperator_MUL, 2, {497, 14}},
      {BuiltinOperator_MUL, 2, {492, 498}},
      {BuiltinOperator_MUL, 2, {493, 498}},
      {BuiltinOperator_SUB, 2, {13, 500}},
      {BuiltinOperator_ADD, 2, {499, 501}},
      {BuiltinOperator_STRIDED_SLICE, 4, {502, 7, 8, 9}},
      {BuiltinOperator_FULLY_CONNECTED, 3, {503, 12, 11}},
      {BuiltinOperator_TANH, 1, {504}},
      {BuiltinOperator_FULLY_CONNECTED, 3, {505, 10, -1}},
      {BuiltinOperator_DEQUANTIZE, 1, {506}},
  };
  for (size_t n = 0; n < sizeof(kTail) / sizeof(kTail[0]); ++n) {
    const Operator* op = graph->operators()->Get(329 + n);
    const auto* code = model->operator_codes()->Get(op->opcode_index());
    if (code->builtin_code() != kTail[n].code || !op->inputs() ||
        op->inputs()->size() != static_cast<unsigned>(kTail[n].input_count) ||
        !op->outputs() || op->outputs()->size() != 1 ||
        op->outputs()->Get(0) != static_cast<int>(479 + n)) return false;
    for (int j = 0; j < kTail[n].input_count; ++j)
      if (op->inputs()->Get(j) != kTail[n].inputs[j]) return false;
  }

  const auto* tensors = graph->tensors();
  if (!TensorShapeIs(tensors->Get(460), 1, 125, 512) ||
      !TensorShapeIs(tensors->Get(478), 125, 512) ||
      !TensorShapeIs(tensors->Get(489), 1, 125, 512) ||
      !TensorShapeIs(tensors->Get(490), 1, 125, 2048) ||
      !TensorShapeIs(tensors->Get(491), 1, 125, 512) ||
      !TensorShapeIs(tensors->Get(502), 1, 125, 512) ||
      !TensorShapeIs(tensors->Get(503), 1, 512) ||
      tensors->Get(490)->type() != TensorType_INT8 ||
      tensors->Get(491)->type() != TensorType_INT8) return false;
  for (int id = 479; id <= 502; ++id) {
    const auto* shape = tensors->Get(id)->shape();
    if (!shape || shape->size() != 3 ||
        shape->Get(0) != 1 || shape->Get(1) != 125) return false;
  }

  const int32_t axis[] = {2};
  const int32_t begin[] = {0, 0, 0};
  const int32_t end[] = {0, 1, 512};
  const int32_t stride[] = {1, 1, 1};
  if (!ConstantInt32Is(model, graph, 3, axis, 1) ||
      !ConstantInt32Is(model, graph, 7, begin, 3) ||
      !ConstantInt32Is(model, graph, 8, end, 3) ||
      !ConstantInt32Is(model, graph, 9, stride, 3)) return false;
  const auto* slice = graph->operators()->Get(353)
                          ->builtin_options_as_StridedSliceOptions();
  return slice && slice->begin_mask() == 5 && slice->end_mask() == 5 &&
         slice->shrink_axis_mask() == 2 && slice->ellipsis_mask() == 0 &&
         slice->new_axis_mask() == 0;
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

  if (subgraph_idx == 0 && HasClsOnlyTail(model_, graph) &&
      plan.actions[340] == kInvoke && plan.actions[341] == kInvoke) {
    for (int n = 0; n < 2; ++n) {
      plan.first_row_fc_shapes[n] = static_cast<TfLiteIntArray*>(
          context_->AllocatePersistentBuffer(
              context_, TfLiteIntArrayGetSizeInBytes(3)));
      if (!plan.first_row_fc_shapes[n]) return kTfLiteOk;
      auto* dims = plan.first_row_fc_shapes[n];
      dims->size = 3;
      dims->data[0] = 1;
      dims->data[1] = 1;
      dims->data[2] = (n == 0 ? 2048 : 512);
    }
    for (int n = 0; n < 26; ++n) {
      const int tensor_id = n == 0 ? 460 : 477 + n;
      TfLiteIntArray* original =
          subgraph_allocations_[subgraph_idx].tensors[tensor_id].dims;
      TfLiteIntArray* first_row = static_cast<TfLiteIntArray*>(
          context_->AllocatePersistentBuffer(
              context_, TfLiteIntArrayGetSizeInBytes(original->size)));
      if (!first_row) return kTfLiteOk;
      memcpy(first_row, original,
             TfLiteIntArrayGetSizeInBytes(original->size));
      first_row->data[tensor_id == 478 ? 0 : 1] = 1;
      plan.cls_tail_original_shapes[n] = original;
      plan.cls_tail_one_row_shapes[n] = first_row;
    }
    plan.cls_tail_one_row_enabled = true;
    plan.actions[340] = kFirstRowFC;
    plan.actions[341] = kFirstRowFC;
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
  const PrunePlan& plan = prune_plans_[subgraph_idx];
  bool cls_tail_shapes_active = false;
  auto set_cls_tail_shapes = [&](bool first_row) {
    for (int n = 0; n < 26; ++n) {
      const int tensor_id = n == 0 ? 460 : 477 + n;
      subgraph_allocations_[subgraph_idx].tensors[tensor_id].dims =
          first_row ? plan.cls_tail_one_row_shapes[n]
                    : plan.cls_tail_original_shapes[n];
    }
    cls_tail_shapes_active = first_row;
  };
  for (size_t i = 0; i < operators_size; ++i) {
    if (i == 329 && plan.cls_tail_one_row_enabled)
      set_cls_tail_shapes(true);
    if (plan.actions[i] == kSkip) {
      if (g_aaml_op_profile.enabled) ++g_aaml_op_profile.nodes_skipped;
      continue;
    }
    if (plan.actions[i] == kFillConstant) {
      if (g_aaml_op_profile.enabled) ++g_aaml_op_profile.nodes_filled;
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
    TfLiteEvalTensor* limited_output = nullptr;
    TfLiteIntArray* original_shape = nullptr;
    if (plan.actions[i] == kFirstRowFC) {
      const Operator* op = subgraphs_->Get(subgraph_idx)->operators()->Get(i);
      const int output_id = op->outputs()->Get(0);
      limited_output = &subgraph_allocations_[subgraph_idx].tensors[output_id];
      original_shape = limited_output->dims;
      limited_output->dims = plan.first_row_fc_shapes[i - 340];
    }
    const bool aaml_prof = g_aaml_op_profile.enabled;
    const uint64_t aaml_prof_start = aaml_prof ? aaml_prof_now() : 0;
    TfLiteStatus invoke_status = registration->invoke(context_, node);
    if (aaml_prof) {
      const uint64_t dt = aaml_prof_now() - aaml_prof_start;
      const int code = registration->builtin_code;
      if (code >= 0 && code < kAamlProfMaxOpCodes) {
        g_aaml_op_profile.op_cycles[code] += dt;
        ++g_aaml_op_profile.op_calls[code];
      }
      if (i < static_cast<size_t>(kAamlProfMaxNodes)) {
        g_aaml_op_profile.node_cycles[i] += dt;
        g_aaml_op_profile.node_code[i] = static_cast<uint16_t>(code);
        const Operator* prof_op =
            subgraphs_->Get(subgraph_idx)->operators()->Get(i);
        const TfLiteEvalTensor* prof_out =
            &subgraph_allocations_[subgraph_idx]
                 .tensors[prof_op->outputs()->Get(0)];
        uint32_t elems = 1;
        for (int d = 0; d < prof_out->dims->size; ++d)
          elems *= static_cast<uint32_t>(prof_out->dims->data[d]);
        g_aaml_op_profile.node_elems[i] = elems;
      }
    }
    if (g_aaml_op_profile.after_node) {
      const Operator* hook_op =
          subgraphs_->Get(subgraph_idx)->operators()->Get(i);
      g_aaml_op_profile.after_node(
          static_cast<int>(i), registration->builtin_code, node,
          &subgraph_allocations_[subgraph_idx]
               .tensors[hook_op->outputs()->Get(0)]);
    }
    if (limited_output) limited_output->dims = original_shape;
    if (i == 353 && cls_tail_shapes_active)
      set_cls_tail_shapes(false);

    // All TfLiteTensor structs used in the kernel are allocated from temp
    // memory in the allocator. This creates a chain of allocations in the
    // temp section. The call below resets the chain of allocations to
    // prepare for the next call.
    allocator_->ResetTempAllocations();

    if (invoke_status == kTfLiteError) {
      if (cls_tail_shapes_active) set_cls_tail_shapes(false);
      MicroPrintf("Node %s (number %d) failed to invoke with status %d",
                  OpNameFromRegistration(registration), i, invoke_status);
      return kTfLiteError;
    } else if (invoke_status != kTfLiteOk) {
      if (cls_tail_shapes_active) set_cls_tail_shapes(false);
      return invoke_status;
    }
  }
  if (cls_tail_shapes_active) set_cls_tail_shapes(false);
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
