#include "reduce_compute.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <utility>

#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {
using namespace tflite;
using Dims = std::vector<int32_t>;

BuiltinOperator Code(const ModelT& model, const OperatorT& op) {
  const auto& code = *model.operator_codes.at(op.opcode_index);
  return static_cast<BuiltinOperator>(
      std::max<int>(code.builtin_code, code.deprecated_builtin_code));
}

void SetShape(TensorT& tensor, const Dims& dims) {
  tensor.shape = dims;
  if (!tensor.shape_signature.empty()) tensor.shape_signature = dims;
}

uint32_t AddBuffer(ModelT& model, std::vector<uint8_t> data) {
  auto buffer = std::unique_ptr<BufferT>(new BufferT);
  buffer->data = std::move(data);
  model.buffers.push_back(std::move(buffer));
  return model.buffers.size() - 1;
}

int AddIntConstant(ModelT& model, SubGraphT& graph, Dims values) {
  auto tensor = std::unique_ptr<TensorT>(new TensorT);
  tensor->type = TensorType_INT32;
  tensor->shape = {static_cast<int32_t>(values.size())};
  std::vector<uint8_t> bytes(values.size() * sizeof(int32_t));
  for (size_t i = 0; i < values.size(); ++i) {
    const uint32_t value = static_cast<uint32_t>(values[i]);
    for (int j = 0; j < 4; ++j) bytes[4 * i + j] = value >> (8 * j);
  }
  tensor->buffer = AddBuffer(model, std::move(bytes));
  graph.tensors.push_back(std::move(tensor));
  return graph.tensors.size() - 1;
}

void ResizeReshape(ModelT& model, SubGraphT& graph, int index, const Dims& dims) {
  auto& op = *graph.operators[index];
  SetShape(*graph.tensors[op.outputs[0]], dims);
  if (op.inputs.size() == 2) op.inputs[1] = AddIntConstant(model, graph, dims);
  auto* options = op.builtin_options.AsReshapeOptions();
  if (options) options->new_shape = dims;
}

bool HasInt8Quantization(const TensorT& tensor) {
  const auto* q = tensor.quantization.get();
  return tensor.type == TensorType_INT8 && q && q->scale.size() == 1 &&
         q->scale[0] > 0 && q->zero_point.size() == 1 &&
         q->zero_point[0] >= -128 && q->zero_point[0] <= 127;
}

// Use the same integer MUL as the interpreter for every possible score byte.
bool ScaleValues(const ModelT& model, const SubGraphT& graph,
                 const OperatorT& mul, std::vector<int8_t>& values) {
  const auto* options = mul.builtin_options.AsMulOptions();
  if (!options || options->fused_activation_function != ActivationFunctionType_NONE)
    return false;
  const auto& scores = *graph.tensors[mul.inputs[0]];
  const auto& scalar = *graph.tensors[mul.inputs[1]];
  const auto& output = *graph.tensors[mul.outputs[0]];
  const auto& scalar_data = model.buffers[scalar.buffer]->data;
  if (!scalar.shape.empty() || scalar.is_variable || scalar_data.size() != 1 ||
      !HasInt8Quantization(scores) || !HasInt8Quantization(scalar) ||
      !HasInt8Quantization(output)) return false;

  ArithmeticParams p{};
  p.input1_offset = -scores.quantization->zero_point[0];
  p.input2_offset = -scalar.quantization->zero_point[0];
  p.output_offset = output.quantization->zero_point[0];
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  QuantizeMultiplier(static_cast<double>(scores.quantization->scale[0]) *
                         scalar.quantization->scale[0] / output.quantization->scale[0],
                     &p.output_multiplier, &p.output_shift);

  int8_t multiplier;
  std::memcpy(&multiplier, scalar_data.data(), 1);
  for (int q = -128; q <= 127; ++q) {
    const int8_t score = static_cast<int8_t>(q);
    int8_t value;
    reference_integer_ops::MulElementwise(1, p, &score, &multiplier, &value);
    if (std::find(values.begin(), values.end(), value) == values.end())
      values.push_back(value);
  }
  return true;
}

bool AddParameters(const SubGraphT& graph, const OperatorT& add,
                   ArithmeticParams& p) {
  const auto* options = add.builtin_options.AsAddOptions();
  if (!options || options->fused_activation_function != ActivationFunctionType_NONE)
    return false;
  const auto& a = *graph.tensors[add.inputs[0]];
  const auto& b = *graph.tensors[add.inputs[1]];
  const auto& out = *graph.tensors[add.outputs[0]];
  if (!HasInt8Quantization(a) || !HasInt8Quantization(b) || !HasInt8Quantization(out))
    return false;
  p.input1_offset = -a.quantization->zero_point[0];
  p.input2_offset = -b.quantization->zero_point[0];
  p.output_offset = out.quantization->zero_point[0];
  p.left_shift = 20;
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  const double a_scale = a.quantization->scale[0];
  const double b_scale = b.quantization->scale[0];
  const double twice_max_scale = 2 * std::max(a_scale, b_scale);
  const double out_multiplier =
      twice_max_scale / ((1 << p.left_shift) * out.quantization->scale[0]);
  if (!(out_multiplier > 0 && out_multiplier < 1)) return false;
  QuantizeMultiplierSmallerThanOneExp(a_scale / twice_max_scale,
                                     &p.input1_multiplier, &p.input1_shift);
  QuantizeMultiplierSmallerThanOneExp(b_scale / twice_max_scale,
                                     &p.input2_multiplier, &p.input2_shift);
  QuantizeMultiplierSmallerThanOneExp(out_multiplier, &p.output_multiplier,
                                     &p.output_shift);
  return true;
}

bool ScoreIndependent(const ModelT& model, const SubGraphT& graph,
                      const OperatorT& mask_add, const OperatorT& scalar_add,
                      const std::vector<int8_t>& scores) {
  if (scores.size() == 1) return true;
  ArithmeticParams mask_params{}, scalar_params{};
  const auto& scalar = *graph.tensors[scalar_add.inputs[1]];
  const auto& bytes = model.buffers[scalar.buffer]->data;
  if (scalar.is_variable || bytes.size() != 1 ||
      !AddParameters(graph, mask_add, mask_params) ||
      !AddParameters(graph, scalar_add, scalar_params)) return false;
  int8_t scalar_value;
  std::memcpy(&scalar_value, bytes.data(), 1);
  for (int mask = -128; mask <= 127; ++mask) {
    const auto raw_mask = static_cast<int8_t>(mask);
    const auto after_adds = [&](int8_t score) {
      return reference_integer_ops::AddFunc(
          reference_integer_ops::AddFunc(score, raw_mask, mask_params),
          scalar_value, scalar_params);
    };
    const int8_t expected = after_adds(scores.front());
    for (int8_t score : scores) if (after_adds(score) != expected) return false;
  }
  return true;
}

bool HasOnlyConsumer(const SubGraphT& graph, int tensor, int consumer) {
  if (std::find(graph.outputs.begin(), graph.outputs.end(), tensor) != graph.outputs.end())
    return false;
  for (size_t i = 0; i < graph.operators.size(); ++i) {
    const auto& inputs = graph.operators[i]->inputs;
    if (std::find(inputs.begin(), inputs.end(), tensor) != inputs.end() &&
        i != static_cast<size_t>(consumer)) return false;
  }
  return true;
}

bool FoldAttention(ModelT& model, SubGraphT& graph, int start,
                   std::vector<bool>& removed) {
  const BuiltinOperator codes[] = {
      BuiltinOperator_BATCH_MATMUL, BuiltinOperator_MUL, BuiltinOperator_ADD,
      BuiltinOperator_ADD, BuiltinOperator_SOFTMAX, BuiltinOperator_FULLY_CONNECTED,
      BuiltinOperator_RESHAPE, BuiltinOperator_TRANSPOSE, BuiltinOperator_BATCH_MATMUL,
      BuiltinOperator_TRANSPOSE, BuiltinOperator_RESHAPE, BuiltinOperator_FULLY_CONNECTED,
      BuiltinOperator_ADD};
  for (size_t i = 0; i < sizeof(codes) / sizeof(codes[0]); ++i) {
    const auto& op = *graph.operators[start + i];
    if (Code(model, op) != codes[i] || op.outputs.size() != 1 || op.inputs.empty())
      return false;
  }
  const int chain[] = {0, 1, 2, 3, 4, 8, 9, 10, 11, 12};
  for (size_t i = 1; i < sizeof(chain) / sizeof(chain[0]); ++i) {
    const int input = graph.operators[start + chain[i - 1]]->outputs[0];
    const int consumer = start + chain[i];
    if (graph.operators[consumer]->inputs[0] != input ||
        !HasOnlyConsumer(graph, input, consumer)) return false;
  }
  const auto& mul = *graph.operators[start + 1];
  const auto& mask_add = *graph.operators[start + 2];
  const auto& scalar_add = *graph.operators[start + 3];
  if (mul.inputs.size() != 2 || mask_add.inputs.size() != 2 ||
      scalar_add.inputs.size() != 2 ||
      graph.tensors[mask_add.inputs[1]]->shape != Dims{1, 1, 1, 125} ||
      !graph.tensors[scalar_add.inputs[1]]->shape.empty()) return false;

  std::vector<int8_t> scaled_values;
  if (!ScaleValues(model, graph, mul, scaled_values) ||
      !ScoreIndependent(model, graph, mask_add, scalar_add, scaled_values)) {
    printf("Reduce Compute: QK node %d kept, score dependence not ruled out\n", start);
    return false;
  }
  auto& scaled = *graph.tensors[mul.outputs[0]];
  SetShape(scaled, {1, 1, 1, 125});
  scaled.buffer = AddBuffer(model, std::vector<uint8_t>(125, scaled_values.front()));
  for (int i : {2, 3, 4})
    SetShape(*graph.tensors[graph.operators[start + i]->outputs[0]], {1, 1, 1, 125});
  SetShape(*graph.tensors[graph.operators[start + 8]->outputs[0]], {1, 8, 1, 64});
  SetShape(*graph.tensors[graph.operators[start + 9]->outputs[0]], {1, 1, 8, 64});
  ResizeReshape(model, graph, start + 10, {1, 512});
  SetShape(*graph.tensors[graph.operators[start + 11]->outputs[0]], {1, 512});
  removed[start + 1] = true;
  return true;
}

bool NarrowFinalEncoder(const ModelT& model, SubGraphT& graph) {
  const auto& slice = *graph.operators[353];
  const auto* options = slice.builtin_options.AsStridedSliceOptions();
  if (Code(model, slice) != BuiltinOperator_STRIDED_SLICE || !options ||
      options->shrink_axis_mask != 2 || slice.inputs != Dims{502, 7, 8, 9} ||
      model.buffers[graph.tensors[7]->buffer]->data != std::vector<uint8_t>(12, 0))
    return false;

  for (int i = 329; i <= 352; ++i) {
    const auto& op = *graph.operators[i];
    switch (Code(model, op)) {
      case BuiltinOperator_ADD:
      case BuiltinOperator_SUB:
      case BuiltinOperator_SQUARED_DIFFERENCE:
      case BuiltinOperator_MUL:
      case BuiltinOperator_RSQRT:
      case BuiltinOperator_FULLY_CONNECTED:
        break;
      case BuiltinOperator_MEAN: {
        const auto& axis = model.buffers[graph.tensors[op.inputs[1]]->buffer]->data;
        if (axis != std::vector<uint8_t>{2, 0, 0, 0}) return false;
        break;
      }
      default:
        return false;
    }
    if (op.outputs.size() != 1) return false;
    const auto& shape = graph.tensors[op.outputs[0]]->shape;
    if (shape.size() != 3 || shape[0] != 1 ||
        shape[1] != 125) return false;
    for (int consumer = 0; consumer < static_cast<int>(graph.operators.size()); ++consumer) {
      if (consumer > i && consumer <= 353) continue;
      const auto& inputs = graph.operators[consumer]->inputs;
      if (std::find(inputs.begin(), inputs.end(), op.outputs[0]) != inputs.end())
        return false;
    }
  }
  return true;
}

void PruneUnused(SubGraphT& graph, const std::vector<bool>& removed) {
  std::vector<bool> used(graph.tensors.size(), false);
  for (int t : graph.outputs) used[t] = true;
  for (size_t i = graph.operators.size(); i-- > 0;) {
    const auto& op = *graph.operators[i];
    const bool needed = std::any_of(op.outputs.begin(), op.outputs.end(),
                                    [&](int t) { return t >= 0 && used[t]; });
    if (removed[i] || !needed) {
      graph.operators[i].reset();
      continue;
    }
    for (int t : op.inputs) if (t >= 0) used[t] = true;
  }
  graph.operators.erase(std::remove(graph.operators.begin(), graph.operators.end(), nullptr),
                        graph.operators.end());
}

}  // namespace

std::vector<uint8_t> ReduceBertCompute(const tflite::Model& source) {
  if (source.subgraphs()->size() != 1 || source.subgraphs()->Get(0)->operators()->size() != 358)
    return {};
  std::unique_ptr<tflite::ModelT> model(source.UnPack());
  auto& graph = *model->subgraphs[0];
  std::vector<bool> removed(graph.operators.size(), false);
  int folded = 0;
  bool final_folded = false;
  for (int start : {23, 65, 107, 149, 191, 233, 275, 317}) {
    if (!FoldAttention(*model, graph, start, removed)) continue;
    ++folded;
    final_folded = start == 317;
  }

  bool cls_only = false;
  if (final_folded && NarrowFinalEncoder(*model, graph)) {
    // Copy token 0 for the residual without changing the earlier V inputs.
    auto sliced = std::unique_ptr<tflite::TensorT>(new tflite::TensorT(*graph.tensors[460]));
    SetShape(*sliced, {1, 1, 512});
    const int sliced_id = graph.tensors.size();
    graph.tensors.push_back(std::move(sliced));

    auto slice = std::unique_ptr<tflite::OperatorT>(new tflite::OperatorT(*graph.operators[353]));
    slice->inputs = {460, 7, AddIntConstant(*model, graph, {1, 1, 512}), 9};
    slice->outputs = {sliced_id};
    slice->builtin_options.AsStridedSliceOptions()->shrink_axis_mask = 0;
    graph.operators[329]->inputs[1] = sliced_id;
    for (int i = 329; i <= 352; ++i) {
      auto& tensor = *graph.tensors[graph.operators[i]->outputs[0]];
      auto shape = tensor.shape;
      shape[1] = 1;
      SetShape(tensor, shape);
    }
    graph.operators.insert(graph.operators.begin() + 329, std::move(slice));
    removed.insert(removed.begin() + 329, false);
    cls_only = true;
  }
  if (!folded) return {};
  PruneUnused(graph, removed);

  flatbuffers::DefaultAllocator allocator;
  flatbuffers::FlatBufferBuilder builder(1024, &allocator);
  tflite::FinishModelBuffer(builder, tflite::Model::Pack(builder, model.get()));
  flatbuffers::Verifier verifier(builder.GetBufferPointer(), builder.GetSize());
  if (!tflite::VerifyModelBuffer(verifier)) return {};
  printf("Reduce Compute: %d attention blocks folded, final CLS tail %s, %zu ops\n",
         folded, cls_only ? "enabled" : "disabled", graph.operators.size());
  return {builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize()};
}
