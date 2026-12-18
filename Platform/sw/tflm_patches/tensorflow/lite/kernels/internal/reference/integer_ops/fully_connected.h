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
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_FULLY_CONNECTED_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_FULLY_CONNECTED_H_

#include <algorithm>
#include <cstring>

#include "gemm.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/portable_tensor_utils.h"

namespace tflite {
namespace reference_integer_ops {

namespace fc_block {
// Per-tensor requant that the NPU can apply itself (O2-B).
struct HwRequant {
  int32_t multiplier;
  int shift;
};

// INT8 FC on the NPU block command. With the block + requant command the
// NPU takes 32 input rows per weight pass and writes INT8 rows itself;
// otherwise 16 rows per pass return INT32 accumulators for the CPU requant.
// Bit-exact with the per-row loop below: the NPU returns the same INT32
// accumulator, then bias, requant, offset and clamp run in the same order.
// A row equal to the previous row copies that row's output, as in the
// per-row path. Returns false (nothing written) when the shape is not
// supported, so the caller runs the per-row path.
template <typename Requant>
inline bool Run(const int8_t* input_data, const int8_t* filter_data,
                const int32_t* bias_data, int batches, int output_depth,
                int accum_depth, int32_t input_offset, int32_t filter_offset,
                int32_t output_offset, int32_t act_min, int32_t act_max,
                Requant requant, const HwRequant* hw, int8_t* output_data) {
  constexpr int kRows = aaml_gemm::kBlockRows;
  constexpr int kMaxRows = aaml_gemm::kRequantBlockRows;
  if (batches < 2 ||
      !aaml_gemm::BlockSupported(input_data, accum_depth, filter_data,
                                 output_depth, accum_depth, input_offset,
                                 filter_offset))
    return false;
  aaml_gemm::BlockPrepareMatrix(filter_data, output_depth, accum_depth);
  // O2-B: the NPU also adds the bias, requantizes and writes INT8 rows.
  const bool hw_requant =
      hw && aaml_gemm::BlockRequantSupported(
                output_data, output_depth, bias_data, hw->multiplier,
                hw->shift, output_offset, act_min, act_max);
  if (hw_requant) aaml_gemm::BlockPrepareBias(bias_data, output_depth);
  const int chunk = hw_requant ? kMaxRows : kRows;
  const bool dedup = output_depth >= 16 && accum_depth >= 16;
  for (int b0 = 0; b0 < batches; b0 += chunk) {
    const int m_max = std::min(chunk, batches - b0);
    bool dup[kMaxRows];
    int m = 0;  // rows sent to the NPU: up to the last non-duplicate row
    for (int r = 0; r < m_max; ++r) {
      const int b = b0 + r;
      dup[r] = dedup && b > 0 &&
               std::memcmp(input_data + b * accum_depth,
                           input_data + (b - 1) * accum_depth,
                           accum_depth) == 0;
      if (!dup[r]) m = r + 1;
    }
    bool npu_rows = false;  // rows [0, m) written by the NPU, INT8
    if (m > 0 && hw_requant) {
      npu_rows = aaml_gemm::DotRowsBlockRequant(
          input_data + b0 * accum_depth, accum_depth, m, filter_data,
          output_depth, accum_depth, input_offset, filter_offset, bias_data,
          hw->multiplier, hw->shift, output_offset, act_min, act_max,
          output_data + b0 * output_depth);
    }
    // INT32 path in sub-blocks of at most 16 rows (the INT32 command limit).
    for (int s0 = 0; m > 0 && !npu_rows && s0 < m; s0 += kRows) {
      const int sm = std::min(kRows, m - s0);
      const int8_t* sub_input = input_data + (b0 + s0) * accum_depth;
      const int32_t* acc_block = aaml_gemm::DotRowsBlock(
          sub_input, accum_depth, sm, filter_data, output_depth, accum_depth,
          input_offset, filter_offset);
      for (int out_c = 0; out_c < output_depth; ++out_c) {
        const int32_t bias = bias_data ? bias_data[out_c] : 0;
        for (int r = 0; r < sm; ++r) {
          if (dup[s0 + r]) continue;
          int32_t acc;
          if (acc_block) {
            acc = acc_block[out_c * kRows + r];
          } else {
            acc = 0;
            const int8_t* in = sub_input + r * accum_depth;
            const int8_t* w = filter_data + out_c * accum_depth;
            for (int d = 0; d < accum_depth; ++d)
              acc += (w[d] + filter_offset) * (in[d] + input_offset);
          }
          if (bias_data) acc += bias;
          acc = requant(acc, out_c);
          acc += output_offset;
          acc = std::max(acc, act_min);
          acc = std::min(acc, act_max);
          output_data[out_c + output_depth * (b0 + s0 + r)] =
              static_cast<int8_t>(acc);
        }
      }
    }
    for (int r = 0; r < m_max; ++r) {
      // A duplicate row inside [0, m) computed by the NPU already holds the
      // same bytes as the row before it.
      if (!dup[r] || (npu_rows && r < m)) continue;
      const int b = b0 + r;
      std::memcpy(output_data + b * output_depth,
                  output_data + (b - 1) * output_depth, output_depth);
    }
  }
  return true;
}
}  // namespace fc_block

// For per-channel functions, since it is defined in quantization spec that
// weights are symmetric
// (https://www.tensorflow.org/lite/performance/quantization_spec#symmetric_vs_asymmetric),
// zero_point (params.weights_offset) is always 0.
// However, for per-tensor functions, params.weights_offset is still applied for
// backward compatibility.

inline void FullyConnectedPerChannel(
    const FullyConnectedParams& params, const int32_t* output_multiplier,
    const int* output_shift, const RuntimeShape& input_shape,
    const int8_t* input_data, const RuntimeShape& filter_shape,
    const int8_t* filter_data, const RuntimeShape& bias_shape,
    const int32_t* bias_data, const RuntimeShape& output_shape,
    int8_t* output_data) {
  const int32_t input_offset = params.input_offset;
  const int32_t output_offset = params.output_offset;
  const int32_t output_activation_min = params.quantized_activation_min;
  const int32_t output_activation_max = params.quantized_activation_max;
  TFLITE_DCHECK_GE(filter_shape.DimensionsCount(), 2);
  TFLITE_DCHECK_EQ(output_shape.DimensionsCount(), 2);

  TFLITE_DCHECK_LE(output_activation_min, output_activation_max);
  const int filter_dim_count = filter_shape.DimensionsCount();
  const int batches = output_shape.Dims(0);
  const int output_depth = output_shape.Dims(1);
  TFLITE_DCHECK_LE(output_depth, filter_shape.Dims(filter_dim_count - 2));
  const int accum_depth = filter_shape.Dims(filter_dim_count - 1);
  if (fc_block::Run(
          input_data, filter_data, bias_data, batches, output_depth,
          accum_depth, input_offset, 0, output_offset, output_activation_min,
          output_activation_max,
          [&](int32_t acc, int c) {
            return MultiplyByQuantizedMultiplier(acc, output_multiplier[c],
                                                 output_shift[c]);
          },
          nullptr, output_data))
    return;
  for (int b = 0; b < batches; ++b) {
    if (b > 0 && output_depth >= 16 && accum_depth >= 16 &&
        std::memcmp(input_data + b * accum_depth,
                    input_data + (b - 1) * accum_depth, accum_depth) == 0) {
      std::memcpy(output_data + b * output_depth,
                  output_data + (b - 1) * output_depth, output_depth);
      continue;
    }
    const int32_t* gemm_acc = aaml_gemm::DotRows(
        input_data + b * accum_depth, filter_data, output_depth,
        accum_depth, input_offset, 0, 1);
    for (int out_c = 0; out_c < output_depth; ++out_c) {
      int32_t acc = gemm_acc ? gemm_acc[out_c] : 0;
      if (!gemm_acc) {
        for (int d = 0; d < accum_depth; ++d) {
          int32_t input_val = input_data[b * accum_depth + d];
          int32_t filter_val = filter_data[out_c * accum_depth + d];
          acc += filter_val * (input_val + input_offset);
        }
      }
      if (bias_data) {
        acc += bias_data[out_c];
      }
      acc = MultiplyByQuantizedMultiplier(acc, output_multiplier[out_c],
                                          output_shift[out_c]);
      acc += output_offset;
      acc = std::max(acc, output_activation_min);
      acc = std::min(acc, output_activation_max);
      output_data[out_c + output_depth * b] = static_cast<int8_t>(acc);
    }
  }
}

template <typename AccumScalar>
inline void FullyConnectedPerChannel(
    const FullyConnectedParams& params, const int32_t* output_multiplier,
    const int* output_shift, const RuntimeShape& input_shape,
    const int16_t* input_data, const RuntimeShape& filter_shape,
    const int8_t* filter_data, const RuntimeShape& bias_shape,
    const AccumScalar* bias_data, const RuntimeShape& output_shape,
    int16_t* output_data) {
  const int32_t output_activation_min = params.quantized_activation_min;
  const int32_t output_activation_max = params.quantized_activation_max;
  TFLITE_DCHECK_GE(filter_shape.DimensionsCount(), 2);
  TFLITE_DCHECK_GE(output_shape.DimensionsCount(), 1);

  TFLITE_DCHECK_LE(output_activation_min, output_activation_max);
  const int filter_dim_count = filter_shape.DimensionsCount();
  const int output_dim_count = output_shape.DimensionsCount();
  const int batches = FlatSizeSkipDim(output_shape, output_dim_count - 1);
  const int output_depth = output_shape.Dims(output_dim_count - 1);
  TFLITE_DCHECK_LE(output_depth, filter_shape.Dims(filter_dim_count - 2));
  const int accum_depth = filter_shape.Dims(filter_dim_count - 1);
  for (int b = 0; b < batches; ++b) {
    for (int out_c = 0; out_c < output_depth; ++out_c) {
      AccumScalar acc = 0;
      for (int d = 0; d < accum_depth; ++d) {
        int32_t input_val = input_data[b * accum_depth + d];
        int32_t filter_val = filter_data[out_c * accum_depth + d];
        acc += filter_val * input_val;
      }
      if (bias_data) {
        acc += bias_data[out_c];
      }
      int32_t acc_scaled = MultiplyByQuantizedMultiplier(
          acc, output_multiplier[out_c], output_shift[out_c]);
      acc_scaled = std::max(acc_scaled, output_activation_min);
      acc_scaled = std::min(acc_scaled, output_activation_max);
      output_data[out_c + output_depth * b] = static_cast<int16_t>(acc_scaled);
    }
  }
}

inline void FullyConnected(
    const FullyConnectedParams& params, const RuntimeShape& input_shape,
    const int8_t* input_data, const RuntimeShape& filter_shape,
    const int8_t* filter_data, const RuntimeShape& bias_shape,
    const int32_t* bias_data, const RuntimeShape& output_shape,
    int8_t* output_data) {
  const int32_t input_offset = params.input_offset;
  const int32_t filter_offset = params.weights_offset;
  const int32_t output_offset = params.output_offset;
  const int32_t output_multiplier = params.output_multiplier;
  const int output_shift = params.output_shift;
  const int32_t output_activation_min = params.quantized_activation_min;
  const int32_t output_activation_max = params.quantized_activation_max;
  TFLITE_DCHECK_GE(filter_shape.DimensionsCount(), 2);
  TFLITE_DCHECK_GE(output_shape.DimensionsCount(), 1);

  TFLITE_DCHECK_LE(output_activation_min, output_activation_max);
  const int filter_dim_count = filter_shape.DimensionsCount();
  const int output_dim_count = output_shape.DimensionsCount();
  const int batches = FlatSizeSkipDim(output_shape, output_dim_count - 1);
  const int output_depth = output_shape.Dims(output_dim_count - 1);
  TFLITE_DCHECK_LE(output_depth, filter_shape.Dims(filter_dim_count - 2));
  const int accum_depth = filter_shape.Dims(filter_dim_count - 1);
  const fc_block::HwRequant hw_requant = {output_multiplier, output_shift};
  if (fc_block::Run(
          input_data, filter_data, bias_data, batches, output_depth,
          accum_depth, input_offset, filter_offset, output_offset,
          output_activation_min, output_activation_max,
          [&](int32_t acc, int) {
            return MultiplyByQuantizedMultiplier(acc, output_multiplier,
                                                 output_shift);
          },
          &hw_requant, output_data))
    return;
  for (int b = 0; b < batches; ++b) {
    if (b > 0 && output_depth >= 16 && accum_depth >= 16 &&
        std::memcmp(input_data + b * accum_depth,
                    input_data + (b - 1) * accum_depth, accum_depth) == 0) {
      std::memcpy(output_data + b * output_depth,
                  output_data + (b - 1) * output_depth, output_depth);
      continue;
    }
    const int32_t* gemm_acc = aaml_gemm::DotRows(
        input_data + b * accum_depth, filter_data, output_depth,
        accum_depth, input_offset, filter_offset, 1);
    for (int out_c = 0; out_c < output_depth; ++out_c) {
      int32_t acc = gemm_acc ? gemm_acc[out_c] : 0;
      if (!gemm_acc) {
        for (int d = 0; d < accum_depth; ++d) {
          int32_t input_val = input_data[b * accum_depth + d];
          int32_t filter_val = filter_data[out_c * accum_depth + d];
          acc += (filter_val + filter_offset) * (input_val + input_offset);
        }
      }
      if (bias_data) {
        acc += bias_data[out_c];
      }
      acc = MultiplyByQuantizedMultiplier(acc, output_multiplier, output_shift);
      acc += output_offset;
      acc = std::max(acc, output_activation_min);
      acc = std::min(acc, output_activation_max);
      output_data[out_c + output_depth * b] = static_cast<int8_t>(acc);
    }
  }
}

inline void FullyConnectedWithPackedInt4Weights(
    const FullyConnectedParams& params, const RuntimeShape& input_shape,
    const int8_t* input_data, const RuntimeShape& filter_shape,
    const int8_t* filter_data, int8_t* unpacked_filter_data,
    const RuntimeShape& bias_shape, const int32_t* bias_data,
    const RuntimeShape& output_shape, int8_t* output_data) {
  TFLITE_DCHECK_NE(unpacked_filter_data, nullptr);
  tflite::tensor_utils::UnpackDenseInt4IntoInt8(
      filter_data, filter_shape.FlatSize(), unpacked_filter_data);
  FullyConnected(params, input_shape, input_data, filter_shape,
                 unpacked_filter_data, bias_shape, bias_data, output_shape,
                 output_data);
}

template <typename AccumScalar>
inline void FullyConnected(
    const FullyConnectedParams& params, const RuntimeShape& input_shape,
    const int16_t* input_data, const RuntimeShape& filter_shape,
    const int8_t* filter_data, const RuntimeShape& bias_shape,
    const AccumScalar* bias_data, const RuntimeShape& output_shape,
    int16_t* output_data) {
  const int32_t filter_offset = params.weights_offset;
  const int32_t output_multiplier = params.output_multiplier;
  const int output_shift = params.output_shift;
  const int32_t output_activation_min = params.quantized_activation_min;
  const int32_t output_activation_max = params.quantized_activation_max;
  TFLITE_DCHECK_GE(filter_shape.DimensionsCount(), 2);
  TFLITE_DCHECK_GE(output_shape.DimensionsCount(), 1);

  TFLITE_DCHECK_LE(output_activation_min, output_activation_max);
  const int filter_dim_count = filter_shape.DimensionsCount();
  const int output_dim_count = output_shape.DimensionsCount();
  const int batches = FlatSizeSkipDim(output_shape, output_dim_count - 1);
  const int output_depth = output_shape.Dims(output_dim_count - 1);
  TFLITE_DCHECK_LE(output_depth, filter_shape.Dims(filter_dim_count - 2));
  const int accum_depth = filter_shape.Dims(filter_dim_count - 1);
  for (int b = 0; b < batches; ++b) {
    for (int out_c = 0; out_c < output_depth; ++out_c) {
      AccumScalar acc = 0;
      for (int d = 0; d < accum_depth; ++d) {
        int32_t input_val = input_data[b * accum_depth + d];
        int32_t filter_val = filter_data[out_c * accum_depth + d];
        acc += (filter_val + filter_offset) * input_val;
      }
      if (bias_data) {
        acc += bias_data[out_c];
      }
      int32_t acc_scaled =
          MultiplyByQuantizedMultiplier(acc, output_multiplier, output_shift);
      acc_scaled = std::max(acc_scaled, output_activation_min);
      acc_scaled = std::min(acc_scaled, output_activation_max);
      output_data[out_c + output_depth * b] = static_cast<int16_t>(acc_scaled);
    }
  }
}

}  // namespace reference_integer_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_FULLY_CONNECTED_H_
