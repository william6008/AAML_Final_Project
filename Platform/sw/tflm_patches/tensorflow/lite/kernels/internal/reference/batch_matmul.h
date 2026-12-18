/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_BATCH_MATMUL_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_BATCH_MATMUL_H_

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "bmm_fast.h"
#include "gemm.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/compatibility.h"
#include "tensorflow/lite/kernels/internal/portable_tensor_utils.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace tflite {
namespace reference_ops {
namespace batch_matmul {

// Determine which dimension is the broadcast dimension.
inline int broadcast_dim(int lhs_dim, int rhs_dim) {
  if (lhs_dim == rhs_dim) return lhs_dim;
  if (lhs_dim == 1) return rhs_dim;
  TFLITE_DCHECK_EQ(rhs_dim, 1);
  return lhs_dim;
}

// Compute the "extent" for iterating on this dimension.
// If we are broadcasting, then don't advance (i.e return 0).
inline int extent(const RuntimeShape& shape, int x) {
  if (shape.Dims(x) == 1) {
    return 0;
  }
  int prod = 1;
  for (int i = x + 1; i < shape.DimensionsCount(); ++i) {
    prod *= shape.Dims(i);
  }
  return prod;
}

template <typename T>
inline const int32_t* TryDotRows(const T*, const T*, int, int, int, int) {
  return nullptr;
}

inline const int32_t* TryDotRows(const int8_t* vector,
                                 const int8_t* matrix, int rows, int depth,
                                 int vector_offset, int matrix_offset) {
  return aaml_gemm::DotRows(vector, matrix, rows, depth, vector_offset,
                            matrix_offset, 2);
}

template <typename T>
inline bool CanBlockRows(const T*, const T*, int, int, int, int) {
  return false;
}

inline bool CanBlockRows(const int8_t* vectors, const int8_t* matrix,
                         int rows, int depth, int vector_offset,
                         int matrix_offset) {
  return !aaml_gemm::control().bmm_block_disabled &&
         aaml_gemm::BlockSupported(vectors, depth, matrix, rows, depth,
                                   vector_offset, matrix_offset);
}

template <typename T>
inline const int32_t* TryDotRowsBlock(const T*, const T*, int, int, int,
                                      int, int, bool*) {
  return nullptr;
}

inline const int32_t* TryDotRowsBlock(const int8_t* vectors,
                                      const int8_t* matrix, int block_rows,
                                      int rows, int depth, int vector_offset,
                                      int matrix_offset, bool* matrix_prepared) {
  if (!*matrix_prepared) {
    aaml_gemm::BlockPrepareMatrix(matrix, rows, depth);
    *matrix_prepared = true;
  }
  return aaml_gemm::DotRowsBlock(vectors, depth, block_rows, matrix, rows,
                                 depth, vector_offset, matrix_offset, 2);
}

// Exact row equality; the INT8 version avoids newlib's byte loop when the
// two rows are not equally aligned (125-byte rows).
template <typename T>
inline bool RowsEqual(const T* x, const T* y, int n) {
  return std::memcmp(x, y, n * sizeof(T)) == 0;
}

inline bool RowsEqual(const int8_t* x, const int8_t* y, int n) {
  return aaml_bmm::RowsEqual(x, y, n);
}

template <typename T>
inline bool TryBlockRequant(const T*, const T*, int, int, int, int, int,
                            int32_t, int, int32_t, int32_t, int32_t, bool*,
                            T*, int) {
  return false;
}

// One block of query rows through the NPU block + requant command
// (funct7 6/7/8), which applies TFLM's MultiplyByQuantizedMultiplier
// (shift <= 0), the output offset and the clamp in hardware. The command
// writes output rows with a stride equal to its column count, which must be
// a multiple of 4. The first rows & ~3 columns therefore go to an aligned
// scratch buffer (zero bias) and are copied to the output; the remaining 0..3
// columns use the INT32 block command and the CPU requant below.
// Returns false, with out untouched, if the command cannot be used.
inline bool TryBlockRequant(const int8_t* vectors, const int8_t* matrix,
                            int block_rows, int rows, int depth,
                            int vector_offset, int matrix_offset,
                            int32_t multiplier, int shift, int32_t out_offset,
                            int32_t act_min, int32_t act_max,
                            bool* matrix_prepared, int8_t* out,
                            int out_stride) {
  alignas(32) static int32_t zero_bias[aaml_gemm::kBlockMaxCols];
  alignas(32) static int8_t
      scratch[aaml_gemm::kBlockRows * aaml_gemm::kBlockMaxCols + 4];
  const int cols4 = rows & ~3;
  const int rem = rows - cols4;
  if (cols4 == 0 ||
      !aaml_gemm::BlockRequantSupported(scratch, cols4, zero_bias, multiplier,
                                        shift, out_offset, act_min, act_max))
    return false;
  if (!*matrix_prepared) {
    aaml_gemm::BlockPrepareMatrix(matrix, rows, depth);
    *matrix_prepared = true;
  }
  aaml_gemm::BlockPrepareBias(zero_bias, cols4);
  if (!aaml_gemm::DotRowsBlockRequant(vectors, depth, block_rows, matrix,
                                      cols4, depth, vector_offset,
                                      matrix_offset, zero_bias, multiplier,
                                      shift, out_offset, act_min, act_max,
                                      scratch, 2))
    return false;
  const int32_t* tail = nullptr;
  if (rem > 0) {
    tail = aaml_gemm::DotRowsBlock(vectors, depth, block_rows,
                                   matrix + cols4 * depth, rem, depth,
                                   vector_offset, matrix_offset, 2);
    if (tail == nullptr) return false;
  }
  for (int r = 0; r < block_rows; ++r) {
    int8_t* out_row = out + r * out_stride;
    aaml_bmm::CopyFromAligned(out_row, scratch + r * cols4, cols4);
    for (int c = 0; c < rem; ++c) {
      int32_t y = MultiplyByQuantizedMultiplier(
          tail[c * aaml_gemm::kBlockRows + r], multiplier, shift);
      y += out_offset;
      y = std::max(y, act_min);
      y = std::min(y, act_max);
      out_row[cols4 + c] = static_cast<int8_t>(y);
    }
  }
  return true;
}

}  // namespace batch_matmul

template <typename Ta, typename Tb, typename Tout>
inline void BatchMatMul(const RuntimeShape& lhs_shape, const Ta* lhs_data,
                        const RuntimeShape& rhs_shape, const Tb* rhs_data,
                        const RuntimeShape& output_shape, Tout* output_data) {
  const RuntimeShape extended_lhs_shape =
      RuntimeShape::ExtendedShape(5, lhs_shape);
  const RuntimeShape extended_rhs_shape =
      RuntimeShape::ExtendedShape(5, rhs_shape);

  const int batch_dim0 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(0), extended_rhs_shape.Dims(0));
  const int batch_dim1 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(1), extended_rhs_shape.Dims(1));
  const int batch_dim2 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(2), extended_rhs_shape.Dims(2));

  const int lhs_ext0 = batch_matmul::extent(extended_lhs_shape, 0);
  const int lhs_ext1 = batch_matmul::extent(extended_lhs_shape, 1);
  const int lhs_ext2 = batch_matmul::extent(extended_lhs_shape, 2);
  const int rhs_ext0 = batch_matmul::extent(extended_rhs_shape, 0);
  const int rhs_ext1 = batch_matmul::extent(extended_rhs_shape, 1);
  const int rhs_ext2 = batch_matmul::extent(extended_rhs_shape, 2);

  // Set params for each matrix multiply.
  const int lhs_rows = extended_lhs_shape.Dims(3);
  const int rhs_cols = extended_rhs_shape.Dims(4);
  const int accum_depth = extended_lhs_shape.Dims(4);

  for (int b0 = 0; b0 < batch_dim0; ++b0) {
    const Ta* lhs_ptr0 = lhs_data + (b0 * lhs_ext0);
    const Tb* rhs_ptr0 = rhs_data + (b0 * rhs_ext0);
    for (int b1 = 0; b1 < batch_dim1; ++b1) {
      const Ta* lhs_ptr1 = lhs_ptr0 + b1 * lhs_ext1;
      const Tb* rhs_ptr1 = rhs_ptr0 + b1 * rhs_ext1;
      for (int b2 = 0; b2 < batch_dim2; ++b2) {
        const Ta* lhs_ptr2 = lhs_ptr1 + b2 * lhs_ext2;
        const Tb* rhs_ptr2 = rhs_ptr1 + b2 * rhs_ext2;
        Tout* out_ptr = output_data + ((b0 * batch_dim1 * batch_dim2) +
                                       b1 * batch_dim2 + b2) *
                                          lhs_rows * rhs_cols;
        for (int j = 0; j < rhs_cols; ++j) {
          for (int i = 0; i < lhs_rows; ++i) {
            Tout total = 0;
            for (int k = 0; k < accum_depth; ++k) {
              total += static_cast<Tout>(lhs_ptr2[accum_depth * i + k]) *
                       static_cast<Tout>(rhs_ptr2[j * accum_depth + k]);
            }
            int idx = lhs_rows * j + i;
            out_ptr[idx] = total;
          }
        }
      }
    }
  }
}

inline void BatchMatMul(const RuntimeShape& lhs_shape, const int8_t* lhs_data,
                        const RuntimeShape& rhs_shape, const int8_t* rhs_data,
                        const float* scaling_factors,
                        const int32_t* input_offset, int32_t* row_sums,
                        const RuntimeShape& output_shape, float* output_data,
                        bool* compute_row_sums) {
  const RuntimeShape extended_lhs_shape =
      RuntimeShape::ExtendedShape(5, lhs_shape);
  const RuntimeShape extended_rhs_shape =
      RuntimeShape::ExtendedShape(5, rhs_shape);

  const int batch_dim0 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(0), extended_rhs_shape.Dims(0));
  const int batch_dim1 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(1), extended_rhs_shape.Dims(1));
  const int batch_dim2 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(2), extended_rhs_shape.Dims(2));

  const int lhs_ext0 = batch_matmul::extent(extended_lhs_shape, 0);
  const int lhs_ext1 = batch_matmul::extent(extended_lhs_shape, 1);
  const int lhs_ext2 = batch_matmul::extent(extended_lhs_shape, 2);
  const int rhs_ext0 = batch_matmul::extent(extended_rhs_shape, 0);
  const int rhs_ext1 = batch_matmul::extent(extended_rhs_shape, 1);
  const int rhs_ext2 = batch_matmul::extent(extended_rhs_shape, 2);

  // Set params for each matrix multiply.
  const int lhs_rows = extended_lhs_shape.Dims(3);
  const int rhs_cols = extended_rhs_shape.Dims(4);
  const int accum_depth = extended_lhs_shape.Dims(4);

  const int ioff_ext0 = rhs_ext0 == 0 ? 0 : rhs_cols;
  const int ioff_ext1 = rhs_ext1 == 0 ? 0 : rhs_cols;
  const int ioff_ext2 = rhs_ext2 == 0 ? 0 : rhs_cols;
  const int woff_ext0 = lhs_ext0 == 0 ? 0 : lhs_rows;
  const int woff_ext1 = lhs_ext1 == 0 ? 0 : lhs_rows;
  const int woff_ext2 = lhs_ext2 == 0 ? 0 : lhs_rows;

  if (!compute_row_sums || *compute_row_sums) {
    int num_weights_matrices = 1;
    for (int i = 1; i < extended_lhs_shape.DimensionsCount() - 2; ++i) {
      num_weights_matrices *= extended_lhs_shape.Dims(i);
    }
    tensor_utils::ReductionSumVector(
        lhs_data, row_sums, num_weights_matrices * lhs_rows, accum_depth);
    if (compute_row_sums) {
      *compute_row_sums = false;
    }
  }

  for (int b0 = 0; b0 < batch_dim0; ++b0) {
    const int8_t* lhs_ptr0 = lhs_data + (b0 * lhs_ext0);
    const int8_t* rhs_ptr0 = rhs_data + (b0 * rhs_ext0);
    const int32_t* ioff_ptr0 = input_offset + (b0 * ioff_ext0);
    const float* scale_ptr0 = scaling_factors + (b0 * ioff_ext0);
    const int32_t* woff_ptr0 = row_sums + (b0 * woff_ext0);
    for (int b1 = 0; b1 < batch_dim1; ++b1) {
      const int8_t* lhs_ptr1 = lhs_ptr0 + b1 * lhs_ext1;
      const int8_t* rhs_ptr1 = rhs_ptr0 + b1 * rhs_ext1;
      const int32_t* ioff_ptr1 = ioff_ptr0 + (b1 * ioff_ext1);
      const float* scale_ptr1 = scale_ptr0 + (b1 * ioff_ext1);
      const int32_t* woff_ptr1 = woff_ptr0 + (b1 * woff_ext1);
      for (int b2 = 0; b2 < batch_dim2; ++b2) {
        const int8_t* lhs_ptr2 = lhs_ptr1 + b2 * lhs_ext2;
        const int8_t* rhs_ptr2 = rhs_ptr1 + b2 * rhs_ext2;
        const int32_t* ioff_ptr2 = ioff_ptr1 + (b2 * ioff_ext2);
        const float* scale_ptr2 = scale_ptr1 + (b2 * ioff_ext2);
        const int32_t* woff_ptr2 = woff_ptr1 + (b2 * woff_ext2);
        float* out_ptr = output_data + ((b0 * batch_dim1 * batch_dim2) +
                                        b1 * batch_dim2 + b2) *
                                           lhs_rows * rhs_cols;
        for (int j = 0; j < rhs_cols; ++j) {
          const float batch_scaling_factor = scale_ptr2[j];
          const float batch_offset = static_cast<float>(ioff_ptr2[j]);
          for (int i = 0; i < lhs_rows; ++i) {
            int32_t total = 0;
            for (int k = 0; k < accum_depth; ++k) {
              total +=
                  lhs_ptr2[accum_depth * i + k] * rhs_ptr2[j * accum_depth + k];
            }
            int32_t row_sum = woff_ptr2[i];
            total -= row_sum * batch_offset;
            int idx = lhs_rows * j + i;
            out_ptr[idx] += batch_scaling_factor * total;
          }
        }
      }
    }
  }
}

template <typename T, typename AccumT>
inline void BatchMatMul(const FullyConnectedParams& params,
                        const RuntimeShape& lhs_shape, const T* lhs_data,
                        const RuntimeShape& rhs_shape, const T* rhs_data,
                        const RuntimeShape& output_shape, T* output_data) {
  const RuntimeShape extended_lhs_shape =
      RuntimeShape::ExtendedShape(5, lhs_shape);
  const RuntimeShape extended_rhs_shape =
      RuntimeShape::ExtendedShape(5, rhs_shape);

  const int batch_dim0 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(0), extended_rhs_shape.Dims(0));
  const int batch_dim1 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(1), extended_rhs_shape.Dims(1));
  const int batch_dim2 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(2), extended_rhs_shape.Dims(2));

  const int lhs_ext0 = batch_matmul::extent(extended_lhs_shape, 0);
  const int lhs_ext1 = batch_matmul::extent(extended_lhs_shape, 1);
  const int lhs_ext2 = batch_matmul::extent(extended_lhs_shape, 2);
  const int rhs_ext0 = batch_matmul::extent(extended_rhs_shape, 0);
  const int rhs_ext1 = batch_matmul::extent(extended_rhs_shape, 1);
  const int rhs_ext2 = batch_matmul::extent(extended_rhs_shape, 2);

  // Set params for each matrix multiply.
  const int lhs_rows = extended_lhs_shape.Dims(3);
  const int rhs_cols = extended_rhs_shape.Dims(4);
  const int accum_depth = extended_lhs_shape.Dims(4);

  const int32_t input_offset = params.input_offset;
  const int32_t filter_offset = params.weights_offset;
  const int32_t output_offset = params.output_offset;
  const int32_t output_multiplier = params.output_multiplier;
  const int output_shift = params.output_shift;
  const int32_t output_activation_min = params.quantized_activation_min;
  const int32_t output_activation_max = params.quantized_activation_max;
  TFLITE_DCHECK_LE(output_activation_min, output_activation_max);

  for (int b0 = 0; b0 < batch_dim0; ++b0) {
    const T* lhs_ptr0 = lhs_data + (b0 * lhs_ext0);
    const T* rhs_ptr0 = rhs_data + (b0 * rhs_ext0);
    for (int b1 = 0; b1 < batch_dim1; ++b1) {
      const T* lhs_ptr1 = lhs_ptr0 + b1 * lhs_ext1;
      const T* rhs_ptr1 = rhs_ptr0 + b1 * rhs_ext1;
      for (int b2 = 0; b2 < batch_dim2; ++b2) {
        const T* lhs_ptr2 = lhs_ptr1 + b2 * lhs_ext2;
        const T* rhs_ptr2 = rhs_ptr1 + b2 * rhs_ext2;
        T* out_ptr = output_data +
                     ((b0 * batch_dim1 * batch_dim2) + b1 * batch_dim2 + b2) *
                         lhs_rows * rhs_cols;

        // Profiling: charge the cycles since the last mark to bucket k.
        AamlOpProfile& bp = g_aaml_op_profile;
        const bool bprof = bp.enabled;
        uint64_t bmark = bprof ? aaml_prof_now() : 0;
#define AAML_BMM_MARK(k)                                   \
  do {                                                     \
    if (bprof) {                                           \
      const uint64_t now_ = aaml_prof_now();               \
      bp.bmm_cycles[k] += now_ - bmark;                    \
      bmark = now_;                                        \
    }                                                      \
  } while (0)
        aaml_gemm::InvalidateMatrixCache();
        bool block_matrix_prepared = false;
        bool use_block = batch_matmul::CanBlockRows(
            rhs_ptr2, lhs_ptr2, lhs_rows, accum_depth, input_offset,
            filter_offset);
        bool use_block_requant = use_block;
        AAML_BMM_MARK(kAamlBmmSetup);
        if (bprof) ++bp.bmm_count[kAamlBmmCalls];
        for (int j = 0; j < rhs_cols; ++j) {
          // Identical input rows have identical accumulators and requantized
          // outputs. Check the actual data on every invocation so this also
          // remains correct when attention weights change with the input.
          const bool reuse_row =
              j > 0 && lhs_rows >= 16 && accum_depth >= 16 &&
              batch_matmul::RowsEqual(rhs_ptr2 + j * accum_depth, rhs_ptr2,
                                      accum_depth);
          AAML_BMM_MARK(kAamlBmmReuseCheck);
          if (reuse_row) {
            std::memcpy(out_ptr + j * lhs_rows, out_ptr,
                        lhs_rows * sizeof(T));
            AAML_BMM_MARK(kAamlBmmReuseCopy);
            if (bprof) ++bp.bmm_count[kAamlBmmRowsReused];
            continue;
          }
          if (use_block) {
            int block_rows = 1;
            while (block_rows < aaml_gemm::kBlockRows &&
                   j + block_rows < rhs_cols &&
                   !batch_matmul::RowsEqual(
                       rhs_ptr2 + (j + block_rows) * accum_depth, rhs_ptr2,
                       accum_depth)) {
              ++block_rows;
            }
            AAML_BMM_MARK(kAamlBmmGroup);
            if (block_rows > 1 && use_block_requant) {
              if (batch_matmul::TryBlockRequant(
                      rhs_ptr2 + j * accum_depth, lhs_ptr2, block_rows,
                      lhs_rows, accum_depth, input_offset, filter_offset,
                      output_multiplier, output_shift, output_offset,
                      output_activation_min, output_activation_max,
                      &block_matrix_prepared, out_ptr + j * lhs_rows,
                      lhs_rows)) {
                AAML_BMM_MARK(kAamlBmmBlockGemm);
                if (bprof) {
                  ++bp.bmm_count[kAamlBmmBlocks];
                  bp.bmm_count[kAamlBmmBlockRows] += block_rows;
                  bp.bmm_count[kAamlBmmRequantRows] += block_rows;
                }
                j += block_rows - 1;
                continue;
              }
              use_block_requant = false;
            }
            if (block_rows > 1) {
              const int32_t* block_acc = batch_matmul::TryDotRowsBlock(
                  rhs_ptr2 + j * accum_depth, lhs_ptr2, block_rows, lhs_rows,
                  accum_depth, input_offset, filter_offset,
                  &block_matrix_prepared);
              AAML_BMM_MARK(kAamlBmmBlockGemm);
              if (block_acc) {
                for (int r = 0; r < block_rows; ++r) {
                  for (int i = 0; i < lhs_rows; ++i) {
                    const AccumT total = block_acc[i * aaml_gemm::kBlockRows + r];
                    int32_t total_scaled = MultiplyByQuantizedMultiplier(
                        total, output_multiplier, output_shift);
                    total_scaled += output_offset;
                    total_scaled = std::max(total_scaled, output_activation_min);
                    total_scaled = std::min(total_scaled, output_activation_max);
                    out_ptr[(j + r) * lhs_rows + i] =
                        static_cast<T>(total_scaled);
                  }
                }
                AAML_BMM_MARK(kAamlBmmBlockRequant);
                if (bprof) {
                  ++bp.bmm_count[kAamlBmmBlocks];
                  bp.bmm_count[kAamlBmmBlockRows] += block_rows;
                  bp.bmm_count[kAamlBmmOutputs] += block_rows * lhs_rows;
                }
                j += block_rows - 1;
                continue;
              }
              use_block = false;
            }
          }
          const int32_t* gemm_acc = batch_matmul::TryDotRows(
              rhs_ptr2 + j * accum_depth, lhs_ptr2, lhs_rows, accum_depth,
              input_offset, filter_offset);
          AAML_BMM_MARK(kAamlBmmRowGemm);
          if (bprof) {
            ++bp.bmm_count[kAamlBmmSingleRows];
            if (!gemm_acc) ++bp.bmm_count[kAamlBmmCpuMacRows];
            bp.bmm_count[kAamlBmmOutputs] += lhs_rows;
          }
          for (int i = 0; i < lhs_rows; ++i) {
            AccumT total = gemm_acc ? gemm_acc[i] : 0;
            if (!gemm_acc) {
              for (int k = 0; k < accum_depth; ++k) {
                AccumT lhs_val = lhs_ptr2[accum_depth * i + k];
                AccumT rhs_val = rhs_ptr2[accum_depth * j + k];
                total += (lhs_val + filter_offset) * (rhs_val + input_offset);
              }
            }
            int32_t total_scaled = MultiplyByQuantizedMultiplier(
                total, output_multiplier, output_shift);
            total_scaled += output_offset;
            total_scaled = std::max(total_scaled, output_activation_min);
            total_scaled = std::min(total_scaled, output_activation_max);
            const int idx = lhs_rows * j + i;
            out_ptr[idx] = static_cast<T>(total_scaled);
          }
          AAML_BMM_MARK(kAamlBmmRowRequant);
        }
#undef AAML_BMM_MARK
      }
    }
  }
}

}  // namespace reference_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_BATCH_MATMUL_H_
