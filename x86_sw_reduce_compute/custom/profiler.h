#ifndef X86_SW_CUSTOM_PROFILER_H_
#define X86_SW_CUSTOM_PROFILER_H_

#include <stdint.h>
#include "tensorflow/lite/micro/micro_profiler_interface.h"

uint64_t get_tick(void);

// Each pair counts the TFLM op invocation scope around its Eval callback.
// This scope also includes MicroGraph's temporary-allocation reset after Eval.
// Function definitions are under tensorflow/lite/micro/kernels/.
// add.cc: AddEval()
extern uint64_t add_cycles, add_calls;
// batch_matmul.cc: BatchMatMulEval() (the project patch)
extern uint64_t batch_matmul_cycles, batch_matmul_calls;
// cast.cc: Eval()
extern uint64_t cast_cycles, cast_calls;
// dequantize.cc: DequantizeEval()
extern uint64_t dequantize_cycles, dequantize_calls;
// fully_connected.cc: Eval()
extern uint64_t fully_connected_cycles, fully_connected_calls;
// gather.cc: Eval()
extern uint64_t gather_cycles, gather_calls;
// reduce.cc: EvalMean()
extern uint64_t mean_cycles, mean_calls;
// mul.cc: MulEval()
extern uint64_t mul_cycles, mul_calls;
// quantize_common.cc: EvalQuantizeReference(), registered by quantize.cc
extern uint64_t quantize_cycles, quantize_calls;
// reshape.cc: Eval()
extern uint64_t reshape_cycles, reshape_calls;
// elementwise.cc: RsqrtEval()
extern uint64_t rsqrt_cycles, rsqrt_calls;
// softmax.cc: SoftmaxEval()
extern uint64_t softmax_cycles, softmax_calls;
// squared_difference.cc: SquaredDifferenceEval()
extern uint64_t squared_difference_cycles, squared_difference_calls;
// strided_slice.cc: Eval()
extern uint64_t strided_slice_cycles, strided_slice_calls;
// sub.cc: SubEval()
extern uint64_t sub_cycles, sub_calls;
// tanh.cc: TanhEval()
extern uint64_t tanh_cycles, tanh_calls;
// transpose.cc: Eval(), calling reference_ops::Transpose() in transpose.h
extern uint64_t transpose_cycles;
extern uint64_t transpose_calls;

void reset_op_profile(void);
void print_op_profile(void);

// MicroGraph::InvokeSubgraph() calls BeginEvent/EndEvent around each Eval().
class OpProfiler : public tflite::MicroProfilerInterface {
 public:
  uint32_t BeginEvent(const char* tag) override;
  void EndEvent(uint32_t event_handle) override;

 private:
  struct ActiveEvent {
    const char* tag;
    uint64_t start;
  };
  static const uint32_t kMaxDepth = 16;
  ActiveEvent active_[kMaxDepth];
  uint32_t depth_ = 0;
};

#endif  // X86_SW_CUSTOM_PROFILER_H_
