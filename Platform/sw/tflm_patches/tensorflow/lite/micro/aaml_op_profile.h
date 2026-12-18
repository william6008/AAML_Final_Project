#ifndef TENSORFLOW_LITE_MICRO_AAML_OP_PROFILE_H_
#define TENSORFLOW_LITE_MICRO_AAML_OP_PROFILE_H_

// Optional per-op mcycle profiler. It is disabled by default (zeroed in BSS),
// so the graded `t` inference only pays one branch per node. The `l -> o`
// menu item enables it around a single Invoke and prints the breakdown.

#include <stdint.h>

constexpr int kAamlProfMaxOpCodes = 256;
constexpr int kAamlProfMaxNodes = 512;

struct AamlOpProfile {
  bool enabled;
  // Indexed by BuiltinOperator code.
  uint64_t op_cycles[kAamlProfMaxOpCodes];
  uint32_t op_calls[kAamlProfMaxOpCodes];
  // Indexed by node (operator) index in subgraph 0.
  uint64_t node_cycles[kAamlProfMaxNodes];
  uint16_t node_code[kAamlProfMaxNodes];
  uint32_t node_elems[kAamlProfMaxNodes];  // output element count
  uint32_t nodes_skipped;
  uint32_t nodes_filled;
  // aaml_gemm::DotRows breakdown; source 1 = FullyConnected, 2 = BatchMatMul.
  uint64_t gemm_prep_cycles[3];  // validation, packing, cache clean
  uint64_t gemm_npu_cycles[3];   // NPU command issue + execution
  uint64_t gemm_post_cycles[3];  // result invalidate, tail correction
  uint64_t gemm_matrix_bytes[3]; // matrix bytes streamed by the NPU
  uint32_t gemm_calls[3];
  // BATCH_MATMUL breakdown (see kAamlBmm* below).
  uint64_t bmm_cycles[10];
  uint32_t bmm_count[9];
  // Optional analysis hook (x86 tools only; always null on the board).
  // Called after each invoked node with its TfLiteNode* (user_data holds the
  // kernel's Prepare-time OpData) and its first output TfLiteEvalTensor*.
  void (*after_node)(int node, int builtin_code, void* tflite_node,
                     void* output_eval_tensor);
};

extern AamlOpProfile g_aaml_op_profile;

// BATCH_MATMUL cycle buckets.
enum {
  kAamlBmmTranspose = 0,  // Eval: TransposeRowsColumns of rhs / lhs
  kAamlBmmSetup,          // matrix cache invalidate + CanBlockRows
  kAamlBmmReuseCheck,     // memcmp of each row against row 0
  kAamlBmmReuseCopy,      // memcpy of a reused output row
  kAamlBmmGroup,          // memcmps that size a block
  kAamlBmmBlockGemm,      // block command (INT32, or INT8 with NPU requant)
  kAamlBmmBlockRequant,   // CPU requant of block INT32 results
  kAamlBmmRowGemm,        // TryDotRows, single row
  kAamlBmmRowRequant,     // CPU requant (and CPU MAC fallback), single row
  kAamlBmmBuckets
};
// BATCH_MATMUL event counts.
enum {
  kAamlBmmCalls = 0, kAamlBmmRowsReused, kAamlBmmBlocks, kAamlBmmBlockRows,
  kAamlBmmSingleRows, kAamlBmmCpuMacRows, kAamlBmmOutputs, kAamlBmmTransposeBytes,
  kAamlBmmRequantRows
};

static inline uint64_t aaml_prof_now() {
#if defined(__riscv)
  uint32_t hi, lo, hi2;
  do {
    __asm__ volatile("csrr %0, mcycleh" : "=r"(hi));
    __asm__ volatile("csrr %0, mcycle" : "=r"(lo));
    __asm__ volatile("csrr %0, mcycleh" : "=r"(hi2));
  } while (hi != hi2);
  return ((uint64_t)hi << 32) | lo;
#elif defined(__x86_64__)
  uint32_t lo, hi;
  __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
  return ((uint64_t)hi << 32) | lo;
#else
  return 0;
#endif
}

#endif  // TENSORFLOW_LITE_MICRO_AAML_OP_PROFILE_H_
