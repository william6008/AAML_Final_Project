#include "profiler.h"

#include <algorithm>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

// x86 TSC ticks, not the FPGA RISC-V mcycle counter.
uint64_t get_tick(void)
{
    uint32_t low, high;

    __asm__ volatile("lfence\n\t"
                     "rdtsc\n\t"
                     "lfence"
                     : "=a"(low), "=d"(high)
                     :
                     : "memory");

    return ((uint64_t)high << 32) | low;
}

// Tags are passed by MicroGraph::InvokeSubgraph() around each kernel Eval().
#define PROFILED_OPS(X)                         \
    X(add, "ADD")                               \
    X(batch_matmul, "BATCH_MATMUL")             \
    X(cast, "CAST")                             \
    X(dequantize, "DEQUANTIZE")                 \
    X(fully_connected, "FULLY_CONNECTED")     \
    X(gather, "GATHER")                         \
    X(mean, "MEAN")                             \
    X(mul, "MUL")                               \
    X(quantize, "QUANTIZE")                     \
    X(reshape, "RESHAPE")                       \
    X(rsqrt, "RSQRT")                           \
    X(softmax, "SOFTMAX")                       \
    X(squared_difference, "SQUARED_DIFFERENCE") \
    X(strided_slice, "STRIDED_SLICE")           \
    X(sub, "SUB")                               \
    X(tanh, "TANH")                             \
    X(transpose, "TRANSPOSE")

#define DEFINE_COUNTERS(name, tag) \
    uint64_t name##_cycles = 0;    \
    uint64_t name##_calls = 0;
PROFILED_OPS(DEFINE_COUNTERS)
#undef DEFINE_COUNTERS

void reset_op_profile(void)
{
#define RESET_COUNTERS(name, tag) \
    name##_cycles = 0;            \
    name##_calls = 0;
    PROFILED_OPS(RESET_COUNTERS)
#undef RESET_COUNTERS
}

void print_op_profile(void)
{
    struct ProfileRow {
        const char* tag;
        uint64_t calls;
        uint64_t ticks;
    };
    const ProfileRow rows[] = {
#define MAKE_ROW(name, tag) {tag, name##_calls, name##_cycles},
        PROFILED_OPS(MAKE_ROW)
#undef MAKE_ROW
    };
    ProfileRow sorted[sizeof(rows) / sizeof(rows[0])];
    std::copy(rows, rows + sizeof(rows) / sizeof(rows[0]), sorted);
    std::sort(sorted, sorted + sizeof(sorted) / sizeof(sorted[0]),
              [](const ProfileRow& a, const ProfileRow& b) {
                  if (a.ticks != b.ticks) return a.ticks > b.ticks;
                  return strcmp(a.tag, b.tag) < 0;
              });

    puts("\n=== x86 op profile (TSC ticks) ===");
    for (const ProfileRow& row : sorted) {
        printf("%-20s calls=%" PRIu64 ", x86 TSC ticks=%" PRIu64 "\n",
               row.tag, row.calls, row.ticks);
    }
}

static void record_op(const char* tag, uint64_t ticks)
{
#define RECORD_COUNTERS(name, op_tag) \
    if (strcmp(tag, op_tag) == 0) {   \
        ++name##_calls;               \
        name##_cycles += ticks;       \
        return;                       \
    }
    PROFILED_OPS(RECORD_COUNTERS)
#undef RECORD_COUNTERS
}

uint32_t OpProfiler::BeginEvent(const char* tag)
{
    if (depth_ == kMaxDepth)
        return 0;
    active_[depth_].tag = tag;
    active_[depth_].start = get_tick();
    return ++depth_;
}

void OpProfiler::EndEvent(uint32_t event_handle)
{
    if (event_handle == 0 || event_handle > depth_)
        return;
    const uint64_t end = get_tick();
    const ActiveEvent event = active_[event_handle - 1];
    depth_ = event_handle - 1;
    record_op(event.tag, end - event.start);
}

#undef PROFILED_OPS
