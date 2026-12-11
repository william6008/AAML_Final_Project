#ifndef AAML_REDUCE_COMPUTE_H_
#define AAML_REDUCE_COMPUTE_H_

#include <cstdint>
#include <vector>

namespace tflite {
struct Model;
}

// Returns a rewritten host model, or an empty vector for an unsupported graph.
std::vector<uint8_t> ReduceBertCompute(const tflite::Model& source);

#endif
