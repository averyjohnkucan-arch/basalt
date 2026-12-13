#pragma once
#include <cstdint>
#include <string>
namespace basalt::kernels {
// The two extra kinds occur only in the in-memory dense index assembled for raw GGUF
// shards. The ordinary loader copies their bytes verbatim. Each layer materializes its
// BF16 multiply inputs into one scratch buffer per role on the consumer's stream.
inline constexpr int kGgufQ8Operand = 6;
inline constexpr int kGgufRouterOperand = 7;
bool gguf_operand(int layer, const std::string& role, int kind, const void* raw, int64_t n, const void*& compute,
                  std::string& err);
// A fused write may only read the next layer early if its shared conversion scratch is ready.
bool gguf_can_read_ahead(int64_t layer);
void gguf_prepare_operands(int64_t layer, void* stream);
} // namespace basalt::kernels
