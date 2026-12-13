#pragma once
#include <cstdint>
#include <string>
namespace basalt::kernels {
// Single-slot, per-layer multiply scratch for original GGUF operands used by BF16 arithmetic kernels.
bool gguf_operand(int layer, const std::string& role, int kind, const void* raw, int64_t n, const void*& compute,
                  std::string& err);
void gguf_prepare_operands(int64_t layer, void* stream);
} // namespace basalt::kernels
