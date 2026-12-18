#include "basalt/models/qwen4exp/kernels/gguf_operands.hpp"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <map>
#include <vector>
#include <stdexcept>
namespace basalt::kernels {
namespace {
struct Input {
    const void* raw;
    uint16_t* scratch;
    int64_t n;
    int kind;
};
struct Buffer {
    uint16_t* p = nullptr;
    int64_t n = 0;
};
std::map<std::string, Buffer> workspace;
std::map<int, std::vector<Input>> layers;
__global__ void read_operand(Input a) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n)
        return;
    float f;
    if (a.kind == kGgufQ8Operand) {
        const auto* b = (const uint8_t*)a.raw + (i / 32) * 34;
        const uint16_t bits = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        f = __half2float(__ushort_as_half(bits)) * (float)((const int8_t*)(b + 2))[i % 32];
    } else
        f = ((const float*)a.raw)[i];
    a.scratch[i] = __bfloat16_as_ushort(__float2bfloat16_rn(f));
}
} // namespace
bool gguf_operand(int layer, const std::string& role, int kind, const void* raw, int64_t n, const void*& compute,
                  std::string& err) {
    if (!raw || n <= 0 || (kind != kGgufQ8Operand && kind != kGgufRouterOperand)) {
        err = "invalid GGUF multiply operand";
        return false;
    }
    auto& b = workspace[role];
    if (!b.p) {
        if (cudaMalloc(&b.p, n * 2) != cudaSuccess) {
            err = "cannot allocate GGUF per-layer multiply scratch";
            return false;
        }
        b.n = n;
    } else if (b.n != n) {
        err = "inconsistent GGUF operand width for " + role;
        return false;
    }
    compute = b.p;
    layers[layer].push_back({raw, b.p, n, kind});
    return true;
}
bool gguf_can_read_ahead(int64_t layer) {
    return layers.find((int) layer) == layers.end();
}
void gguf_prepare_operands(int64_t layer, void* stream) {
    const auto it = layers.find(layer);
    if (it == layers.end())
        return;
    for (const auto& a : it->second)
        read_operand<<<(unsigned)((a.n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(a);
    if (cudaPeekAtLastError() != cudaSuccess)
        throw std::runtime_error("GGUF multiply operand kernel failed");
}
} // namespace basalt::kernels
