// Exercise two consecutive Q8 injection rows that share one BF16 conversion buffer.
#include "models/qwen4exp/load/gguf_sources.hpp"
#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <string>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (false)

int main() {
    namespace k = basalt::kernels;
    using basalt::models::qwen4exp::companion_mix_present;
    std::string err, index;
    for (const char* prefix : {"attn_hyper_connection.", "mlp_hyper_connection.", "hyper_connection_mixer."}) {
        CHECK(!companion_mix_present(index, 4194304, err));
        index += std::string(prefix) + "input_mix_weight_down.weight bf16 256 8192 0 4194304\n";
        index += std::string(prefix) + "input_mix_weight_up.weight bf16 8192 256 0 4194304\n";
    }
    CHECK(companion_mix_present(index, 4194304, err));
    CHECK(!companion_mix_present(index, 4194303, err));
    err.clear();

    std::array<uint8_t, 68> rows{};
    for (int offset : {0, 34}) {
        rows[offset + 1] = 0x3c;   // FP16 scale 1
        for (int j = 2; j < 34; ++j) rows[offset + j] = offset == 0 ? 1 : 2;
    }
    uint8_t* raw = nullptr;
    CHECK(cudaMalloc(&raw, rows.size()) == cudaSuccess);
    CHECK(cudaMemcpy(raw, rows.data(), rows.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    const void *a = nullptr, *b = nullptr;
    CHECK(k::gguf_operand(7, "hc_attn_inject.weight", k::kGgufQ8Operand, raw, 32, a, err));
    CHECK(k::gguf_operand(8, "hc_attn_inject.weight", k::kGgufQ8Operand, raw + 34, 32, b, err));
    CHECK(a == b);
    CHECK(!k::gguf_can_read_ahead(8) && k::gguf_can_read_ahead(9));
    std::array<uint16_t, 32> values{};
    for (int layer : {7, 8, 7}) {
        k::gguf_prepare_operands(layer, nullptr);
        CHECK(cudaMemcpy(values.data(), a, sizeof(values), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (const uint16_t value : values) CHECK(value == (layer == 7 ? 0x3f80 : 0x4000));
    }
    CHECK(cudaFree(raw) == cudaSuccess);
    return 0;
}
