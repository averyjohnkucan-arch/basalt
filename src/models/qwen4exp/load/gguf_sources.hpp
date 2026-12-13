#pragma once
#include "basalt/models/qwen4exp/kernels/gguf_operands.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include <array>
#include <sstream>
#include <stdexcept>

namespace basalt::models::qwen4exp {

// One-copy packs move the mix matrices out of mtp/dense and place them with the
// target's FP8 planes. A raw target has no such planes to lend the draft model.
inline bool companion_mix_present(const std::string& index, uint64_t bytes, std::string& err) {
    std::map<std::string, std::pair<int, int>> required;
    for (const char* prefix : {"attn_hyper_connection.", "mlp_hyper_connection.", "hyper_connection_mixer."}) {
        required[std::string(prefix) + "input_mix_weight_down.weight"] = {256, 8192};
        required[std::string(prefix) + "input_mix_weight_up.weight"] = {8192, 256};
    }
    std::istringstream lines(index);
    std::string line;
    while (std::getline(lines, line)) {
        std::istringstream row(line);
        std::string name, kind;
        if (!(row >> name)) continue;
        const auto expected = required.find(name);
        if (expected == required.end()) continue;
        int rows, columns;
        uint64_t offset, size;
        if (!(row >> kind >> rows >> columns >> offset >> size) || kind != "bf16" ||
            std::pair{rows, columns} != expected->second || offset > bytes || size > bytes - offset ||
            size != (uint64_t) rows * columns * sizeof(uint16_t)) {
            err = "Incompatible companion MTP mix matrix: " + name;
            return false;
        }
        required.erase(expected);
    }
    if (required.empty()) return true;
    err = "Companion MTP lacks " + required.begin()->first +
          ". Use a Qwen4 pack with all six BF16 mix matrices in mtp/dense";
    return false;
}

// Borrow only the native MTP sections. The target keeps its own output head, vocabulary and every target weight.
inline bool qwen_companion_mtp(const std::string& path, core::ModelSources& out, std::string& err) {
    core::ModelFile file;
    if (!file.open(path, err) || !file.load_meta(err)) return false;
    const auto* kv = file.meta().get("gguf_kv");
    const auto* arch = kv ? kv->get("general.architecture") : nullptr;
    const auto* pre = kv ? kv->get("tokenizer.ggml.pre") : nullptr;
    if (file.raw_gguf() || !arch || arch->s != "qwen4exp" || !pre || pre->s != "qwen4") {
        err = "The companion MTP needs a published Qwen4-35B-A3B pack with its original tokenizer";
        return false;
    }
    const std::map<std::string, int> geometry{{"block_count", 40}, {"embedding_length", 2048},
        {"expert_count", 256}, {"expert_feed_forward_length", 512}, {"attention.head_count", 16},
        {"attention.head_count_kv", 2}};
    for (const auto& [name, expected] : geometry) {
        const auto* value = kv->get("qwen4exp." + name);
        if (!value || value->i64() != expected) {
            err = "Incompatible companion MTP geometry: " + name;
            return false;
        }
    }
    out.mtp_dense = file.range("mtp/dense");
    out.mtp_dense_index = file.range("mtp/dense.index");
    out.mtp_experts = file.range("mtp/experts");
    out.mtp_draft_vocab = file.range("mtp/draft_vocab");
    if (out.mtp_dense.empty() || out.mtp_dense_index.empty() || out.mtp_experts.empty()) {
        err = "The companion pack lacks its native MTP sections";
        return false;
    }
    std::vector<uint8_t> index;
    if (!core::read_range(out.mtp_dense_index, index, err)) return false;
    return companion_mix_present(std::string(index.begin(), index.end()), out.mtp_dense.bytes, err);
}

// Prepare read-only byte ranges for the original Q8_K_XL GGUFs. No model data is written.
inline bool native_q8_sources(const std::vector<std::string>& paths, core::ModelSources& out, std::string& err) {
    try {
        GgufModel model(paths);
        const auto integer = [&](const char* key) {
            const auto* v = model.meta().get(key);
            if (!v || !v->is_num())
                throw std::runtime_error(std::string("missing GGUF key ") + key);
            return (int)v->num();
        };
        const int layers = integer("qwen4exp.block_count") - integer("qwen4exp.nextn_predict_layers");
        const int experts = integer("qwen4exp.expert_count"), width = integer("qwen4exp.embedding_length");
        if (layers != 40 || width != 2048 || experts != 256 || paths.size() != 2)
            throw std::runtime_error("expected the Qwen4-35B-A3B split UD-Q8_K_XL geometry");
        std::ostringstream layout, rows;
        uint64_t expert_bytes = 0, arena = 0;
        size_t count = 0;
        out.expert_planes.resize(layers);
        for (int l = 0; l < layers; ++l) {
            uint64_t blob = 0;
            for (const char* role : {"gate", "up", "down"}) {
                const std::string name = "blk." + std::to_string(l) + ".ffn_" + role + "_exps.weight";
                size_t shard = 0;
                const auto* t = model.find(name, &shard);
                const bool down = std::string(role) == "down";
                if (!t || t->shape != std::vector<uint64_t>{down ? 512u : 2048u, down ? 2048u : 512u, 256u} ||
                    t->type != 8 || !model.in_bounds(*t, shard))
                    throw std::runtime_error("invalid Q8_0 expert plane " + name);
                const auto bytes = tensor_payload_bytes(*t);
                const auto& f = model.shard(shard);
                out.expert_planes[l].emplace_back(f.path(), f.data_start() + t->offset, bytes);
                blob += bytes / experts;
            }
            layout << l << " 8 8 " << expert_bytes << ' ' << blob << '\n';
            expert_bytes += blob * experts;
        }
        out.dense = core::FileRange(paths.front());
        out.experts = core::FileRange(paths.front());
        out.experts_layout = core::FileRange::metadata(
            "GGUF expert layout", "# experts v5: layer gu_type d_type offset blob_bytes (n_expert 256, total " +
                                      std::to_string(expert_bytes) + ")\n" + layout.str());
        // Keep combined projections as disjoint row views on the original tensor storage.
        const std::map<std::string, std::pair<std::string, std::string>> combined = {
            {"attn_qkv_gate", {"attn_qkv", "attn_gate"}},
            {"ssm_beta_alpha", {"ssm_beta", "ssm_alpha"}},
            {"hc_attn_down_inject", {"hc_attn_down", "hc_attn_inject"}},
            {"hc_ffn_down_inject", {"hc_ffn_down", "hc_ffn_inject"}}};
        std::vector<std::shared_ptr<VirtualGguf>> views;
        for (size_t s = 0; s < model.size(); ++s) {
            const auto& f = model.shard(s);
            auto view = std::make_shared<VirtualGguf>();
            view->meta = f.metadata();
            if (s == 0) {
                view->meta.at("qwen4exp.block_count").u = layers;
                view->meta.at("qwen4exp.nextn_predict_layers").u = 0;
            }
            for (const auto& t : f.tensors()) {
                if (!model.in_bounds(t, s))
                    throw std::runtime_error("tensor outside GGUF shard: " + t.name);
                if (t.name.starts_with("blk.40."))
                    continue; // the independent draft block is outside the trunk
                TensorInfo src = t;
                src.offset += f.data_start();
                const size_t dot = src.name.starts_with("blk.") ? src.name.find('.', 4) : std::string::npos;
                const std::string prefix = dot == std::string::npos ? "" : src.name.substr(0, dot + 1);
                std::string suffix = src.name.substr(prefix.size());
                const auto split = combined.find(suffix.substr(0, suffix.find('.')));
                std::vector<TensorInfo> entries;
                if (split != combined.end()) {
                    const uint64_t last = split->first == "attn_qkv_gate"    ? 4096
                                          : split->first == "ssm_beta_alpha" ? 32
                                                                             : 4;
                    if (src.shape.size() != 2 || src.shape[1] <= last)
                        throw std::runtime_error("bad fused matrix " + src.name);
                    TensorInfo a = src, b = src;
                    a.shape[1] -= last;
                    b.shape[1] = last;
                    b.offset += tensor_payload_bytes(a);
                    if (tensor_payload_bytes(a) + tensor_payload_bytes(b) != tensor_payload_bytes(src))
                        throw std::runtime_error("unaligned GGUF split " + src.name);
                    a.name = prefix + split->second.first + ".weight";
                    b.name = prefix + split->second.second + ".weight";
                    entries = {a, b};
                } else
                    entries = {src};
                for (const auto& v : entries) {
                    view->tensors.push_back(v);
                    if (v.name == "per_layer_token_embd.weight") {
                        out.ple_shard = f.path();
                        continue;
                    }
                    if (v.name.ends_with("_exps.weight"))
                        continue;
                    if (s != 0)
                        throw std::runtime_error("unexpected second-shard trunk tensor: " + v.name);
                    const uint64_t n0 = v.shape.at(0), n1 = v.shape.size() == 1 ? 0 : v.elements() / n0;
                    const uint64_t size = tensor_payload_bytes(v);
                    const bool raw_projection =
                        !prefix.empty() &&
                        (v.name.ends_with(".attn_qkv.weight") || v.name.ends_with(".attn_gate.weight") ||
                         v.name.ends_with(".ssm_out.weight") || v.name.ends_with(".attn_q.weight") ||
                         v.name.ends_with(".attn_k.weight") || v.name.ends_with(".attn_v.weight") ||
                         v.name.ends_with(".attn_output.weight") ||
                         (v.name.ends_with("_shexp.weight") && !v.name.ends_with("_inp_shexp.weight")));
                    if (raw_projection && v.type != 30)
                        throw std::runtime_error("expected native BF16 projection " + v.name);
                    const bool native = raw_projection || v.name == "output.weight" || v.name == "token_embd.weight";
                    // The router is stored in F32. Some HC and SSM gate operands are Q8_0. Basalt's
                    // BF16 operator ABI must dispatch according to each operand's actual GGUF type.
                    const bool router =
                        v.name.ends_with("ffn_gate_inp.weight") || v.name.ends_with("ffn_gate_inp_shexp.weight");
                    const int kind = v.type == 0    ? (router ? kernels::kGgufRouterOperand : 2)
                                     : v.type == 1  ? 5
                                     : v.type == 30 ? 4
                                     : v.type == 8  ? kernels::kGgufQ8Operand
                                                    : -1;
                    if (kind < 0)
                        throw std::runtime_error("unsupported GGUF operand: " + v.name);
                    const uint64_t dst = native ? 0 : size;
                    rows << v.name << " 0 " << (native ? 0 : kind) << ' ' << (native ? 0 : v.offset) << ' '
                         << (native ? 0 : size) << ' ' << arena << ' ' << dst << ' ' << n0 << ' ' << n1 << ' '
                         << (native ? 8 : 0) << " 0 " << (native ? 32 : 1) << " 0 0 0 0 0 0 0\n";
                    arena += (dst + 255u) & ~uint64_t(255u);
                    ++count;
                }
            }
            views.push_back(std::move(view));
        }
        if (out.ple_shard.empty())
            throw std::runtime_error("GGUF PLE shard missing");
        out.dense_index = core::FileRange::metadata("GGUF tensor index", "# dense index v3\n# align 256 pool " +
                                                                             std::to_string(arena) + " tensors " +
                                                                             std::to_string(count) + "\n" + rows.str());
        for (size_t s = 0; s < views.size(); ++s)
            gguf_register_virtual(paths[s], std::move(views[s]));
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}
} // namespace basalt::models::qwen4exp
