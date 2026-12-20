#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/control_vectors.hpp"
#include "basalt/kernels/cvec.hpp"
#include "basalt/log.hpp"


#include "basalt/core/model_file.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace basalt::model {

// --control-vector-scaled: llama.cpp's `common_control_vector_load` (every file's `direction.<l>` times its scale,
// summed; layer 0 has none) and `llama_adapter_cvec::apply` with the projection-mode patch (project: the unit
// direction and its norm as the scale), into the tables `cvec_upload` takes.  `summary` is what INFO reports.
bool load_control_vectors(const ControlVectorOptions& o, int64_t L, int64_t N, int64_t streams,
                          const char* model_hint, bool strict, std::string& summary, std::string& err) {
    if (o.mode == 2) {
        if (N != 2048 || L != 40 || o.files.size() != 1) { err = "Qwen4-35B writer-edit geometry mismatch"; return false; }
        const auto& path = o.files[0].first;
        uint64_t bytes = 0;
        std::vector<uint8_t> file;
        if (!basalt::platform::file_size(path, bytes) || bytes != 1297912 ||
            !basalt::core::read_range(basalt::core::FileRange(path), file, err)) {
            err = "Expected the published Qwen4 rank-2 edit.safetensors"; return false;
        }
        uint64_t header_len = 0; std::memcpy(&header_len, file.data(), 8);
        if (header_len > file.size()-8) { err = "Invalid safetensors header"; return false; }
        basalt::core::Json header;
        if (!basalt::core::parse_json((const char*)file.data()+8, header_len, header, err)) return false;
        const size_t start = 8 + (size_t)header_len;
        auto data = [&](const std::string& name, bool matrix) -> const uint8_t* {
            const auto* t = header.get(name);
            if (!t) return nullptr;
            const auto *dtype=t->get("dtype"), *shape=t->get("shape"), *off=t->get("data_offsets");
            if (!dtype || dtype->s!="F32" || !shape || !shape->is_array() || !off || off->items.size()!=2) return nullptr;
            if (matrix ? (shape->items.size()!=2 || shape->items[0].u64()!=(uint64_t)N || shape->items[1].u64()!=2)
                       : (shape->items.size()!=1 || shape->items[0].u64()!=1)) return nullptr;
            const uint64_t at=off->items[0].u64(), end=off->items[1].u64(), need=matrix?2*N*sizeof(float):sizeof(float);
            if (at>file.size()-start || end<at || end>file.size()-start || end-at!=need) return nullptr;
            return file.data()+start+at;
        };
        std::vector<float> basis((size_t)L*N*2, 0), strength((size_t)L, 0);
        for (int l=8;l<=33;++l) {
            const std::string prefix = "model.language_model.layers." + std::to_string(l) + ".";
            int writers=0;
            for (const auto& [name, item] : header.members) {
                if (!name.starts_with(prefix) || !name.ends_with(".B")) continue;
                const std::string writer=name.substr(prefix.size(),name.size()-prefix.size()-2);
                if (writer!="self_attn.o_proj.weight" && writer!="linear_attn.out_proj.weight" && writer!="mlp.shared_expert.down_proj.weight" && writer!="mlp.experts.down_proj") { err="Unknown residual writer"; return false; }
                const auto *b=data(name,true), *s=data(name.substr(0,name.size()-1)+"s",false);
                float scale=0; if (s) std::memcpy(&scale,s,sizeof(scale));
                if (!b || scale!=1.5f) { err="Invalid writer basis or strength"; return false; }
                float* dst=basis.data()+(size_t)l*N*2;
                if (writers && std::memcmp(dst,b,2*N*sizeof(float))) { err="Published writer bases differ within a layer"; return false; }
                if (writers++==0) std::memcpy(dst,b,2*N*sizeof(float));
                strength[l]=scale;
            }
            if (writers!=3) { err="Expected three Qwen4 writers at layer "+std::to_string(l); return false; }
        }
        summary="qwen4-writers:8-33:rank2";
        return basalt::kernels::cvec_upload(basis,strength,2,8,33,N,streams,err);
    }
    std::vector<float> data((size_t) (L * N), 0.0f);
    std::vector<bool> have((size_t) L, false);
    for (const auto& [path, scale] : o.files) {
        try {
            basalt::GgufFile f(path);
            const basalt::MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            const basalt::MetaValue* hint = f.get("controlvector.model_hint");
            if (hint != nullptr && hint->s != model_hint) {
                if (strict) {
                    err = path + ": vector is for " + hint->s + ", expected " + model_hint;
                    return false;
                }
                basalt::log::warn("basalt generate", "%s was made for '%s', expected '%s'", path.c_str(), hint->s.c_str(), model_hint);
            }
            int found = 0;
            for (const basalt::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
                if (l < 1 || l >= L) continue;   // layer 0 has no vector; past the model is ignored, as in llama.cpp
                if (t.type != 0 || t.elements() != (uint64_t) N) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32";
                    return false;
                }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                for (int64_t j = 0; j < N; ++j) data[(size_t) (l * N + j)] += scale * src[j];
                have[(size_t) l] = true;
                ++found;
            }
            if (found == 0) { err = path + ": no direction.<layer> tensors"; return false; }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    const int first = o.first <= 0 ? 1 : o.first;
    const int last = (o.last <= 0 || o.last >= L) ? (int) L - 1 : o.last;
    const int single = o.mode == 0 ? o.single : -1;
    if (single >= 0 && (single >= L || !have[(size_t) single])) {
        err = "--cvec-dir single:" + std::to_string(single) + ": the vector has no direction for that layer";
        return false;
    }
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t src = single >= 0 ? single : l;
        if (!have[(size_t) src]) continue;
        const float* d = data.data() + (size_t) (src * N);
        if (o.mode == 0) {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[(size_t) l] = (float) nrm;
            for (int64_t j = 0; j < N; ++j) dir[(size_t) (l * N + j)] = (float) (d[j] / nrm);
        } else {
            s[(size_t) l] = 1.0f;
            std::copy(d, d + N, dir.begin() + (size_t) (l * N));
        }
        ++steered;
    }
    if (steered == 0) { err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last); return false; }
    if (!basalt::kernels::cvec_upload(dir, s, o.mode, first, last, N, streams, err)) return false;
    summary = std::string(o.mode == 0 ? "project" : "add") + ":" + std::to_string(first) + "-" + std::to_string(last) +
              (single >= 0 ? ":single" + std::to_string(single) : "");
    // the line llama.cpp's patched build prints, so a log shows the same thing
    basalt::log::info("basalt generate", "control vector mode = %s, dir = %s, layers %d..%d (%d steered)",
                 o.mode == 0 ? "project" : "add", single >= 0 ? "single" : "per-layer", first, last, steered);
    return true;
}

}  // namespace basalt::model
