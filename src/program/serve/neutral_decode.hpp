// A private neutral prefix. Its host data outlives the ordinary checkpoint chain.
#pragma once

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/model/adapter.hpp"

#include <algorithm>
#include <new>
#include <vector>

namespace basalt::program::serve {

struct NeutralDecode {
    using Images = std::vector<core::ConversationImageKey>;
    using Tokens = std::vector<int32_t>;
    using Chain = std::vector<core::ConversationCheckpoint>;
    model::ModelSession* owner{};
    Tokens ids;
    Images imgs;
    std::vector<uint8_t> bytes;

    bool pending() const { return owner != nullptr; }

    static bool prefix(const Tokens& sub, const Images& media, const Tokens& full, const Images& all) {
        if (sub.size() > full.size() || !std::equal(sub.begin(), sub.end(), full.begin())) return false;
        const auto end = std::find_if(all.begin(), all.end(), [&](const auto& i) { return i.start >= (int64_t) sub.size(); });
        return std::equal(media.begin(), media.end(), all.begin(), end);
    }

    // A missing snapshot still owns cleanup. Only ordinary memory pressure or a refused save can skip the copy.
    template<class Copy = decltype(&core::running_copy_out)>
    model::Result capture(model::ModelSession& s, const Tokens& tokens, const Images& images, int64_t p, bool cache,
                          Copy copy = core::running_copy_out) {
        owner = &s;
        if (p < 0 || p >= (int64_t) tokens.size()) return {model::Status::Error, "invalid decode anchor"};
        if (!cache || p == 0) return {};
        core::RunningState state;
        try {
            const auto r = s.running_state(p, true, state);
            if (r.status == model::Status::Refused) return {};
            if (!r.ok()) return r;
            if (!state.bytes()) return {};
            ids.assign(tokens.begin(), tokens.begin() + p);
            for (const auto& i : images) if (i.start < p) imgs.push_back(i);
            bytes.resize(state.bytes());
        } catch (const std::bad_alloc&) {
            bytes.clear();
            return {};
        }
        std::copy(state.head.begin(), state.head.end(), bytes.begin());
        std::string error;
        if (!copy(state, bytes.data(), error)) return {model::Status::Error, error};
        return {};
    }

    model::Result activate(model::ModelSession& s) const {
        if (owner != &s) return {model::Status::Error, "decode direction changed physical sessions"};
        return s.set_control_vector(true);
    }

    // Either publish the exact neutral prefix or discard the conversation. Device failures retire the engine
    // before BDONE, without trimming pages whose last use is uncertain.
    template<class Copy = decltype(&core::running_copy_in)>
    model::Result finish(model::ModelSession& s, bool swapped, Tokens& tokens, Images& images, Chain& checks,
                         bool& keep, Copy copy = core::running_copy_in) {
        keep = false;
        if (owner != &s) return {model::Status::Error, "decode completion on another session"};
        if (auto r = s.set_control_vector(false); !r.ok()) return r;
        if (auto r = s.drain_decode_vector(); !r.ok()) return r;
        if (!swapped && !bytes.empty() && prefix(ids, imgs, tokens, images)) {
            const auto p = (int64_t) ids.size();
            core::RunningState state;
            if (auto r = s.running_state(p, false, state); !r.ok()) return r;
            if (state.bytes() == bytes.size()) {
                std::string error;
                if (!copy(state, bytes.data(), error)) return {model::Status::Error, error};
                if (auto r = s.running_restored(p, bytes.data()); !r.ok()) return r;
                if (auto r = s.set_history(ids.data(), p); !r.ok()) return r;
                s.kv_trim(p);
                tokens = std::move(ids);
                images = std::move(imgs);
                std::erase_if(checks, [&](const auto& c) { return !prefix(c.ids, c.imgs, tokens, images); });
                keep = true;
            }
        }
        if (!keep) {
            if (!swapped) s.kv_trim(0);
            tokens.clear();
            images.clear();
            checks.clear();
        }
        *this = {};
        return {};
    }
};

}   // namespace basalt::program::serve
