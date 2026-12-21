// The solo and continuous server's direction lifecycle, without a device.
#include "program/serve/neutral_decode.hpp"
#include "basalt/models/qwen4exp/decode/batch_key.hpp"

#include <cstdio>
#include <utility>

using namespace basalt;
using program::serve::NeutralDecode;
using model::Result;

static int failures;
#define CHECK(condition) do { if (!(condition)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); ++failures; } } while (0)

struct Slot final : model::ModelSession {
    bool on{};
    int64_t trimmed = -1;
    std::string events;
    char fault{};
    bool skip{};
    bool wrong_size{};
    Result step(char c) {
        events += c;
        if (c == fault) return {model::Status::Error, "injected failure"};
        return {};
    }
    Result prefill_chunk(const model::PrefillRequest&) override { return {}; }
    Result decode_window(const model::DecodeRequest&) override { return {}; }
    Result set_control_vector(bool enable) override {
        auto r = step(enable ? '+' : '-');
        if (r.ok()) on = enable;
        return r;
    }
    Result drain_decode_vector() override { return step('d'); }
    Result running_state(int64_t p, bool save, core::RunningState& state) override {
        CHECK(p == 3 && !on);
        if (skip) return {model::Status::Refused, "no snapshot"};
        state.head.resize(wrong_size ? 2 : 1, 7);
        return step(save ? 's' : 'r');
    }
    Result running_restored(int64_t p, const uint8_t* data) override {
        CHECK(p == 3 && data[0] == 7);
        return step('v');
    }
    Result set_history(const int32_t* ids, int64_t p) override {
        CHECK(p == 3 && ids[2] == 3);
        return step('h');
    }
    void kv_trim(int64_t p) override { trimmed = p; events += 't'; }
};

int main() {
    const auto copy = [](const auto&, auto* data, std::string&) { return data[0] == 7; };
    for (int b : {-1, 0, 1, 3}) {
        for (char fault : std::string(" +s-drcvh")) {
            Slot slots[4];
            auto& target = slots[b < 0 ? 0 : b];
            auto& other = slots[b == 0 || b < 0 ? 1 : 0];
            NeutralDecode request, admitted;
            NeutralDecode::Tokens ids{1, 2, 3, 4};
            NeutralDecode::Images imgs{{1, 7}, {3, 8}};
            NeutralDecode::Chain checks(1);
            target.fault = fault;
            CHECK(!request.pending() && !target.on);
            auto r = request.capture(target, ids, imgs, 3, true, copy);
            CHECK(r.ok() == (fault != 's'));
            if (!r.ok()) continue;
            CHECK(!target.on);
            checks.clear();   // eviction cannot invalidate the private copy
            if (b >= 0) admitted = std::exchange(request, {});
            auto& owner = b < 0 ? request : admitted;
            CHECK(!owner.activate(other).ok() && other.events.empty());
            r = owner.activate(target);
            CHECK(r.ok() == (fault != '+'));
            if (!r.ok()) {
                CHECK(!target.on);
                continue;
            }
            ids.push_back(5);
            checks.resize(3);
            checks[0].ids = {1};
            checks[1].ids = ids;
            checks[2].ids = {1, 2};
            checks[2].imgs = {{1, 8}};    // an image hash mismatch
            bool keep = true;
            auto restore = [&](const auto&, const auto* data, std::string&) { return data[0] == 7 && target.step('c').ok(); };
            r = owner.finish(target, false, ids, imgs, checks, keep, restore);
            CHECK(other.events.empty() && !other.on);
            CHECK(r.ok() == (fault == ' '));
            if (!r.ok()) {
                CHECK(!keep && target.trimmed == -1 && owner.pending());
                continue;
            }
            CHECK(keep && !target.on && !owner.pending() && target.trimmed == 3);
            CHECK(target.events == "s+-drcvht");
            CHECK(ids.size() == 3 && imgs.size() == 1 && checks.size() == 1);
            CHECK(!owner.finish(target, false, ids, imgs, checks, keep, restore).ok());
            CHECK(target.events == "s+-drcvht");
        }
    }
    for (int path = 0; path < 7; ++path) {
        Slot s;
        NeutralDecode request;
        NeutralDecode::Tokens ids{1, 2, 3, 4};
        NeutralDecode::Images imgs{{1, 7}};
        NeutralDecode::Chain checks(1);
        s.skip = path == 1;
        CHECK(request.capture(s, ids, imgs, path == 2 ? 0 : 3, path != 0, copy).ok());
        CHECK(request.activate(s).ok());
        if (path == 3) ids[0] = 0;
        if (path == 4) imgs[0].hash = 11;
        s.wrong_size = path == 5;
        const bool swapped = path == 6;
        bool keep = true;
        CHECK(request.finish(s, swapped, ids, imgs, checks, keep, copy).ok());
        CHECK(!keep && !s.on && s.trimmed == (swapped ? -1 : 0));
        CHECK(s.events.ends_with(swapped ? "-d" : s.wrong_size ? "-drt" : "-dt"));
        CHECK(checks.empty() && ids.empty() && imgs.empty());
    }
    for (int rows : {1, 2, 4, 8, 16, 64}) {
        const uint64_t k00 = core::qwen4_bkey_encode(rows, false, false);
        const uint64_t k01 = core::qwen4_bkey_encode(rows, false, true);
        const uint64_t k10 = core::qwen4_bkey_encode(rows, true, false);
        const uint64_t k11 = core::qwen4_bkey_encode(rows, true, true);
        CHECK(core::qwen4_bkey_rows(k00) == rows);
        CHECK(core::qwen4_bkey_rows(k01) == rows);
        CHECK(core::qwen4_bkey_rows(k10) == rows);
        CHECK(core::qwen4_bkey_rows(k11) == rows);
        CHECK(k00 != k01 && k00 != k10 && k00 != k11 && k01 != k10 && k01 != k11 && k10 != k11);
    }
    return failures != 0;
}
