// Mixed card, RAM and file lookup coverage using the synthetic pack in expert_tier_test.cpp.
#pragma once

static int check_spill(const std::string& path, int fd, const std::vector<uint8_t>& data, uint64_t blob) {
    // A card hit, a ready RAM hit and a file read in the same layer. Only the ready hit can be fetched.
    // Cover scalar and row-aware windows, the default policy and the frozen placement.
    for (int mode : {0, 1, 2}) {
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 3;
        spec.n_embd = kDim;
        spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = 16;
        spec.diag_tier_vram = kSlots;
        spec.fetch_scratch = 4;
        spec.fetch_spill_hits = mode != 0;
        spec.diag_tier_frozen = mode == 2;
        auto tier_p = std::make_unique<core::ExpertTier>(spec);
        auto& tier = *tier_p;
        core::LoadPlan plan;
        std::string err;
        core::Loader loader;
        if (!tier.open({}, nullptr, plan, err) || !loader.run(plan, err) || !tier.attach(err)) {
            std::fprintf(stderr, "spill test setup: %s\n", err.c_str());
            return 1;
        }
        CHECK(tier.spill().experts == kLayers * (kExperts - kSlots - 16));
        std::vector<uint8_t> back(blob);
        for (int l = 0; l < kLayers; ++l) {
            const int32_t ids[] = {0, kSlots, kExperts - 1};
            const int start[] = {0, 1, 2, 4};
            tier.begin_token(l == 0 ? 1 : 2);
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(l, ids, 3, lk, err));
            CHECK(lk.dev[0] && !lk.reading[1] && lk.reading[2]);
            const int n = l == 0 ? tier.fetch(l, lk) : tier.fetch_rows(l, lk, start);
            CHECK(n == (mode == 1 ? 1 : 0));
            CHECK(!lk.fetched[0] && lk.fetched[1] == (mode == 1) && !lk.fetched[2]);
            CHECK(lk.host[2] && !lk.dev[2] && !lk.peer[2]);
            if (n && lk.dev[1]) {
                CHECK(tier.await_fetch(nullptr, err));
                CHECK(cudaMemcpy(back.data(), lk.dev[1], blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + ids[1]) * blob, blob) == 0);
                tier.release_fetch(nullptr);
            }
            CHECK(tier.await_reads(err));
            CHECK(lk.host[2] && std::memcmp(lk.host[2], data.data() + ((size_t) l * kExperts + ids[2]) * blob, blob) == 0);
        }
        tier.settle();
        if (mode == 1) {
            // Spill hits stream through scratch without evicting permanent slots on cold misses, and still graduate
            // into permanent VRAM slots after kPromoteUses hits under the adaptive PCIe/CPU split.
            int32_t e = kSlots + 1;
            while (e < kExperts && !tier.locate(0, e).pinned) ++e;
            int32_t e2 = e + 1;
            while (e2 < kExperts && !tier.locate(0, e2).pinned) ++e2;
            if (e >= kExperts || e2 >= kExperts) return 1;
            const int32_t pair[] = {e, e2};
            const int start[] = {0, 2, 3};
            for (int use = 0; use < core::policy::kPromoteUses; ++use) {
                tier.begin_token(1);
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(0, pair, 2, lk, err));
                CHECK(tier.fetch_rows(0, lk, start) == 1);
                CHECK(lk.fetched[0] && !lk.fetched[1]);
                CHECK(tier.await_fetch(nullptr, err));
                tier.release_fetch(nullptr);
                tier.pump(-1, core::ExpertTier::kAllPieces);
                tier.settle();
                if (use == 0) CHECK(!tier.locate(0, e).dev);
            }
            const auto hot = tier.locate(0, e);
            CHECK(hot.dev);
            if (hot.dev) {
                CHECK(cudaMemcpy(back.data(), hot.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), data.data() + (size_t) e * blob, blob) == 0);
            }
        }
    }
    return 0;
}

inline void test_split_mode_card_attribution(const std::string& path, int fd, const std::vector<uint8_t>& data,
                                             uint64_t blob, int kLayers, int kExperts, int kSlots, int kDim,
                                             int kQ4K, float* h_rows) {
    auto make_split_spec = [&](int dev) {
        core::ExpertTierSpec sp;
        sp.area = "basalt test";
        sp.name = "split-card-test";
        sp.n_layers = kLayers;
        sp.n_expert = kExperts;
        sp.top_k = 1;
        sp.n_embd = kDim;
        sp.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l)
            sp.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        sp.path = path;
        sp.fd = fd;
        sp.range = core::FileRange(path, 0, data.size());
        sp.diag_tier_ram = kExperts;
        sp.diag_tier_vram = kSlots;
        sp.diag_tier_frozen = true;
        sp.gpus.mode = program::GpuMode::One;
        sp.gpus.cards.push_back({});
        sp.gpus.cards.back().device = dev;
        return sp;
    };
    core::ExpertTier t0(make_split_spec(0)), t1(make_split_spec(1));
    core::LoadPlan pl0, pl1;
    core::ExpertTier::Reserve r0, r1;
    std::string e0, e1;
    CHECK(cudaSetDevice(0) == cudaSuccess);
    bool ok0 = t0.open(r0, h_rows, pl0, e0);
    if (ok0) { core::Loader ld; ok0 = ld.run(pl0, e0) && t0.attach(e0); }
    CHECK(cudaSetDevice(1) == cudaSuccess);
    bool ok1 = t1.open(r1, h_rows, pl1, e1);
    if (ok1) { core::Loader ld; ok1 = ld.run(pl1, e1) && t1.attach(e1); }
    CHECK(ok0 && ok1);
    if (ok0 && ok1) {
        for (int active : {0, 1}) {
            CHECK(cudaSetDevice(active) == cudaSuccess);
            const auto c0 = t0.slots_by_card();
            const auto c1 = t1.slots_by_card();
            CHECK(c0.size() == 1 && c0[0].device == 0 && c0[0].slots > 0 && c0[0].bytes > 0);
            CHECK(c1.size() == 1 && c1[0].device == 1 && c1[0].slots > 0 && c1[0].bytes > 0);
        }
    }
    CHECK(cudaSetDevice(0) == cudaSuccess);
}
