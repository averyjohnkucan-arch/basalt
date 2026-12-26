# Earlier Basalt 0.7.3 integration

This page describes the earlier merge. See the [1214 fork guide](docs/fork/README.md) for the later engine and the boundaries of each feature.

The original fork at `27fab8d14f0c` used a standalone snapshot of the 0.7.2 source at `0a603b553c8f`. The snapshot and upstream have no common Git ancestor. This merge keeps both histories and uses the tested all-model implementation based on [upstream 0.7.3](https://github.com/jesdga95/basalt/commit/e26fa1a5c0d0be8f45979a79dd5426b8b32ccedc).

The earlier fork's AVX-VNNI-INT8 dispatch, per-request control vectors, external DeepSeek Engram table and F8_E4M3 embedding scale support carry forward. The original notes listed the control vectors and Engram port as pending. The source in that snapshot already included them.

## Runtime and tests

The runtime source at `e35a95bba2a4ba38ad70f1eb5e4f801d9a2cf857` includes the following changes.

- DeepSeek can dispatch ready RAM experts while the storage tier reads misses. The disk cache accounts for the external table and control vector identities.
- Flash Next supports both NVFP4 and Q8_0 projection orders. Decode and prefill apply each projection's scale only where its format requires it.
- Qwen4 supports fixed KV, resident vision, DFlash2, writer edits and direct Q8 shards on one GPU. Loading the original 1M FP16 Q8 configuration can exceed 24 GiB of VRAM.

Commit `a664bb24178c` updates two raw-input diagnostic tools. The compiled engine sources are unchanged. The [configuration reference](docs/configuration/index.md) lists the supported flags. The upstream Python dependencies are in `pyproject.toml`.

## Reproduction

For a CUDA 13 build targeting SM 120a, use the following commands with a compatible C++ compiler. Choose the CUDA architecture for the target GPU when building elsewhere.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all -DCMAKE_CUDA_ARCHITECTURES=120a -DBUILD_TESTING=ON
cmake --build build --target basalt conversation_store_test expert_layout_test expert_tier_test tier_policy_test engram_rows_test cvec_parity qwen4_gguf_operands_test qwen4exp_dflash2_checks_test prefill_mmq_nvfp4_test native_expert_parity
ctest --test-dir build --output-on-failure -R '^(conversation_store_test|expert_layout_test|expert_tier_test|tier_policy_test|engram_rows_test|cvec_parity|qwen4_gguf_operands_test|qwen4exp_dflash2_checks_test|prefill_mmq_nvfp4_test|native_expert_parity_(nvfp4_q8_0|q8_0_nvfp4|q8_0_q8_0))$'
```

## v0.11.0-dsh.1214.4 (2026-12-26)

- Merged upstream `jesdga95/basalt` `main` at `5c7a16812` (includes merged PRs `#3165`, `#3890`, `#3892`, `#3893`, `#3894`, `#3895`, `#4219`, elastic `--kv-resident`, learned expert profiles, and upstream's unified `--adapter` subsystem with native `decode-only=true` neutral prefill and shared KV/RAM/disk caches).
- Dropped legacy fork-only `cvec.hpp` / `cvec.cu` / `serve/reasoning_vector.py` in favor of upstream's native `--adapter` (`base` + `alias`) support.
- Carries rebased PR `#4497` (`--deepseek-engram-gguf`), rebased PR `#4501` (`tools/power_budget/`), `DSH_DEEPSEEK_KV_2G` four-slot cap, single-card Qwen4 A3B blocking sync, and fork workflow guards.
