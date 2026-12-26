# What the 1214 fork changes

This fork integrates Basalt 0.10.0 with the 1214 changes. The [DSH profile snapshot](../../profiles/dsh-basalt/README.md) preserves the settings and source pin of the deployed 1214.4 runtime. The [neutral prefill guide](neutral-prefill.md) explains the request contract, rollout gate and remaining device tests. The [validation plan](validation.md) covers other changes.

| Reference | What it identifies |
| --- | --- |
| [59787d9](https://github.com/jesdga95/basalt/commit/59787d920957dfb0882f0c6d98cec6ee2b62dfc5) | Historical base of the packaged 1214 build. |
| [3376af4](https://github.com/averyjohnkucan-arch/basalt/commit/3376af476d55ee7916015ff5a85d656ebbd6dc5e) | Native source packaged as 0.7.3-dsh.1214.4. Six commits since the common ancestor. |
| [db6b08c](https://github.com/jesdga95/basalt/commit/db6b08c1afeb9d8e8b59e04d5c8df25908e80ad3) | Maintainer revision used for neutral prefill integration. |
| [d1c25a7](https://github.com/averyjohnkucan-arch/basalt/commit/d1c25a73b468073d49f08c593cbcf3341d1250c0) | Integrated base including compatibility corrections. Compare this commit to ff95986c7 to isolate neutral prefill. |

The later profile snapshot also includes upstream changes through [2773fd4](https://github.com/jesdga95/basalt/commit/2773fd4cb31250a05cdabae04873f74edb2360bb). To review the fork against that source, run

```sh
git diff --stat 2773fd4cb31250a05cdabae04873f74edb2360bb HEAD
git log --first-parent --oneline d1c25a73b..HEAD
```

## Memory and scheduling

**A ceiling on shared KV memory.** Stock Basalt already supports concurrent slots, an elastic pool, idle parking, and preemption. A numeric `--kv-pool` holds a minimum number of tokens from startup. The fork's [DeepSeek loader](../../src/models/deepseek41/model.cpp) also bounds growth. On one card with exactly four sessions and `DSH_DEEPSEEK_KV_2G=1`, it deducts slot buffers and limits the remaining mapped KV budget to at most 2,048 MiB. Lower budgets stay lower. No extra pages are held just to reach that limit. The ceiling excludes weights, vision buffers, prefill scratch, and host or disk snapshots.

[Pool accounting](../../src/core/pooled_kv.cpp) charges actual growth, including mapping granularity. Each session retains its own context limit. Four slots do not promise four full contexts. With two active nearly full chats, a shorter half-full third can exceed the shared budget. The server tries to park idle state, then returns an internal wait signal if it still cannot fit the request. It retries after a slot ends. A request longer than every active context can instead preempt newer work to RAM. An individual prompt that cannot fit alone can fail. Growing active replies can also stall or stop for lack of space. See [admission](../../src/program/serve/session_request_read.cpp), [parking](../../src/program/serve/session_pool.cpp) and [preemption](../../src/program/serve/session_swap.cpp).

The DSH plugin separately limits foreground leases and defers titles. A subagent using the same model competes for the same slots. The plugin sets the environment variable. An ordinary engine invocation has no new ceiling by default. A portable implementation would need the same accounting in planning and startup, explicit floor conflicts, and defined multi-card semantics. [Qwen proposal #2349](https://github.com/jesdga95/basalt/pull/2349) addresses fixed preallocation.

**Fetching experts during SSD reads.** The [upstream fetch path](https://github.com/jesdga95/basalt/blob/a467835498c0d644c2c38abdc5c219f3f5843ffd/src/core/expert_tier_lookup.cpp#L675-L689) returns early while the file tier is open. This fork allows the GPU to fetch ready pinned RAM hits while the CPU handles file misses. A destination reserved for an outstanding read is ineligible. Scratch fetches retain promotion accounting. The opt-in in the model loader requires at most one GPU and uniformly supported compact IQ layouts across layers (IQ1_M, IQ2_XXS or IQ2_XS). It does not establish a benefit on native weights. See [lookup and promotion](../../src/core/expert_tier_lookup.cpp) and [tier policy](../../include/basalt/core/tier_policy.hpp). [Proposal #2685](https://github.com/jesdga95/basalt/pull/2685) overlaps CPU work with completing reads. Coordinate on bus contention, ownership and failure handling before combining either approach.

## Prompt state and disk reuse

The [disk store](../../src/core/conversation_store.cpp) and [server](../../src/program/serve/session_engine.cpp) extend the model identity using ordered direct-GGUF shards, the projector, external Engram and applicable control-vector files. The vector configuration includes layer range, mode and scale bits. An unreadable, empty or changing input prevents reuse. Platform file metadata and sampled bytes are a cache heuristic, not a cryptographic guarantee. Changing an unrelated file or its path may cause a conservative miss. A neutral checkpoint can exclude decode-only vector identity only if the cached prefix is genuinely neutral.

The [external Engram reader](../../src/models/deepseek41/engram_external.hpp) validates layer spans, tensor types, row sizes and offsets before using a separate table. The stock model already supports embedded Engram. Verify external input identity before enabling the loader on a new format. The disk writer's host queue and disk capacity are separate budgets, as explained in [running Basalt](../running.md).

## Request controls and their limits

Upstream already has Qwen vectors and a request switch. This fork adds DeepSeek residual operations, per-session state and a [batched path](../../src/models/deepseek41/session_batch.cpp) that checks each segment. [Solo decode](../../src/models/deepseek41/session_step.cpp) skips inactive layers and distinguishes captured graphs whose preceding tail used steering. That separation protects correctness when a graph is reused.

The [request translator](../../serve/reasoning_vector.py) maps the fork's effort alias to high reasoning with optional steering. The [handler](../../serve/handler.py) gates this on dialect and endpoint. An absent vector leaves high reasoning available. The explicit top-level effort wins over nested effort. The translator copies nested request data on the alias path. Keep UI labels and policy in the client for an upstream port.

The [native policy](../../src/program/serve/session_engine.cpp) requires a dedicated additive asset (or explicit `--cvec-decode-only`) and checks each session's capabilities. Two-slot and four-slot neutral prefill with cross-slot prefix borrowing are enabled by default on single-GPU non-split runs. See the [neutral prefill and cache rules](neutral-prefill.md) for details. The related [maintainer PR #3243](https://github.com/jesdga95/basalt/pull/3243) covers DeepSeek control vectors. Review overlap again before proposing an upstream change. This fork binds intent to a request, gates each segment and restores the neutral prefix after a private decode.

## Other model changes

| Area | Local behavior and boundary | Source |
| --- | --- | --- |
| Mixed experts | Handles NVFP4 and Q8_0 combinations across expert projections, with layout and scale handling in CPU decode and GPU prefill. Support for an NVFP4 dot product with Q8 activations alone does not demonstrate mixed weight support. | [CPU](../../src/kernels/cpu/native_expert.cpp), [prefill](../../include/basalt/prefill/moe_mmq.hpp) |
| CPU dispatch | Extends the existing AVX-VNNI-INT8 dispatch to Q8_0 on capable CPUs. Check fallback paths and numerical parity separately. | [Dispatch](../../src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp) |
| Qwen direct input | Reads supported Q8 GGUF shards and optional projector on one GPU. Extracts tokenizer metadata and binds compute operands. A split launch is rejected on this path. | [Model reader](../../src/core/model_file.cpp), [loader](../../src/models/qwen4exp/load/engine_run.cpp) |
| Qwen memory | Optional fixed KV backing, GPU share and index placement, and resident vision weights. Resident weights compete with startup and image workspace allocations. | [CLI](../../src/program/cli/flag_help.inc), [vision](../../src/vision/encoder_cuda.cu) |
| Draft and edit paths | Companion MTP pack and vocabulary, external DFlash2 tensor index checks, BF16 operand conversion for specific layouts and optional writer edits. Existing packed projections retain their own path. | [DFlash2](../../src/models/qwen4exp/decode/dflash2_load.cpp), [MTP](../../src/models/qwen4exp/decode/mtp/load.cpp) |
| Compatibility and packaging | Model dialects, flags, file handling, CMake targets and guarded fork workflows accompany the implementation. Keep repository automation out of engine submissions. | [Flags](../../data/flags.toml), [dialects](../../serve/models), [platform](../../src/platform/file.cpp) |

DSH's prompt ordering, knowledge retrieval, names, affinity, sampling presets and RAM profiles live outside this engine. A faster warm greeting after rearranging the prompt is evidence about the adapter. It cannot establish a kernel speedup.
