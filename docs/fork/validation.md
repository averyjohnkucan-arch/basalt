# Validating a change from this fork

Use the [engine guide](README.md) to locate the change. These checks separate fork maintenance from evidence for a single upstream change. The prior four-slot smoke test covered one profile on the earlier packaged build. See the [new direction test plan](neutral-prefill.md) for this revision. It says nothing about throughput versus the maintainer's latest engine, behavior at full pool pressure, or equivalent output across precisions.

## Reproduce the CPU checks

Use the [build prerequisites](../building.md) and the Python environment from this source revision. The following commands target the tested SM 120a build. They compile CUDA dependencies but run only CPU tests. Provide the Qwen4-35B-A3B template to include the four optional rendering tests. An unset template leaves those tests skipped.

```sh
export CUDA_VISIBLE_DEVICES=-1
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS=all -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DBUILD_TESTING=ON -DBASALT_PYTHON_ENV=OFF
cmake --build build --parallel 3 --target \
  basalt neutral_decode_test kv_pool_test kv_floor_test pool_floor_room_test batch_window_test \
  conversation_store_test expert_layout_test tier_policy_test \
  engram_rows_test qwen4exp_dflash2_checks_test
ctest --test-dir build -L '^cpu$' --output-on-failure \
  -R '^(neutral_decode_test|kv_pool_test|kv_floor_test|pool_floor_room_test|batch_window_test|conversation_store_test|expert_layout_test|tier_policy_test|engram_rows_test|qwen4exp_dflash2_checks_test)$'
python3 -m unittest -v serve.tests.test_reasoning_vector serve.tests.test_vector_protocol \
  serve.tests.test_qwen4_dialect serve.tests.test_modelfile serve.tests.test_config \
  serve.tests.test_parallel.ParallelService.test_an_admission_without_kv_room_waits_for_a_slot_to_end \
  serve.tests.test_parallel.ParallelService.test_a_request_without_kv_room_is_not_passed_by_a_newer_one
```

The two parallel-service tests simulate a native wait reply. They check retry and ordering. They do not fill a GPU. The effort and protocol tests check rendering, dispatch, error delivery and capability changes across restarts. The native mock checks snapshot ownership, restoration order, image identity, discard and failure paths. The disk tests exercise identifiers with changed file contents, reversed shard order, missing or empty files and distinct scales. A real restart test is still required.

## What to isolate for review

Start each series from the latest maintainer revision. Repeat the open issue and PR search, record related discussions, and confirm the feature is still missing. Keep each series independently buildable with its own tests and documentation. Do not submit the integration diff as one PR.

| Review unit | Evidence to collect | Reject or revise if |
| --- | --- | --- |
| Disk cache identity | Persist a conversation, restart and verify a hit. Then change one later shard, projector, Engram table, vector scale or file at a time, keeping the prompt fixed. Compare output to a clean cache. Cover identical-size replacements, unreadable input and concurrent modification on Linux and Windows. | A stale hit occurs, a normal restart loses reuse, or a partial identity can be persisted. |
| Elastic KV ceiling | Check uncapped behavior first. Compare a limit below, equal to and above available memory. Verify planner and runtime bytes, floor conflicts, rounding, idle parking, cancellation, queued retries and recovery after a client disconnect. Cover one GPU first. | A cap raises the hardware budget, the planner promises impossible contexts, or a slot never resumes. |
| Expert fetching | Record read completion, ready RAM hits, file misses, staged bytes, PCIe load, CPU work, cache promotions and evictions. Test a RAM-fit control, partial spill, repeated misses, no scratch space and read failure. | An in-flight destination is consumed, a hit is counted twice, misses starve or a gain relies on different placement. |
| Session vectors | Alternate off/on/off per chat. Reverse request order, reuse graphs, cancel an active request and restart from disk. Compare each interleaved stream with its isolated reference. Include an unconfigured model and a mixed batch. | Another request changes mode, generated KV crosses modes, or neutral reuse is claimed for an ineligible batch. |
| Mixed weights and CPU dispatch | Cover both NVFP4/Q8_0 projection orders, homogeneous controls, CPU fallback, real geometry and randomized inputs. Check each token in different batch positions. | Scales change twice, an unsupported CPU takes an instruction path or the error budget changes without disclosure. |
| Qwen loaders, drafts and vision | Compare direct and packed inputs, swapped shards, tokenizer and image positions, malformed indices, draft acceptance and GPU memory before and after image warm-up. Include text-only requests and repeated images. | Invalid inputs load, resident vision prevents a previously valid launch or a draft changes target semantics. |

For KV pressure, fill two independent conversations to about 95% each and submit a third at about 50%. Confirm actual mapped bytes first. If the third cannot fit beside the two longer active requests, check that it waits, then resumes when a slot ends. Repeat with one idle chat and a longer arriving request to exercise distinct parking and preemption rules. Test growth during decode as well as admission. A smaller synthetic pool can exercise the policy quickly, but label it separately from a full-context run.

## Measurements for the GPU window

1. Record base and candidate Git hashes, dirty-tree status, build options, binary and pack hashes, tokenizer, driver, CUDA, GPU power limit in watts, CPU placement and power mode, clocks, temperature, storage and background load. Capture exact commands and sanitized configurations.
2. Pin expert placement identically. Record actual VRAM, RAM and file-tier counts, model mapping and free memory. Keep prompt bytes, templates, context, draft settings, cache state and sampler fixed. Start with an unmodified upstream control. Retain failures.
3. For performance claims alternate A, B, B, A in one session. A is the clean base and B has only the change being assessed. Keep the prescribed benchmark warm-up and fixture order. Publish all four measurements and raw artifacts. Explain drift and any repeats. Keep realistic cold runs separate from warmed cache or forced-spill diagnostics.
4. For kernel work report microseconds per call and achieved bandwidth or compute throughput. Include Basalt benchmark milliseconds per decode window and passes per second. Report prompt tokens read and reused, prefill speed, draft acceptance and decode speed. Separate model load, queue time, first model delta and first visible text.
5. For concurrency, timestamp each request, first delta, last token and cancellation. Record per-stream rates during the common overlap, overlap duration and progress in fixed intervals. Separately divide all output tokens by time from first submission to last completion. Check that a fifth request waits. Do not add rates measured over different intervals.
6. Run greedy identity for unchanged arithmetic. Compare changed kernels against the previous implementation and a double-precision CPU reference with maximum absolute and relative error. For numerical changes use the [paired quality suite](../precision/quality-suite.md) against BF16, including mean KLD, top-1 agreement, PPL ratio and uncertainty. Use the full suite for large changes.
7. Archive commands, raw logs, output hashes, sanitized prompts and per-run measurements outside the source tree. Strip credentials, private paths and chat content. Link the durable artifacts from the [PR template](../../.github/PULL_REQUEST_TEMPLATE.md) and disclose missing evidence. Follow the current [contribution rules](../../CONTRIBUTING.md).

## Local workload versus upstream evidence

For the DSH comparison, allocate 1,048,576 positions. Use distinct prompts and record actual token counts. For picker numbers, count near 5% and generate prose near 95%, measuring the final 250 output tokens after the configured lead-in. For concurrency, repeat the same warmed prose workload at one, two and four simultaneous requests, then mix a prefill with ongoing decode. Keep the reasoning mode fixed. Use the [1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) sampling settings for prose (temperature 1.0 and top-p 1.0). Distinguish a short measurement window from the model's supported output length.

Inspect the generated text. Greedy counting is useful for parity, while a repetitive prose continuation can inflate draft acceptance. Record repeated spans and distinguish a list with varied endings from a cyclic passage. A single warm trial cannot substitute for the controlled comparison above.
