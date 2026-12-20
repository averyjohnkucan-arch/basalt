# DeepSeek 1214 neutral prefill and per-request steering

The fork keeps a reusable unsteered prefix when a request switches between ordinary High and the optional decode direction. It can reuse the text up to the last input token. It reprocesses a previous steered answer as ordinary history. A prompt mismatch, compaction or eviction can still cause a fresh read.

## Scope and opt-in

Run an isolated server with the existing DeepSeek 1214 additive asset and set `BASALT_EXPERIMENTAL_BATCH_DECODE_CVEC=1` in its environment to exercise the two-slot or four-slot path. Leave this variable unset in production pending device validation. A single eligible session uses the direct path. Restart the test process after changing the variable. The packaged DSH runtime remains a separate release.

Read the native startup lines before testing. `INFO decode_cvec=1` confirms eligibility. A zero or missing field makes the alias fall back to High with `cvec=0`. The Python warning includes an event and reason without any prompt text. If the new code is paired with an old client, an explicit legacy projection flag retains its own semantics.

Eligibility requires one additive asset with the dedicated filename `deepseek-1214-decode-direction.gguf`, loaded per-session switches, one GPU, independent batch rows, no shared graph capture, no cross-slot cell borrowing and an unfolded prompt tail. A filename cannot authenticate an asset. Verify it at installation. The model adapter supplies the asset and execution checks. The shared server chooses the policy before calculating disk identity.

This feature changes no sampling settings, slot count, KV budget, context length or vision placement. A four-slot shared pool can still queue or preempt a request. Host snapshots add one running-state image plus four bytes per saved token, image keys and allocator overhead per active steered request. Peak usage depends on the model and prefix length.

## Request contract

The client sends `reasoning_effort` equal to `refusal` for its Uncensored choice. Chat Completions and Responses accept this field or `reasoning.effort` on the DeepSeek dialect. The alias selects the configured direction during decode. Its presence does not guarantee a particular model response.

- Render High for both choices. An explicit top-level High takes precedence over an inherited nested alias. Preserve summary metadata on Responses. The template endpoint renders without loading weights.
- Reject conflicting efforts, disabled thinking, a zero reasoning budget or an explicit false projection with an effective alias. A valid positive budget remains a token cap. An effort of 75 in template options is equivalent to High.
- Keep intent outside JSON fields. Each pass binds the request to the child that receives the command. A child restart discards the previous capability. Ordinary generic-vector requests keep the existing default and explicit controls.
- Pass `cvec=1` for an authorized steered decode. Restore and prefill with the direction off. Never interpret an unsupported alias as permission to run a steered prefill.

See the [normalizer](../../serve/reasoning_vector.py), [batch transport](../../serve/engine/process_batch.py) and [session startup](../../src/program/serve/session_engine.cpp).

## Native lifecycle

1. Read neutral positions through the prefix of length `P = prompt_tokens - 1`. The remaining token anchors the first decode window. A partial read, admission wait or yield leaves the direction off.
2. Capture independent running bytes, IDs, media keys and the physical owner. A direct request switches after capture. For batched admission, transfer the snapshot after slot setup, then activate that exact slot before `BADM b 2`. Slot zero follows the same rule.
3. Keep any preemption data private to its running slot. Restore and reapply the slot's mode before resuming. A cancelled swapped slot discards its private data.
4. On completion, turn off the direction and join draft staging, shared drafter and session streams. Validate the prefix and running-state size, restore running state and history, invalidate draft suffixes, trim mapped KV and prune incompatible checkpoints. The epoch changes at completion. A fresh `PMATCH` reports the retained prefix.
5. If caching is disabled, capture storage is unavailable or identity differs, drain and discard instead. A device or switch failure ends the engine with an error before reporting successful completion. Other requests on that process can also fail. No mapping is deliberately released on the uncertain restore path.

The [snapshot helper](../../src/program/serve/neutral_decode.hpp) is shared by [direct completion](../../src/program/serve/request_finish.cpp) and [batch completion](../../src/program/serve/slot_window.cpp). Only neutral state is published for reuse. Older vector-specific disk namespaces are left intact and can miss on the first load.

## Evidence still needed before deployment

Use a separate cache and matched workload. Record revision, asset digest, INFO, context, pool pressure, placement, request order and sampling. Keep private prompts and tokens out of published logs.

| Check | Acceptance evidence |
| --- | --- |
| Warm prefix | Exercise all four High and alias transitions. For a compatible 13k prefix target at least 13,000 reused tokens and under three seconds of prefill. Separate queue time, first delta and first visible token. |
| Numerical isolation | Compare each stream with an isolated reference on a direction-sensitive fixture. Rotate through slot zero, reverse order, run two and four active streams, and queue a fifth. Show a measurable anchor effect and no change on neutral siblings. |
| Lifecycle | Trigger partial reads, preemption, resume, swapped cancellation, zero-output cancellation, EOS, STOP, exhaustion, shutdown, eviction, and RAM and disk restart. Check actual prefix matches and completion order. |
| Device safety | Exercise images, partial compression groups, page boundaries, long replies and draft-ring wrap. Inspect asynchronous sanitizer results and measure host snapshot cost and restoration time. |
| Throughput | Compare ordinary High, steered and unconfigured controls with matched 1M allocations at 5% and 95% context. Include native full precision and Qwen controls. Use the [validation plan](validation.md) for performance reporting. |

CPU mocks establish protocol behavior and checked error handling. They cannot establish CUDA safety, numerical equivalence, model quality or throughput.
