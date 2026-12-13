# PRO scheduler investigation

## Baseline

The source baseline is e9fcc42115953704eefab56485ca46c520660604. It already contains a cooperative two-slot scheduler; this experiment preserves that implementation.

- `cognitive_foreground_slot()` derives priority from each task's `cognitive_maintenance` role, rather than fixing a conversation identity to a physical slot.
- `schedule_cognitive_slots()` excludes background work during foreground prompt processing.
- With two generating slots, the baseline permits shared decode while its estimated step time is at most 1.5 times the single foreground step, with periodic retry. PRO does not change that policy.
- `iterate()` skips externally paused, inference-paused, and scheduler-paused slots without releasing their task, sampler, retained prompt, or hybrid context.
- The queue's worker accepts only read-only metrics and slot queries while a decode is running. Completion, control, and cancel tasks wait until the decode/yield cycle returns.
- The server already limits logical prompt batches to the physical microbatch when cognitive scheduling is enabled.
- Background prefill with `n_predict=0` and `t_max_prompt_ms>0` has an additional size limit. Compaction that will generate an answer does not receive that limit.

The production settings observed for this assignment are 4096 logical batch, 2048 physical microbatch, two slots, and 65536 context positions per slot. A new conversation can therefore arrive during a 2048-token maintenance prefill chunk and wait until the chunk returns. The actual time depends on the model, context, and hardware and must be measured.

There is also an unreachable adaptive branch in the baseline: it checks whether the foreground slot is scheduler-paused, but the scheduler explicitly clears that field on every update. PRO preserves that original branch as the disabled-mode fallback. The opt-in mechanism below does not depend on it.

## Hypothesis and opt-in implementation

A completed, smaller background prefill chunk gives the queue an earlier chance to admit new conversation work. Foreground prompt batches can retain their existing size. Retaining native recurrent state in the slot avoids a save/reload cycle.

Enable the candidate with:

```sh
LLAMA_ARG_COGNITIVE_SCHEDULER=1
LLAMA_ARG_COGNITIVE_PREFILL_SLICE_MS=1000
```

The new setting is a target for background batch execution time, **not a hard latency guarantee**. Unset or zero disables it. Values must be finite and between 1 and 1000 milliseconds, or zero. Invalid values cause an explicit configuration error.

The first eligible batch contains at most 64 tokens. Completed nonterminal batch time then determines the next limit, using 80 percent of the configured target to reserve some room for variation. Output-producing terminal batches still synchronize and yield, but do not update the estimate: their short final tail and output work do not predict the cost of a future full prefill slice. Limits remain between 32 tokens and the smaller of configured logical and physical batch sizes. Small configured batches are respected even below 32 tokens. A slower full-batch observation takes effect immediately; faster observations lower the estimate gradually.

Eligible work is runnable maintenance text prefill in a two-slot cognitive scheduler. The limit covers both prefill-only maintenance and compaction that will generate text. It excludes foreground work, externally paused work, scheduler-paused work, non-splittable tasks, and requests containing actual image/audio chunks. A loaded vision projector routes ordinary OAI text through a multimodal token wrapper too; therefore eligibility checks server_tokens::has_media(), not has_mtmd. Those exclusions preserve existing task and model semantics; actual media processing has its own internal batches and cannot acquire an honest time bound from this change.

## Measured setting and final-engine boundary

The selected balanced setting is **1,000 ms**. The earlier 100 ms experiment
reduced foreground waiting but increased median background completion from
5.482 s to 24.333 s; its requested budget was below the observed minimum useful
batch cost. It is retained as measured evidence and rejected as the balanced
recommendation.

The corrected terminal-tail sweep measured the following medians on the
primary P100. Each candidate has three observations; the bracketing original
production baseline has six.

| Setting | Foreground interruption TTFT | Background completion |
| --- | ---: | ---: |
| Original production | 2.203728 s | 5.471481 s |
| 1,000 ms | 0.508017 s | 7.823578 s |
| 500 ms | 0.307112 s | 8.772051 s |
| 250 ms | 0.329117 s | 14.807081 s |

The 1,000 ms setting reduced median foreground interruption TTFT by 76.95% with
42.99% longer background completion in that sweep. The 500 ms setting is an
explicit lower-latency alternative with a larger background cost. The 250 ms
setting did not improve median foreground latency over 500 ms at these three
arrival offsets and took substantially longer to finish maintenance.
See [corrected sweep evidence](SCHEDULER_TAIL_RESULTS.md).

In the separate combined-core run, with the BF16 head enabled and the 1,000 ms
setting, six observations per arm gave 2.202953 s to 0.621585 s median foreground
interruption TTFT and 5.488927 s to 7.501895 s median background completion.
Those are a 71.78% foreground reduction and a 36.67% background increase.
Use these combined values when describing the integrated candidate; different
foreground preludes and arrival positions make the isolated sweep a different
measurement. Ordinary foreground TTFT showed small mixed changes. Of 54
matched responses, 53 were exact text matches; one compaction added the word
"back" without changing its meaning. The scheduler does not promise bitwise
equality under changed batching. See [combined-core evidence](COMBINED_CORE_RESULTS.md).

These performance runs measured engine `67becc5`. Final engine
`73d14323540f425d84cc4fecbc9673212c985a79` removes the optional
`bounded_background_prefill` entry from the shared backend feature map while
retaining `inference_state_configuration.background_prefill_slice_ms`.
This preserves the deployed auxiliary-backend compatibility contract and changes
neither inference arithmetic nor scheduler behavior. Earlier runs keep their
measured source/binary identity. Session `20261213T221426Z-state-capacity-final` completed with exit zero and
verified original-service restoration. Both variants produced 18 qualification
rows with all six explicit acceptance checks true. Targeted native state,
pause/resume, capacity/recovery, near-64k, reversed-slot priority, and all four
native template/token-ID cases passed.
The native manifest has been generated, and `benchmark.py` now compares the
private candidate's live `inference_backend_revision` against its manifest.
See [integration contract](RUNTIME_INTEGRATION_CONTRACT.md) and
[native manifest recipe](NATIVE_MANIFEST.md).

### Actual final-build confirmations and acceptance limits

The final `73d1432` core confirmation used one original/candidate A/B block with
three observations per case and arm. Foreground interruption TTFT was
2.199632 s versus 0.619739 s (-71.825%), while background completion was
5.481830 s versus 7.523743 s (+37.249%). Twenty-six of 27 output texts were
exact; the remaining compaction added "back" and one token. These actual
final-build observations remain separate from the earlier `67becc5` ABBA
estimates.

The final large confirmation used one observation per workload and arm. Forced
512-token decode increased 1.237%, with identical complete token-ID arrays;
34,918-token prompt TTFT was 0.081% higher and its 28-token decode was 0.427%
lower. Ordinary ingestion/TTFT improvements are not established. Exact binary,
mapped-library, strict pairing, and resource evidence is in
[final-build confirmation](FINAL_BUILD_CONFIRMATION.md).

All GPU work has ended and the original service has been restored. The final
six-case component suite fully offloaded all 33/33 layers: original/candidate
save-load and fragmented-context tests passed, while both rollback tests failed.
The later partial rollback, dirty-state, and multi-sequence rollback stages were
not reached. The targeted native-server passes above do not close that component
coverage gap.

Private replay matched output bytes in all three comparisons and passed
structural review, but manual semantic acceptance remains blocked/incomplete.
The selected scheduler tradeoff is supported by the measured workload; this
experiment does not establish production readiness. No production deployment
or active broker publication was performed.

## Completed-device boundary

`llama_context::decode()` can return before device work finishes. The baseline server explicitly synchronizes only when the batch produces output, so a sequence of prompt-only batches can queue work asynchronously. Timing just the host call would underestimate the work still ahead of an arriving conversation.

In the candidate, an eligible background batch synchronizes inside the existing `yield_to_queue()` callback before measuring its cost and returning to task admission. The callback can continue answering read-only queries during that wait. This prevents a series of small host submissions from disguising a large pending device workload.

Foreground decode and foreground prefill keep the baseline synchronization behavior. No synchronization is added when the candidate flag is disabled. Device execution, recurrent updates, checkpoint contents, slot serialization, sampling, and streaming formats are unchanged.

## Tests

The standalone policy test uses the same production helper header:

```sh
/usr/local/bin/andrew-workload g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic \
  pro/tests/scheduler-prefill-test.cpp -o ../scheduler-prefill-test
../scheduler-prefill-test
```

It checks absent/zero configuration; valid fractional and endpoint settings; malformed, nonfinite, overflow, underflow, and out-of-range settings; the cold-start cap; foreground exclusion; adaptation in both directions; invalid timing samples; extreme costs; and limits across 24576 logical/physical batch combinations. A terminal one-token/180 ms tail must preserve a learned 400-token allowance, while a genuine 400-token/1.2 s full-batch slowdown must immediately reduce it to 266. Terminal-only requests must not initialize the next full-slice estimate.

This test passed. It proves the deterministic policy arithmetic and configuration behavior, not live preemption, recurrent correctness, streaming correctness, or P100 latency. Root-controlled baseline/candidate model runs provide those separate results.

The additional `pro/tests/scheduler-media-test.cpp` links the real server token implementation and constructs text with `has_mtmd=true`, matching the vision-enabled frontend representation. It verifies the actual media map is empty and the corrected predicate applies the 64-token cold limit. The old `!has_mtmd` predicate incorrectly left a 2048-token batch. It also checks ordinary and empty text containers. This test passed with CUDA devices hidden; it does not fabricate an image chunk or claim image-model validation.

Build and run the media predicate test from the source root:

```sh
g++ -std=c++17 -O2 -Wall -Wextra -Werror -Wno-unused-function \
  -I llama.cpp/common -I llama.cpp/vendor -I llama.cpp/include \
  -I llama.cpp/ggml/include -I llama.cpp/tools/mtmd \
  pro/tests/scheduler-media-test.cpp -L ../build/bin \
  -Wl,-rpath,"$(cd ../build/bin && pwd)" \
  -l:libllama-server-impl.so -lmtmd -o ../scheduler-media-test
CUDA_VISIBLE_DEVICES='' ../scheduler-media-test
```

For integrated qualification, compare identical background compaction inputs with and without an intervening conversation. Preserve the HTTP background request, record suspension/resumption counters, verify identical deterministic background completion, and record foreground time to first token plus background completion cost. Include maintenance in either physical slot, external pause/resume, warm-cache append, and interruption during prefill and decode.

## Limitations and decisions

- Context restore, prompt preparation, checkpoint copies, kernel scheduling, and CPU contention can exceed the configured target before or after a batch. The 32-token floor also limits achievable response time on slow backends.
- A small prefill chunk can reduce background throughput, change CUDA graph reuse, and increase host or launch overhead. Keep this candidate only if measured conversation benefit justifies that cost.
- Foreground sharing with background decode retains the original adaptive policy. A strict decode-priority policy would be a separate experiment.
- The implementation retains original recurrent state operations. Different numerical batching can still change floating-point results and token choices; real exact-model continuation checks are required.
- PRO does not move model responsibilities between GPUs or change production routing.
- No full-model performance or acceptance claim follows from the standalone test.

## Prefill-only completion and estimator scope

The terminal exclusion also covers text maintenance requests with `n_predict=0`. In the prompt construction path, reaching the end of the requested prompt sets `SLOT_STATE_DONE_PROMPT` and unconditionally calls `batch.set_output(batch.size() - 1, true)`. That happens before the later `post_decode()` branch checks `slot.n_predict_max == 0`. The final short prompt tail therefore has `has_output=true` even when the caller requested no generated tokens. The existing post-decode path checks numerical readiness, synchronizes and returns the retained state without sampling an answer.

A prefill-only request may also return an unfinished retained prefix because of `maintenance_yield` or `t_max_prompt_ms`. That existing return occurs after queued microbatches complete. The existing prefill-only cap still applies as an additional minimum with the new cap when maintenance has a positive prompt-time budget. Such an early return is a completed nonterminal work chunk, not an exhausted-prompt tail; it can legitimately update the cost estimate.

This source proof is specific to the actual terminal marker. It does not claim that `has_output` identifies every short batch in every configuration. Checkpoint or aLoRA boundaries can create nonterminal partial batches with no output. The measured production configuration disables context checkpoints and has no adapters. Those alternative configurations are not covered by the terminal-tail performance claim.
