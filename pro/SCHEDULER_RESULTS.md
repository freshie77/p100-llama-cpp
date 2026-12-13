# Scheduler qualification observations

## Core03: baseline completed; candidate did not start

Session: `sessions/20261213T205143Z-sched100-core-03`.

The baseline run completed 31 JSONL rows, including three repetitions of the common core workload. The next private-server launch failed at the temporary Python socket bind probe with `EADDRINUSE`. No candidate model measurements were produced. The recovery receipt reports `service_restored=true`, `verified=true`, and no errors. Preserve this partial session as baseline evidence; it cannot establish a scheduler improvement.

Source evidence: `results/00-baseline-core/measurements.jsonl`, `slots-after.json`, `complete.json`, the session's `benchmark.log`, and `recovery.json`.

| Case | Repetitions | Median TTFT, ms | Median total, ms | Fresh prompt tokens | Reused prompt tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short conversation | 3 | 193.280 | 1023.637 | 26 | 0 |
| Conversational follow-up | 3 | 192.693 | 1101.580 | 28 | 69 |
| Larger prompt | 3 | 1778.921 | 2260.880 | 1170 | 0 |
| Repeated prompt, common label `warm` | 3 | 1766.839 | 2236.985 | 1170 | 0 |
| Foreground interruption | 3 | 2202.191 | 2243.652 | 26 | 0 |
| Background compaction | 3 | 5020.604 | 5471.771 | 4174 | 0 |

The three interruption TTFT values were 2202.191, 1788.271, and 3639.103 ms for requested arrival offsets of approximately 251, 651, and 1052 ms. All foreground requests arrived before the background's first text and completed before the background stream completed. Each background prompt used three native prompt batches.

Native foreground prompt-decode host time during interruption was 1236-1511 ms, much larger than the roughly 55-77 ms seen on ordinary short requests. This is consistent with waiting for previously submitted GPU work; these counters alone do not isolate every source of delay. The new completed-device boundary remains a hypothesis requiring candidate measurements.

The common `warm` case repeated its entire 1170-token prefill and reports `cache_n=0` in every repetition. It is a warm-model/process measurement, not a demonstrated token-cache hit. The actual follow-up reused 69 tokens and evaluated 28 new tokens in all three repetitions. Production checkpoints were disabled in both the saved configuration and this baseline run; recurrent state had advanced during the preceding generation.

The final slot counters show 24 scheduler suspensions and 24 resumptions on slot 1. Those cumulative counters also include pauses on idle slots during other foreground cases, so they are not a count of the three interrupted compaction requests. The interruption-specific server log entries and overlapping stream timestamps are the relevant event evidence.

## Candidate applicability correction

Before any candidate model measurements, the text eligibility predicate was corrected to distinguish the multimodal frontend wrapper from actual media content. With the production projector loaded, ordinary OAI text requests use `has_mtmd=true`; the new `server_tokens::has_media()` checks the real media map.

The focused host test linked the actual token implementation and passed with GPU visibility disabled. It showed the old predicate incorrectly leaves a 2048-token batch and the corrected predicate applies the 64-token first slice. Integrated measurements must still confirm prompt batch counts, completed-device timing, and interruption behavior.

## Core03 decision

No retain/tune/reject decision for the 100 ms target follows from Core03 because the candidate did not run. Compare foreground interruption distributions with background completion cost on matched, successful baseline/candidate sessions. The setting is a target, with a 32-token floor; actual small-batch execution can exceed that target. Preserve raw outputs and answer comparisons when evaluating a larger target.

## Core04: completed 100 ms comparison

Session: `sessions/20261213T205543Z-sched100-core-04`.

All four phases completed: baseline, candidate, candidate, baseline, with three repetitions in each phase. The session reports benchmark exit zero and production recovery verified with no errors. There are six observations per case and variant. The exact model, production template, loaded vision projector, context allocation, and slot count were retained. The candidate reported a 100 ms slice target. The BF16 head candidate was disabled.

| Case | Baseline median TTFT, ms | Candidate median TTFT, ms | Baseline median total, ms | Candidate median total, ms |
| --- | ---: | ---: | ---: | ---: |
| Short conversation | 196.355 | 195.122 | 1027.650 | 1028.121 |
| Follow-up | 193.334 | 192.818 | 1100.954 | 1100.620 |
| Larger prompt | 1774.184 | 1772.372 | 2246.394 | 2243.081 |
| Repeated prompt, common label `warm` | 1757.904 | 1772.510 | 2235.130 | 2250.517 |
| Foreground interruption | 2192.516 | 284.197 | 2233.686 | 325.828 |
| Background compaction | 5026.748 | 23878.817 | 5481.771 | 24333.249 |

Foreground interruption TTFT ranged from 1792.233 to 3649.018 ms for the baseline and 229.217 to 342.855 ms for the candidate. The median reduction was 87.04 percent. The background completion median increased by a factor of 4.439. Its median native prompt rate fell from 833.403 to 174.913 tokens/second, and native prompt batches increased from three to 130 or 131. These are descriptive results from this finite workload, not a universal latency guarantee.

Ordinary short-request median decode rate was 51.626 tokens/second in both variants. The repeated-prompt row retained zero cached tokens, so its approximately 0.8 percent TTFT increase concerns repeated full prefill rather than demonstrated cache reuse. Other ordinary foreground rows show small mixed differences; the distinctive measured tradeoff is interrupted foreground response versus background prefill efficiency.

### Why the 100 ms target reaches the floor

In the first candidate compaction, summed host decode, completed-device synchronization, and queue overhead was 23453.216 ms across 130 batches, or 180.409 ms per completed batch. The policy reserves only 80 ms of the 100 ms target. At roughly 5.6 ms per token, its proportional estimate calls for about 14 tokens, which clamps to the 32-token floor. The first request uses an initial 64-token slice and then the floor; subsequent requests use 131 floor-sized batches.

The observed step is already longer than the target. The per-token model also includes fixed batch overhead, so it cannot infer the better amortization available at larger batches from repeated 32-token measurements alone. This supports testing larger targets; it does not justify claiming a hard 100 ms bound or adding more CPU-side timer logic.

### Output comparison

All 54 matched request hashes agree. Fifty-two output strings agree exactly. The only two differences are the first compaction in each candidate process:

- Baseline: "For each of the 224 items, retain the original report and explicitly link any correction to its source."
- Candidate: "For each of the 224 items, retain the original report and explicitly link any correction back to its source."

Both retain the item count, original-report requirement, and correction-to-source relationship. The added word does not change the instruction's meaning. Nevertheless, complete-model bitwise equivalence is not established; batching changed numerical execution. This distinction also matters when comparing a paused background run against an uninterrupted reference with a different adaptive batch history.

### Decision after Core04

Retain the completed-device-boundary mechanism for tuning. Reject 100 ms as the balanced policy candidate for this workload because the background cost is too large. Measure 250, 500, and 1000 ms targets with the same interruption offsets and production controls before selecting a policy. No engine source was edited during Core04.

## Target-controls: original estimator

Session: `sessions/20261213T210137Z-scheduler-target-controls`.

Order was baseline, 1000 ms candidate, 500 ms candidate, 250 ms candidate, baseline. Each phase contained the same three interruption offsets; the BF16 head candidate remained disabled. All phases completed and production recovery verified. This was one ordered matrix, not a randomized or exhaustive policy comparison.

| Policy | Samples | Median foreground TTFT, ms | Foreground TTFT range, ms | Median background total, ms | Native background prefill, tokens/s | Prompt batches by repetition |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Baseline controls pooled | 6 | 2205.955 | 1792.972-3646.692 | 5481.391 | 833.796 | 3 in every case |
| 1000 ms target | 3 | 581.889 | 552.604-665.277 | 9054.115 | 487.209 | 15, 14, 14 |
| 500 ms target | 3 | 436.292 | 308.667-441.760 | 10970.980 | 397.731 | 27, 37, 36 |
| 250 ms target | 3 | 299.601 | 227.467-358.513 | 14870.472 | 289.802 | 72, 74, 98 |

The 1000 ms policy had the smallest measured background cost among these candidates while all foreground responses began within 666 ms. The 500 ms policy bought lower foreground latency at additional background cost. The 250 ms policy remained substantially slower for maintenance.

At each target, the first compaction added the word "back" in the same semantically equivalent sentence recorded in Core04; subsequent repetitions matched baseline text. All foreground arithmetic replies were unchanged. These outputs do not establish bitwise model equivalence.

## Estimator correction after target-controls

Both Core04 and target-controls above used the original estimator, which learned from every eligible completed prompt batch. The 500 ms and 250 ms rows became slower on later requests, with increasing batch counts. Source inspection identified a concrete mechanism: the final partial prompt batch can contain very few tokens, but still pays fixed batch overhead and produces logits. Its high elapsed time per token immediately replaces the learned estimate and carries into the next request.

After the target-controls session was terminal and recovery verified, PRO changed only estimator learning: output-producing terminal batches no longer update cost. They still execute, synchronize, and yield exactly as before. Real full-batch slowdowns still increase the estimate immediately. The candidate flag, first-slice limit, lower/upper bounds, foreground exclusion, and disabled-mode baseline fallback are unchanged.

A focused host test demonstrated the mechanism: after learning 2 ms/token, a one-token/180 ms terminal tail must leave the next 400-token allowance intact. A genuine 400-token/1.2 s full batch must then reduce the allowance to 266. Both assertions passed. The 1000/500/250 ms matrix must be repeated on this revised source before attributing an improvement or choosing a final setting; prior results remain preserved as pre-correction measurements.
