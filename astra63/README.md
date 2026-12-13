# Andrew Qwen3.5 9B on Tesla P100

ASTRA6.3, 13 December 2026. **Advance to isolated Runtime integration testing. Hold deployment.** The main improvement was conversational latency for a particular arrival window during compaction. Ordinary single-turn changes were small. Manual pause acknowledgement was slower. The production binary, service definitions, launch arguments, broker routing, model and historical records were left in place.

| Revision | Identity |
| --- | --- |
| Production | `fix/primary-priority-resident-20261212` at `e9fcc42115953704eefab56485ca46c520660604` |
| Experiment | `experiment/qwen35-9b-astra63-20261213` |
| Timing candidate | b50-a934996, `a93499677407cb79398970317db55966a9c4f650` |
| Actual device | rescue2, Tesla P100 PCIe 16 GB, 04:00.0, SM 6.0 |
| Model | Defiant Fable Q4_K_M, SHA-256 `d33db5e583b9c9251402e876443791bc979f12af934bfb0630eadfb456279f84` |

## Paired results

Two exclusive sessions used the actual production executable and the fresh CUDA build. Each started two separate private servers sequentially. The order was production then candidate in pair01, reversed in pair02. Both used 131,072 total positions, two 65,536-token slots, batch 4,096, microbatch 2,048, all GPU layers, FP16 K/V, Flash Attention, the live vision projector, live Jinja and zero recurrent checkpoints. Each block ran the same shared protocol three times. There were no differences in request hash, answer hash or finish reason in 54 pairs. All 12 overlapping trials completed both streams. This is native HTTP inference, outside the broker, speech and Memory3 pipelines.

| Measure | Production | Candidate | Observations per binary |
| --- | ---: | ---: | ---: |
| First text during compaction, median | 2,189 ms | 1,781 ms | 6 |
| First text during compaction, maximum | 3,647 ms | 2,188 ms | 6 |
| Compaction wall time, median | 5,474 ms | 5,463 ms | 6 |
| Fixed dialogue first text, median | 192.7 ms | 190.9 ms | 30 |
| Fixed dialogue first text, nearest-rank p95 | 223.7 ms | 210.7 ms | 30 |
| Fixed dialogue total time, median | 794.1 ms | 783.8 ms | 30 |
| First short request after readiness, median | 238.6 ms | 211.9 ms | 2 |
| Later short requests, median | 193.7 ms | 192.2 ms | 4 |
| 1,170-token fresh prefill, median | 664.6 tok/s | 667.6 tok/s | 6 |
| Generation, responses of at least 20 tokens, median | 51.49 tok/s | 52.45 tok/s | 48 |
| Generation, same sample, minimum | 47.42 tok/s | 51.03 tok/s | 48 |
| Peak primary VRAM | 12,353 MiB | 12,353 MiB | 2 blocks |
| Peak process RSS | 6,909 MiB | 6,912 MiB | 2 blocks |

The 18.6% decrease in median interruption TTFT and 40.0% decrease in the sample maximum are driven by arrival phase. At 250, 650 and 1,050 ms after a 4,174-token compaction was submitted, median foreground TTFT was respectively 2,189 / 1,799 / 3,640 ms for the control and 2,187 / 1,781 / 1,387 ms for the candidate. Each offset has two observations per server. The first two changes are small. The last avoids a second queued prefill. No hard latency bound follows from six observations. Greedy chat caps were only 12 to 48 tokens. The fixed dialogue time is not a forecast for long Andrew answers.

Matched blocks used about one CPU core on average. GPU utilization medians were 100%, memory-controller utilization medians 25-26%, and SM clocks 1,328 MHz. Block median power was 175-178 W. Peak GPU temperature was 60 C. GPU ready times varied from 4.8 to 11.6 seconds across matched runs. Disk I/O delayed some later loads even more. Request timers exclude model loading. The repeated requests and per-session data are correlated. Numbers are descriptive, without a population significance claim.

## Why the changes survived screening

| Change | Evidence | Decision |
| --- | --- | --- |
| Specialize the BF16 output projection to remove redundant synchronization | 40 alternating CUDA-event pairs, 4.493 to 4.304 ms median, faster in 40 of 40. All 9,932,800 measured logits matched bitwise. Head-only integrated screening went from 51.55 to 52.04 tok/s. | Retain behind ANDREW_GP100_HEAD |
| Reuse repeated Qwen35 BPE merges within one fragment | Five interleaved pairs on the selected build. Median time for 25 complete renderings fell from 667.2 to 380.8 ms, incremental preparation from 89.6 to 81.6 ms. All 2,048 differential inputs matched. The tokenizer-only GPU screen did not establish an end-to-end gain. | Retain for repeated prompt work behind ANDREW_QWEN_MEMO |
| Drain outstanding maintenance prefill before submitting more | Fence-only median interruption 2,222 to 1,799 ms. The matched comparison above confirms the effect. No new checkpoint copies. | Retain behind ANDREW_MAINTENANCE_FENCE with an explicit pause caveat |
| Cap maintenance at 256 / 512 / 1,024 tokens | Median interruption 827 / 1,072 / 2,183 ms. Compaction took 7.85 / 7.11 / 7.10 s versus 5.48 s. Each size changed one summary by a word. | Removed from selected engine |
| Reduce batch and microbatch to 2,048 / 1,024 | Tuning TTFT 1,840 to 2,637 ms. | Reject |
| Eight CPU threads or two Gated DeltaNet columns per warp | Tuning TTFT 1,841 or 1,913 ms. | Keep production thread policy and four columns |
| Microbatch 256, Flash Attention on / off | Median tuning TTFT was 2,997 / 2,972 ms. Peak VRAM was 11,765 / 12,549 MiB. Flash on changed one of three summaries. Both were slower than the 1,840 ms reference. | Keep 2,048 and Flash on |
| Partial GPU placement with 32 layers | Chunked fused Gated DeltaNet was disabled. The server reported an illegal CUDA memory access at synchronization and never completed its first stream. All three experimental features were off. The precise failing instruction is unknown. | Reject this configuration. No throughput credited |

The screening trials used three repeats per setting, except for the aborted run. Different prompts and caps explain why tuning TTFT differs from the fixed dialogue. The ordinary 1,170-token prefill spent a median 593 / 592 ms inside host decode and 1,165 / 1,157 ms synchronizing for production / candidate. Prompt sampler initialization cost 0.161 / 0.156 ms. The queue handoff measured inside decode was under 0.1 ms in both medians. This excludes the initial wait for admission. Under interruption, looking only at the server prompt timer would overstate the improvement. The fence moves some waiting ahead of that timer.

## State, pause and capacity

| Independent native check | Production | Candidate |
| --- | ---: | ---: |
| Restore 41-token hybrid state after changing the slot | 20.7 ms | 21.7 ms |
| Explicit pause acknowledgement | 445 ms | 1,902 ms |
| Background request start to first foreground text in the pause test | 2,653 ms | 2,651 ms |
| Append 13 tokens to 1,449 retained tokens, prompt time | 186 ms | 190 ms |
| Same request with full prefill | 1,713 ms | 1,717 ms |
| Cold 64,011-token prompt, first text | 91.562 s | 91.468 s |
| Same prompt through 32 generated tokens | 92.322 s | 92.211 s |
| Near-capacity generation rate | 41.28 tok/s | 42.27 tok/s |
| 512 generated tokens from 12 input tokens | 10.092 s | 9.889 s |
| Same 512-token run, generation rate | 51.64 tok/s | 52.71 tok/s |

Each entry above is a single observation per binary. Both servers recalled the correct code and sum after restoring 54,036,440 bytes of native state. During explicit pause the HTTP stream stayed open, progress held across two observations and the other slot answered before resume. Each resumed summary matched an uninterrupted reference. The pause test waits 350 ms before requesting a pause and includes two slot reads and a 200 ms hold. The acknowledgement regression is real in this test, even though foreground first text landed at nearly the same time. The control handler waits for the compute thread to yield control of mutable state. The new fence can extend that wait. The measurement does not establish when the GPU physically became idle.

The repeat of the original 1,170 tokens reused zero tokens on both engines. Identical input after generation can require a rewind of recurrent state with no checkpoint. A real follow-up reused 69 tokens. Exact append retained all 1,449 and produced the same text and token IDs as full evaluation on each engine. Keeping the growing conversation intact matters more for this workload than the small difference in cold prefill. Sliding context shifts are disabled with the live multimodal configuration. Both binaries rejected 65,540 tokens with HTTP 400 and successfully answered afterward. No silent truncation was accepted. Generated IDs, input hashes, finish reasons and text hashes matched across engines for all 32 near-capacity and 512 sustained tokens. These are forced-length stress tests, not an assessment of prime-number accuracy.

## Workload coverage and limits

Before changing the engine, I verified all 11 packaged file digests against the release and checked the live server source revision. I rebuilt the CUDA server, dependencies, resident prompt checker and tokenizer from a clean build directory. The first controlled production run is in control01. For comparison with field conditions, 174 original service timing records were captured without text. With at least 32 tokens per measured phase, median native prefill was 823.0 and 810.3 tok/s in slots 0 and 1. Decode was 46.36 and 47.08 tok/s. Live request lengths and contention vary. Only matched sessions support the performance comparison.

The installed executable also processed two original native prompt sequences in isolation. At 16,868 and 11,859 input tokens, first text took 19.82 and 13.50 seconds. These are control-only observations. The original sequences were unavailable on later leases. Automatic approval review rejected a separate attempt to read private Runtime conversations for replay to an experimental server because that transfer of private records was not authorized. The repeatable comparison uses the frozen common.py and fixed-conversation-v1 corpus agreed with the other experiment, supplemented by shared qualification checks and synthetic stress cases. Neither original prompt is included in this branch.

The measured decode rates clear the 20 tok/s target. A cold 64K input exceeds the 20-second comfort threshold even before generation starts. Native parity on the tested prompts establishes behavioral agreement within that sample. It does not prove that ungrounded answers are correct, that all sampling paths agree, or that Runtime will retrieve the correct evidence. The tests did not time real speech, image ingestion, broker admission, full Memory3 transactions or long-duration fragmentation and starvation. GPU memory-controller busy time is not achieved bandwidth. Hardware occupancy, individual launch overhead and the power impact on unrelated services were not profiled separately.

## Operational record and decision

The experiments shared the host lock `/run/lock/andrew-qwen35-9b-p100-0400.lock` and frozen protocol only. The experimental workspace, CUDA artifacts, CMake cache, binaries and measurements stayed independent. Ten ASTRA sessions stopped the primary under a bounded systemd unit, including the failed placement screen. All ten have before/after receipts with original configuration, unchanged secondary device process list, the expected live chat answer and both slot sizes verified. The last two also verified the follow-up result 41 after the answer 42. The failed placement run exercised automatic recovery. A separate early attempt, sweep02, failed on a private port in TIME_WAIT before stopping production. The listener preflight was corrected and sweep03 completed. The original service remained under its own unit throughout. No experimental code was routed into Andrew.

Five early sessions preserved 16,868 and 11,859 native tokens. After an intervening independent session the live slots held 0 and 81. Five later sessions preserved those entry counts. The other operator reported keeping the original snapshots separately. This experiment did not access those copies or force older state over possible new work. The service and reply checks establish functionality. They do not prove uninterrupted historical cache residency or restoration of old client handles. The native save/restore interface lacks an atomic admission barrier, as described in the reproduction notes.

**Recommendation** — test the opt-in build next with an isolated Runtime and a controlled admission barrier. Measure arrival phases across the entire maintenance cycle, especially the explicit pause path. Exercise long-running compaction and compare fresh and retained production-shaped conversations with known answers. Keep all layers on 04:00.0. Retain the existing release for production until those checks and recovery under concurrent admissions pass.

## Reproduction and evidence

- [Build, commands and recovery procedure](REPRODUCE.md) and [architecture, CUDA and scheduler notes](ARCHITECTURE.md)
- [Production and candidate manifest](measurements/manifest.json), [source of the common workload](common.py) and [state qualification](qualification.py)
- [Full measurements directory](measurements), including text-free JSONL, GPU CSV, host TSV, scheduler transitions and service restoration receipts
- [Matched statistics](measurements/matched.json), [per-case distributions](measurements/distributions.json), [resource readings](measurements/resources.json) and [CUDA event results](measurements/kernel.json)
- [Paired parity](measurements/parity.json), [token parity](measurements/stress-parity.json) and [state and recovery summary](measurements/qualification-summary.json)
- [Independent recomputation and assertions](analyze.py) using Python 3 and the committed measurement files
