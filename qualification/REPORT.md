# Combined Qwen3.5 9B P100 qualification

Date: 2026-12-14
Branch: experiment/qwen35-9b-combined-20261214
Base combined commit: 9c6f45a
Qualification checkpoint before final scheduler-age fix: b5b89a2

## Implementation retained

- Astra's measured GP100 CUDA prefill paths, recurrent-state rollback repair, batch shaping and attention/FFN changes from c24b1d2.
- Pro's GP100 BF16 output-head path and adaptive background-prefill budget from 67becc5 / 73d1432.
- Both scheduling modes remain selectable: static (budget disabled) and adaptive (1000 ms target).
- The original 2K/reference preset remains available; the selected 4K geometry remains experimental.
- No production merge or deployment.

## Build and unit qualification

- Combined CUDA build completed for sm_60 / Tesla P100 using CUDA 12.9 and GCC 11.
- llama-server version: build 57, combined branch.
- Adaptive prefill policy unit test: PASS (validation, cold start, adaptation, bounds, foreground exclusion).
- Scheduler aging interaction was corrected: the existing aged-maintenance quantum now applies independently of the optional adaptive budget, with the stricter of the two limits winning.
- Rebuild after that correction completed successfully.

## Concurrent foreground / background comparison

Same combined binary, same model, same 8K primary resident prefix and 16K maintenance prompt. Three matched arrivals after observed background progress.

| Mode | Arrival offsets | Foreground TTFT | Background completion |
|---|---|---|---|
| Static, adaptive budget disabled | 275 / 675 / 1071 ms | 2523 / 2113 / 1711 ms | 20.08 / 20.06 / 20.05 s |
| Adaptive, 1000 ms target, after aging fix | 270 / 678 / 1067 ms | 1050 / 675 / 877 ms | 26.81 / 26.39 / 26.31 s |

- Median TTFT: 2113 ms static; 877 ms adaptive (58.5% lower).
- Median background completion: 20.06 s static; 26.39 s adaptive (31.6% longer).
- Foreground completed before background in all six cases.
- Foreground output IDs matched across all tested configurations.
- Generation remained approximately 49-51 tokens/s in these short concurrent tests.
- The adaptive tradeoff is real; neither mode is universally superior. Both remain available.

## Large resident-context incremental prefill

Two repetitions at 60,000 resident tokens. Only the stated fresh tokens were evaluated; cached history is excluded.

| Fresh append | Run 1 | Run 2 | Median throughput | TTFT |
|---:|---:|---:|---:|---:|
| 128 | 383.2 t/s | 389.5 t/s | 386.4 t/s | 393-396 ms |
| 512 | 530.7 t/s | 529.1 t/s | 529.9 t/s | 1030-1034 ms |
| 1,024 | 564.6 t/s | 566.0 t/s | 565.3 t/s | 1853-1858 ms |
| 2,048 | 592.3 t/s | 594.6 t/s | 593.5 t/s | 3512-3525 ms |

Cache accounting was correct for every request. These results closely reproduce Astra's previously measured 60K incremental results.

## Two resident 60K contexts and warm sister adoption

Two repetitions passed.

- Both independent contexts were populated to 60,000 tokens.
- Primary appended 128 fresh tokens while the sister remained resident.
- Sister adoption reused all 60,000 existing tokens and evaluated 512 fresh tokens in approximately 968-970 ms.
- Subsequent sister turn reused 60,543 tokens and evaluated 129 fresh tokens in approximately 417-419 ms.
- Primary remained resident throughout sister work.
- No serialized cache copy or reconstruction was used (copy_performed=false).
- Both repetitions passed cache accounting and state continuity assertions.

## Pause/resume and vision

### Static scheduling control (adaptive budget disabled)

Full 60K dual-context qualification passed:

- Foreground inference completed while the sister remained paused and stationary.
- Resumed and uninterrupted background output IDs and text matched.
- Complete native state blobs were bitwise identical (2,178,889,280 bytes).
- Vision probe returned the expected red result.
- Sister's full native state remained bitwise unchanged after the image request.
- Pause acknowledgement: approximately 3.50 s; resume acknowledgement: approximately 1.44 ms.

### Adaptive scheduling

- Pause/resume kept the sister task stationary while foreground inference completed.
- Resumed and uninterrupted output IDs/text matched.
- The complete serialized state blobs were not bitwise identical: 92,024,520 differing bytes out of 2,178,889,280 (4.22% of serialized bytes). This is a serialization-byte count, not a claim that 4.22% of tensor elements changed.
- Restoring both adaptive states and appending the same 129 fresh tokens produced identical 128-token continuations.
- A second test with 512 generated continuation tokens also produced identical token IDs and text.
- At the first continuation token, top-20 probability sets overlapped 20/20 and the top-1 token was identical. Mean absolute log-probability delta across common top-20 tokens was 0.0403; maximum was 0.1412. The top-1 log-probability delta was approximately 0.000049.
- Therefore adaptive mode is behaviorally consistent in the tested continuations, but it does not satisfy strict byte-for-byte native-state equivalence. Keep this qualification explicit; do not describe the adaptive state as bitwise identical.

## Restoration

After each supervised primary-P100 experiment:

- Original andrew-qwen35-9b-only.service was restored.
- Native health endpoint returned status ok.
- Original 42 then 41 two-turn smoke passed.
- Secondary GPU client identities remained unchanged.
- Final check: primary service active; 2B delegate healthy; Nemotron/Whisper health endpoint healthy; no benchmark process left running.

## Evidence locations

- engineering/qwen35-9b-astra63-20261213/runs/combined-20261214-b
- engineering/qwen35-9b-astra63-20261213/runs/combined-20261214-e
- engineering/qwen35-9b-astra63-20261213/runs/combined-20261214-f
- engineering/qwen35-9b-astra63-20261213/runs/combined-20261214-h
- engineering/qwen35-9b-astra63-20261213/runs/combined-20261214-i
- engineering/qwen35-9b-astra63-20261213/runs/combined-20261214-j
- engineering/qwen35-9b-astra63-20261213/runs/combined-20261214-k
- engineering/qwen35-9b-astra63-20261213/runs/combined-20261214-l

## Decision

Retain both Pro and Astra optimizations and both static/adaptive scheduling modes. The combined engine passes build, scheduler unit, concurrent foreground responsiveness, 60K incremental prefill, dual-resident-context/warm-adoption, rollback, and static pause/resume/vision qualification. Adaptive pause/resume preserves output behavior in the tested 128- and 512-token continuations and close top-20 probabilities, but does not provide bitwise-identical serialized state. Keep the original production engine deployed until the remaining full integrated Runtime/broker qualification and decision on the adaptive default are complete.


## Production deployment and integrated acceptance — 2026-12-14

The preceding sections record historical engine qualification and the earlier decision to retain the original engine. The current accepted production state is the already-built combined engine on rescue2, with the owner's 1,000 ms foreground-priority setting. The engine has completed real conversations through Andrew's production participant ingress and a full resident-preparation/promotion cycle. The separate Runtime-only optional-evidence follow-up has also passed live verification, as recorded below. The final live audit confirms the active preparation drained and is numerically resident.

### Conversation repair and guarded activation

Runtime commit `8d221f32` restored conversation registration. Real attributed participant turns were completed on the original production engine before another cutover. Runtime `109e71e6` then isolated private cognitive work from the authoritative conversational resident state; cold resets were not accepted as normal foreground behavior.

Guarded run `qualification/cutover/runs/combined-live-20261214-02` reached `COMMITTED.json` after three actual participant turns, not a disposable probe with synthetic history. Each turn reached durable completion and had a correlated canonical Andrew reply. Readiness checked native inference, broker health, actual Runtime DMP health on 8768, authenticated `dmp.status`, conversation connection/round trip and the separate participant frontend on 8766. Both `head` and `conversation` were registered.

The guard retained broker manifest integrity checks, frozen run evidence, the shared GPU and Runtime release locks, exact protected process identities and an independent automatic recovery watchdog. The failed earlier disposable recall fixture and all earlier rollback evidence remain preserved. The successful guarded cutover established basic conversational readiness; the separate integrated acceptance below supplied the cache, compaction, sister-slot and foreground-priority evidence.

### Running primary configuration

| Property | Verified production value |
|---|---|
| Candidate directory | `/mnt/archive-disks/disk13/andrew-runtime-storage/unified-p100-combined-35c227d` |
| Native PID / instance | `740845` / `638591225599` |
| Build | `b57-b5b89a2` |
| Executable SHA-256 | `aa322bed403771d573dbf23d6dfb3e6d8c9042fbbd8a6654aa938ca9f1f34e62` |
| Backend revision | `7a23cdaea4c95eb0c10478fcd2b7ba52e882f772d5afef72104fc7dc2fc0b887` |
| Model and resident slots | Qwen3.5 9B Q4; 2 × 65,536 tokens |
| Batch / microbatch | 8192 / 4096 |
| Cognitive scheduler | Enabled |
| Adaptive background prefill budget | **1,000 ms**, confirmed in the running process environment and native properties |
| Recurrent state / vision | Native handling retained; GPU vision projector present |
| Serialized inference checkpoints | Zero |

This deployment used the existing candidate; it did not repeat engine optimization. The original production binary remains available for rollback. The experimental 2,000 ms sweep choice above was superseded by the owner decision recorded in PREFILL_BUDGET_SWEEP.md.

### Post-cutover native ownership repair

The first combined integrated run passed, but a later natural private-helper request exposed a broker transport boundary defect. After its upstream deadline, native task 2666 received cancellation and released about 4.4 seconds later. The FIFO control acknowledgement had a three-second HTTP deadline and expired first. The broker retained ownership evidence and entered `recovery_required`; this was not a planned sleep or proof of a primary-context mapping failure.

Runtime/broker commit `f0856013e5f03a0f10553adea6631682011b3c19` raises that bounded acknowledgement deadline to 30 seconds while preserving FIFO acknowledgement, task binding, instance binding and idle verification. The deployed broker release is `andrew-f0856013e5f0-728df62e6224950e`. Its exact-owner recovery verified the native slot was idle with the recorded task, restarted only the broker and required the startup `native_owner_recovered` receipt for operation `7a15fb5a95a0446cbe4526c1076adeb7`.

Native PID/instance and all Runtime callers were preserved. The release receipt reports success, matching before/after identities for 14 protected units and 137 exact semantic-source backup files. Recovery did not clear ownership blindly, restart the model or overwrite canonical source.

### Live acceptance after the broker repair

`combined-native-acceptance-20261214-02.json` reports success for **eight canonical conversational turns**, from **22:34:12 to 22:36:14 EST**. Each turn is bound to the actual admitted message, completed canonical reply and its authoritative foreground native metrics. Private and prepublication requests are excluded from cache accounting.

| Case | Cached input tokens | Fresh input tokens |
|---|---:|---:|
| Identity | 11,275 | 214 |
| Retained-label setup | 11,526 | 1,521 |
| Warm turn 1 | 13,053 | 1,130 |
| Warm turn 2 | 14,189 | 21 |
| Foreground during helper processing | 14,216 | 428 |
| Continuity after promotion | 10,707 | 320 |
| Emoji handling | 11,033 | 209 |
| Final identity | 11,252 | 1,712 |

The two consecutive warm turns reused resident state. The interrupting foreground turn was admitted while the helper was actually processing; concurrent native samples recorded **one suspension and one resumption**, with **799,068 microseconds** of paused prompt work. Background progress resumed after the native foreground response, and the foreground turn also completed durably. This establishes actual scheduling behavior rather than inferring priority from a configured flag.

Resident readiness was bound to the checksummed authoritative context, a completed replacement-prefill event and an atomic expected-generation/coverage comparison. Preparation covered **61 of 61 source messages**. Promotion advanced generation **37 → 38** and physical primary **1 → 0**, retained **10,707 tokens**, and recorded `successor_resident=true`, zero restore seconds and zero serialized inference bytes. The subsequent continuity turn reused all **10,707** tokens on the promoted physical slot and answered the retained-label question correctly. The test observed no serialized inference files before or after the run.

### Measured backlog and budget decision

The validated generation-37 replacement reached **61/61 coverage**, so that completed cycle had zero uncovered source messages. The following conversational turns created new source material for generation 38. Consequently, the acceptance file's last sample showed **54 uncovered messages in a new preparation**, not an idle completed backlog; the file is not evidence that all subsequent background work had already finished.

Independent monitoring then observed generation 38 complete at **54/54 coverage**, with **11,019 resident tokens**. Further private-helper work restored its view successfully and resident preparation caught up again; the latest recorded ready event in this observation window is **1797305891.6572845** (22:38:11.657 EST). At 22:38:12 EST, the monitored event stream contained **49 retirement FIFO acknowledgements** and no unresolved native owners. These observations are retained in the broker event log in the observation window beginning at byte offset **45027021**.

The native `remaining_prefill` field is a retained cursor/accounting hint and can remain nonzero after `complete=true`. For example, the accepted 61/61 replacement retained a hint of 93 while being complete and resident. Authoritative backlog is measured from retained source count versus covered source count, with native completion and resident readiness checked separately.

The measured source backlog drained at **1,000 ms**. No budget adjustment was warranted or made. This observation is a measured production window, not a claim that future background work will never accumulate.

### Preservation and final live audit

The primary engine remained PID 740845 / instance 638591225599 throughout the broker-only repair. Secondary 9B PID 425880, 2B delegate PID 3645519, Whisper PID 3458307 and RCS PID 3458689 were unchanged, as were the protected audio/Memory service identities. Existing Memory3, autobiographical continuity and immutable historical archives were preserved.

A short recall turn also exposed optional prompt-admission overhead: a 79-character participant instruction led to 1,440 fresh input tokens. The first retained self-view block accounted for a marginal increase of 1,248 tokens, including two tokens closing the preceding assistant message; its own text and system framing accounted for 1,246. Content-free reconstruction matched the original ordered-input SHA exactly. The admission triggers were the formatting word `word` in one supporting quotation and `only` in an architecture reference; this was separate from native cache reuse.

Runtime commit **289bb38a7ddbacea83c967c8b38fa98171cfcb3f** corrects those optional search cues while preserving named subjects, legitimate word-processing/definition questions, explicit self-state questions, actual canonical text and retained evidence. Its **41 focused tests passed**, and immutable Runtime release `andrew-289bb38a7ddb-ff025302722e850d` is deployed. The Runtime-only rollout preserved native PID **740845**, native instance **638591225599** and broker PID **844557**.

Three further live participant turns completed canonically after this deployment. The identical **79-character** recall request reused **13,095 cached tokens** and evaluated **30 fresh tokens**, compared with **1,440 fresh tokens** before the admission correction. Exact ordered-input reconstruction found **zero newly appended system rows**. The 30 fresh tokens comprise **2 preceding-assistant closure + 16 user text + 5 user frame + 7 generation prefix**. Thus this request avoided 1,410 optional-evidence tokens without removing user content or necessary wire framing. The following explicit values question completed normally with **13,134 cached / 1,457 fresh tokens**, showing that relevant cognitive state remains available for an actual self-question. The original message and authoritative autobiographical records were not shortened or rewritten.

The final production audit passed at **22:44:48 EST**, epoch **1797306288.028787**, after the live Runtime follow-up turns and subsequent background preparation. The active Dave generation-38 preparation matched the checksummed source's **65 messages**, covered **65/65**, and reported `ready=true`, `resident=true`, **12,651 occupied tokens** and zero uncovered messages. An untouched historical context was separately **52/52 covered and nonresident**; that context was not misreported as owning the active resident pair.

The broker was **awake**, with **zero ordinary inflight requests, zero unresolved native requests and zero pending ownership records**. DMP's department record and heartbeat were online; the conversation connection was established with no last error. Native PID **740845** / instance **638591225599**, the binary hash, manifest hash and the **1,000 ms** budget were reverified. All checked secondary inference, speech/audio, RCS, broker, Runtime and participant-ingress health endpoints passed, and every protected process identity matched the cutover baseline. No budget adjustment was made.

This completes production acceptance of the combined primary engine with broker `f0856013` and Runtime `289bb38a`: actual canonical conversation, consecutive-turn cache reuse, resident preparation, atomic promotion, continuity on the successor, observed foreground priority and post-release background recovery were all verified. The original engine, immutable sources and historical attempt evidence remain retained.

### Production evidence

- `qualification/cutover/runs/combined-live-20261214-02/COMMITTED.json`, `combined-native.json` and `after-readiness-and-smoke.json`.
- `/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/experiments/conversation-recovery-original-turns-20261214.json`.
- `/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/experiments/native-retirement-recovery-f0856013-20261214/receipt.json`.
- `/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/experiments/combined-native-acceptance-20261214-02.json` and its eight corresponding turn receipts; aggregate SHA-256 `6360486f8ef2eb4d793aacb109f8820d92a55e5bae741cde4b1f0ca57368f9e6`.
- `/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/experiments/combined-prompt-accounting-e9883998-20261214.json`.
- `/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/experiments/optional-evidence-accounting-289bb38a-20261214.json`; SHA-256 `46701334c7e0581f49d54379c8ac552a6b38f3486056d5cf8184875fd9a3f86c`.
- `/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/experiments/optional-evidence-289bb38a-20261214/receipt.json` and `/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/experiments/optional-evidence-live-289bb38a-20261214.json`; live-turn SHA-256 `ec79a84606c8250a25115d7f3a3477ab7f62e607e46f9acc4eba44aad3aee9e6`.
- `/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/experiments/combined-production-final-audit-20261214.json`; SHA-256 `8735dc4bd9472ab1cac0b98ab6fd27584b53eeb4c75864e781c124068ec89368`.
- Append-only `/mnt/archive-disks/disk13/andrew-runtime-storage/cognitive-inference/state/events.jsonl`, including the cited recovery, completion, promotion and later backlog observations.
