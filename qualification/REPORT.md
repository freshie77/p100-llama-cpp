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
