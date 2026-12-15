# Adaptive prefill budget sweep — 2026-12-14

Combined build: b57-b5b89a2, with the aged-maintenance quantum applied
independently of the optional adaptive budget. Same model, 8K resident
foreground prefix, 16K maintenance prompt, 4K microbatch geometry and three
matched arrivals (approximately 270, 675 and 1,070 ms after observed background
prefill progress). Static means adaptive budget disabled. All runs used the
supervised primary-P100 harness and restored the original production service.

## Short foreground/maintenance comparison

| Mode | Foreground TTFT (ms) | Median TTFT | Background completion (s) | Median completion |
|---|---:|---:|---:|---:|
| Static | 2523 / 2113 / 1711 | 2113 | 20.08 / 20.06 / 20.05 | 20.06 |
| Adaptive 1000 ms | 1057 / 845 / 1309 | 1057 | 25.81 / 22.69 / 22.79 | 22.79 |
| Adaptive 1500 ms | 1267 / 1115 / 897 | 1115 | 24.07 / 22.45 / 22.84 | 22.84 |
| Adaptive 2000 ms | 1427 / 1496 / 1310 | 1427 | 23.14 / 21.65 / 20.57 | 21.65 |
| Adaptive 2500 ms | 1557 / 1713 / 1740 | 1713 | 22.24 / 21.05 / 20.63 | 21.05 |

All foreground requests completed before background work. Foreground token IDs
were identical across all tested settings. Median generation remained near
49–51 tokens/s. The 1500 ms setting did not improve background completion over
1000 ms and was slightly less responsive. The 2000 ms setting is the best
balance in this sweep: approximately 32.5% lower foreground TTFT than static,
with background completion only 7.9% longer. The 2500 ms setting recovers about
0.6 seconds of background time but gives up another 286 ms of median foreground
responsiveness.

The prior 1000 ms configuration used an 800/1000 scale factor in the estimate.
The updated budget controller now uses the actual target in milliseconds
(target_ms * 1000 / measured_cost_us) and accepts targets through 3000 ms.
This makes the setting name correspond to the requested slice duration.

## Longer maintenance-generation qualification

A separate 512-token background generation test was run with the same 16K
maintenance prompt, 8K foreground resident prefix, three matched arrival
offsets, and 32-token foreground response.

| Mode | Foreground TTFT (ms) | Median TTFT | Background completion (s) | Median completion | Background generation |
|---|---:|---:|---:|---:|---:|
| Static | 2523 / 2116 / 1718 | 2116 | 29.69 / 29.69 / 29.74 | 29.69 | 49.62–49.92 t/s |
| Adaptive 2000 ms | 1432 / 1492 / 1306 | 1432 | 32.52 / 31.18 / 30.16 | 31.18 | 49.87–49.88 t/s |

Adaptive 2000 ms reduces median foreground TTFT by approximately 32.3%; the
longer 512-token maintenance operation completes approximately 5.0% later.
Foreground output IDs matched exactly in all three repetitions. Background
output wording/token IDs differ from static scheduling, as expected when
floating-point batch geometry changes, but all six generated summaries retained
the required facts: Cedar=Amber, Willow=Violet, 531 records, and the original
report plus its correction. Each generated 512 tokens. Background generation
throughput was unchanged.

## Decision

Use 2000 ms as the experimental combined-engine adaptive target. It is a better
balance than the previous 1000 ms target: it gives up roughly 370 ms of median
foreground TTFT while recovering approximately 1.1 seconds of short background
completion. Under 512-token maintenance generation, the measured foreground
benefit remains material while the completion penalty is about 5%.

This is a benchmark-qualified setting, not a production deployment decision.
Keep static scheduling and the other adaptive targets configurable. Do not
change production services until full Runtime/broker integration qualification
is complete.

## Superseding owner decision

Use 1000 ms for integrated qualification. The measured 370 ms foreground improvement outweighs the 1.14 s background penalty unless actual compaction backlog develops. Retain 2000 ms as a configurable fallback.
