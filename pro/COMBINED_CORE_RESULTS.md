# Combined engine core comparison

## Result and scope

The recorded combined engine reduced median foreground interruption TTFT from 2202.953 ms to 621.585 ms, a 71.78% reduction, while background compaction completion increased from 5488.927 ms to 7501.895 ms, a 36.67% increase. Ordinary short-response generation improved from 51.963 to 52.452 tokens/s, about 0.94%. Ordinary prompt-ingestion latency differences were small and mixed; this run does not show that every latency metric improved.

Session: `20261213T215015Z-combined-core`. The candidate was engine commit `67becc5183402f8465ca5b5b0dfa8726f73a401d`, with `LLAMA_ARG_COGNITIVE_PREFILL_SLICE_MS=1000` and `GGML_CUDA_GP100_BF16_HEAD=1`. The reference was the original production executable from source `e9fcc42115953704eefab56485ca46c520660604`, not the experimental executable with its flags disabled.

This session predates the subsequent planned correction to optional scheduling capability metadata. These measurements belong to the recorded executable and mapped-library hashes; a later rebuilt binary must be identified separately even if its computational implementation is unchanged.

All four private-server phases completed in A/B/B/A order, three repetitions each. There are six observations per case and variant, 108 timed requests and 54 matched request pairs. The guard recorded benchmark exit zero, `service_restored=true`, `recovery_verified=true`, and `needs_recovery=false`. The original production service and two-turn native conversation were verified after the session. This analysis did not start GPU work or change services.

## Median measurements

| Case | Original TTFT, ms | Combined TTFT, ms | Original total, ms | Combined total, ms | Original decode, tokens/s | Combined decode, tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short conversation | 193.101 | 194.210 | 1020.793 | 1013.829 | 51.963 | 52.452 |
| Follow-up | 192.236 | 191.447 | 1096.573 | 1087.146 | 51.988 | 52.506 |
| Fixed case 0 | 189.138 | 189.033 | 786.011 | 779.782 | 51.946 | 52.489 |
| Fixed case 1 | 193.645 | 193.277 | 791.676 | 784.111 | 51.892 | 52.497 |
| Fixed case 2 | 189.559 | 189.169 | 786.829 | 780.070 | 51.925 | 52.477 |
| 1170-token prefill | 1774.715 | 1784.802 | 2242.480 | 2253.201 | 51.591 | 52.138 |
| Repeated full prefill, label `warm` | 1778.942 | 1753.336 | 2245.264 | 2227.942 | 51.641 | 52.147 |
| Foreground interruption | 2202.953 | 621.585 | 2243.536 | 661.028 | 49.347 | 50.895 |
| Background compaction | 5037.596 | 7055.578 | 5488.927 | 7501.895 | 50.980 | 51.554 |

The short-response total fell by about 0.68%. The 1170-token prefill TTFT median rose by 10.087 ms, about 0.57%, while the immediate repeat's TTFT median fell by 25.606 ms. Preserve both observations. The overlapping ranges and small sample count do not justify attributing every small difference to a distinct source change or asserting zero latency impact under every condition.

The shared `warm` label is a process/model-warm repetition, not a demonstrated token-cache hit: both variants evaluated all 1170 tokens and reported `cache_n=0`. The genuine follow-up case reused 69 cached tokens and evaluated 28 new tokens in all 12 observations. Context capacity, slot count and prompt lengths were unchanged.

## Interruption and compaction distributions

All values below are in repetition order within each process.

| Phase | Foreground TTFT, ms | Background completion, ms | Background prompt batches |
| --- | --- | --- | --- |
| Original A1 | 2203.631, 1802.018, 3644.252 | 5491.270, 5487.478, 5461.397 | 3, 3, 3 |
| Combined B1 | 719.831, 232.636, 623.008 | 8973.365, 7499.235, 7431.915 | 14, 11, 9 |
| Combined B2 | 709.535, 228.130, 620.161 | 9096.000, 7504.554, 7438.365 | 14, 11, 9 |
| Original A2 | 2202.275, 1803.750, 3641.436 | 5490.376, 5493.841, 5459.839 | 3, 3, 3 |

Original interruption TTFT ranged from 1802.018 to 3644.252 ms; combined TTFT ranged from 228.130 to 719.831 ms. Each interrupted background task evaluated 4174 fresh prompt tokens with zero cached tokens. The candidate's median native prompt rate was 592.999 tokens/s versus 832.980 for the original. This rate includes the interrupted server workload's wall-clock behavior, not an isolated CUDA kernel rate.

The first candidate compaction in each new process still starts with a conservative 64-token policy estimate. Later requests use the learned full-batch cost. The terminal-tail correction prevents the final short output batch from inflating the next request's estimate, explaining why later batch counts fall rather than reproducing the prior shrinkage.

Use these combined figures for the overall original-versus-combined result. The earlier isolated scheduler sweep had a 508 ms median at the same target, but it started directly with interruption work. In this core suite, preceding foreground cases warm the server and change where the fixed arrival offsets fall inside adaptive background batches. Neither number is a hard latency bound.

## Input and output comparison

Pairs were formed by block, case and repetition before testing request hashes. All 54 request hashes matched. Every finish reason, freshly evaluated prompt count and cached-token count matched. Fifty-three generated strings matched exactly. The sole difference was the first compaction in the second candidate process: it added the word `back` to the instruction to retain the original report and link corrections to their source. It emitted 25 instead of 24 tokens while preserving the meaning, 224-item count and source relationship. All foreground arithmetic replies remained exactly `42`.

The common OAI chat reader does not return per-token ID arrays for these cases, so equal empty ID arrays are not evidence of token-ID equivalence. The separate forced-generation/kernel checks provide different numerical evidence. The compaction wording difference is consistent with altered prefill partitioning; complete-model bitwise equivalence is not claimed.

No context capacity, model weights, prompt inputs, generation limits, output precision or slot count was reduced to obtain these results. Conversely, matching finite test outputs is not proof of arbitrary-answer correctness or autobiographical continuity. The private actual-input, state and long-generation qualifications remain separate evidence.

## Sampled resources

The resource summaries use samples between each phase's first request submission and last completed request. They exclude model loading and pre-workload fingerprinting. CPU usage is measured from process user+system ticks; 1.0 means one fully occupied logical core.

| Phase | Samples | Maximum observed VRAM, MiB | Maximum process RSS, MiB | Mean CPU cores | Mean GPU utilization | Mean sampled power, W |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original A1 | 77 | 12353 | 1451.71 | 1.004 | 96.62% | 190.04 |
| Combined B1 | 91 | 12327 | 1451.21 | 1.004 | 97.49% | 184.09 |
| Combined B2 | 92 | 12327 | 1451.29 | 1.004 | 95.97% | 183.28 |
| Original A2 | 78 | 12353 | 1452.05 | 1.005 | 96.36% | 194.45 |

Candidate graphics-clock samples were 1328 MHz throughout. Original samples ranged from 1316 to 1328 MHz. These samples can miss brief resource peaks and do not establish total-system energy savings. Longer maintenance work can consume more energy despite lower sampled average power. The configured total context remained 131072, split into two 65536-position slots.

## Evidence paths and decision

Raw evidence is under the session's `results/00-baseline-core`, `00-candidate-core`, `01-candidate-core`, and `01-baseline-core` directories. Each includes request JSONL, launch parameters, mapped libraries, startup, native properties, before/after slot observations and resource samples. The session guard state and recovery receipt establish the service-restoration boundary. The common protocol and corpus are frozen beside those phase directories.

The combined implementation is justified for continued state and integration qualification: it makes foreground interruption substantially faster, retains ordinary foreground generation behavior, and provides the expected small decode gain from the exact output-head optimization. Its maintenance-throughput cost is explicit. Final readiness must also account for the optional-feature metadata compatibility correction described in `RUNTIME_INTEGRATION_CONTRACT.md`; the current performance result alone is not a deployment recommendation.
