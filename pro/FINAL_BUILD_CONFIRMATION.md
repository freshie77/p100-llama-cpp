# Final-build confirmation

## Scope and identity

This document records confirmation measurements on the actual final engine
`73d14323540f425d84cc4fecbc9673212c985a79`. The earlier corrected scheduler,
combined-core ABBA, and isolated BF16 results remain attributed to their measured
`67becc5` build. They are not pooled with these smaller confirmation runs.

Final commit `73d1432` only removes the optional scheduler entry from the shared
backend feature map. It leaves inference arithmetic and scheduling unchanged.
These confirmation runs nevertheless identify the executable and mapped
libraries that actually ran.

The reference executable is:

```text
/mnt/archive-disks/disk13/andrew-runtime-storage/unified-p100-resident-e9fcc42/bin/llama-server
```

The final candidate executable is:

```text
/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/workspaces/qwen35-9b-pro-20261213/build/bin/llama-server
```

| Actual artifact | Original SHA-256 | Final candidate SHA-256 |
| --- | --- | --- |
| `llama-server` | `df6e4cf169a64f13b5bcc3ef5f61d379182d6382bfa5220418a8e3debf80cd82` | `754b0ad5772e5eca3a482f22ff135506fc2d1894b06028e8d55483da21325564` |
| `libggml-base.so.0.22.0` | `1fed46e9408bdb533f6282da06d865063e82fd3e9e206c2dd91b8cfdf7256796` | `2a33405f029fce91bca9c2644526ae4d635a09bb2759f0dc81ce801e556c529c` |
| `libggml-cpu.so.0.22.0` | `29bc74df2c88bea3ad42b6b24bae6c84deb3b7b52c7cac25a3ec39b7e3e86dc6` | `af660afa6189f6ca94226ffeca40f0c86d0a754ec5c6e508a809d7e3ee8fab33` |
| `libggml-cuda.so.0.22.0` | `0b49385dd9304c5ded8c0bb1f287cc1283aa21d3dfe2703b699bdc66558c5e03` | `320e4efd8bed86699ff74a2517b8c1599189cd6e687235e3d91abf1d2cc9bfd9` |
| `libggml.so.0.22.0` | `3a21f51d388f47dbed9a010c7d962a026fc5510925412ea8c3cac2c8b8d5050c` | `e7948d2a3042871d885850d441c8baa3375e9a9ecb0b2428ad82c429e154dc29` |
| `libllama-common.so.0.3.0` | `568b84304758d152e81b113da3cbc6c37e853a5da3b37c485124f61af8a44a85` | `507ec248852145114e02b2a878d1348085b0fb42f4676a98a1613a3c60462feb` |
| `libllama-server-impl.so` | `1db3936dd1d32f7b1160a74f910ac6351c81974cb28f55cf1cdd6721068a9f40` | `27df3b0f2e3f25e79ff5f05027b287be9509ecf933bac1fb71c929025241f643` |
| `libllama.so.0.3.0` | `4532e27a68f260ca2531a7e41a638096d1dfce26a39a202f069154be9e2afe6b` | `5d1dbce2d0237ce0bf68254a3020dba7af31bda2e686478d20663a1f1ef922cf` |
| `libmtmd.so.0.3.0` | `a7b3931fe0be38731ddb41b18e5f2597747c15c106d90039a5ebba136b4f6687` | `12fdc49ea123587fa26e41865e9d878991382b4536f1da822123fd5b7d9f4c38` |

The executable hash comes from each run's `launch.json`; the library hashes
come from that running process's `mapped-libraries.json`. The original and
candidate load their own bundle libraries. This is a combined candidate
comparison, rather than an isolated kernel toggle.

## Core confirmation: 20261213T222117Z-final-core-confirmation

### Method and completion

The actual primary Tesla P100 ran one original/candidate A/B block, with three
repetitions per case and arm. Each arm contains 27 timed requests covering nine
cases. This is a small confirmation sample with one ordering; the earlier
six-observation ABBA estimates remain separate.

The shared protocol, consumed corpus, template, and workload command match.
Both arms retain the exact model, loaded vision projector, two 65,536-token
contexts, logical batch 4,096, microbatch 2,048, F16 K/V, and disabled checkpoints.
The candidate uses:

```text
GGML_CUDA_GP100_BF16_HEAD=1
LLAMA_ARG_COGNITIVE_SCHEDULER=1
LLAMA_ARG_COGNITIVE_PREFILL_SLICE_MS=1000
```

The original binary uses its existing scheduler without the new target or
BF16 flag. The intended library path, scheduler target, and per-process private
state directory differences are retained in the launch/property receipts.

The session completed with benchmark exit zero, original-service restoration
verified, `needs_recovery=false`, and a successful native two-turn
conversational check. Cold model loading is excluded from per-request TTFT.

### Recorded latency and throughput

The following medians use all three recorded observations in each arm. The
one compaction output-length difference is reported below rather than silently
removed from this workload summary.

| Case | Original TTFT, ms | Candidate TTFT, ms | Original total, ms | Candidate total, ms | Original decode, tokens/s | Candidate decode, tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short conversation | 192.507 | 193.400 | 1,022.060 | 1,015.087 | 51.845 | 52.347 |
| Cached follow-up | 192.521 | 190.982 | 1,096.942 | 1,088.378 | 51.933 | 52.467 |
| Fixed prompt 0 | 187.818 | 187.407 | 785.047 | 778.285 | 51.916 | 52.499 |
| Fixed prompt 1 | 193.935 | 192.790 | 791.811 | 784.068 | 51.895 | 52.446 |
| Fixed prompt 2 | 189.581 | 188.659 | 786.533 | 779.389 | 51.950 | 52.501 |
| Foreground prefill | 1,769.190 | 1,777.209 | 2,234.490 | 2,247.710 | 51.619 | 52.124 |
| Repeated prefill, labelled `warm` | 1,771.155 | 1,771.108 | 2,246.656 | 2,230.981 | 51.584 | 52.165 |
| Foreground interruption | 2,199.632 | 619.739 | 2,240.426 | 659.193 | 49.094 | 50.496 |
| Background compaction | 5,030.014 | 7,077.605 | 5,481.830 | 7,523.743 | 50.907 | 51.545 |

The selected final candidate reduced median foreground interruption TTFT by
**71.825%**, while median background completion increased **37.249%**.
The three measured foreground TTFTs were:

| Repetition | Original, ms | Candidate, ms |
| --- | ---: | ---: |
| 0 | 2,199.632 | 713.890 |
| 1 | 1,798.062 | 239.851 |
| 2 | 3,640.476 | 619.739 |

Original background completion ranged from 5,458.423 to 5,485.382 ms;
candidate completion ranged from 7,423.756 to 9,093.811 ms. Background prefill
used three batches in each original repetition, versus 14, 11, and nine in
candidate order. Each compaction processed 4,174 fresh tokens with zero cached
tokens. This preserves the measured conversation-versus-maintenance tradeoff
seen in the earlier engine, without implying a hard 1,000 ms response bound.

All six interruption replies were `42`. In both arms and all three
repetitions, foreground arrival preceded background first-token output and
foreground completion preceded background completion. Actual arrival lags
were approximately 251, 651, and 1,052 ms.

Short-conversation decode increased **0.968%** and total time decreased
**0.682%**, while its TTFT increased 0.893 ms. Foreground prefill TTFT increased
8.019 ms, or 0.453%. Ordinary TTFT changes are therefore small and mixed;
this run does not establish a universal ingestion/latency improvement.

The true cached follow-up reused 69 tokens and processed 28 new tokens in both
arms. The case named `warm` processed all 1,170 prompt tokens with zero cache
reuse; its label does not establish cached-prefix acceleration.

### Strict input/output pairing

`pro/kernel/analyze-integrated.py` inventories pairs before comparing hashes.
It found 27 paired requests, no missing/duplicate rows, no request-hash,
prompt-count, cache-count, or finish-reason differences, and no analyzer errors.

Twenty-six output texts matched exactly. In the first compaction, the candidate
added the word "back" and produced 25 tokens instead of 24; the meaning was
unchanged. That pair remains visible and is excluded from strict equal-output
timing comparison. Consequently, 26 pairs are timing-comparable under the
strict checker.

For the two exactly matching compactions, the original/candidate total-time
medians were 5,471.902/7,473.750 ms, a **36.584%** background increase. This
supports the same tradeoff without depending on the extra output token.

The ordinary OAI SSE rows do not report token-ID arrays. The analyzer correctly
marks those arrays `not_reported`; empty arrays are not treated as a token-ID
equivalence result. The separate native template/state qualification supplies
its own token-level evidence.

### Sampled workload resources

Resources are limited to the interval from first request submission to the
final completed request, excluding model loading and post-run hashing. The
sample interval is nominally 0.5 seconds and can miss brief peaks.

| Observation | Original | Final candidate |
| --- | ---: | ---: |
| GPU samples | 77 | 90 |
| Workload interval, s | 43.454 | 50.949 |
| Maximum VRAM, MiB | 12,353 | 12,327 |
| Maximum process RSS, MiB | 1,451.27 | 1,451.18 |
| Mean process CPU, occupied cores | 1.0039 | 1.0046 |
| Mean GPU utilization | 97.14% | 97.22% |
| Graphics clock, MHz | 1,328 throughout | 1,328 throughout |
| Memory clock, MHz | 715 throughout | 715 throughout |
| Mean power, W | 189.12 | 183.88 |
| Temperature range | 49–61 °C | 52–60 °C |

Both arms retain the full context/vision configuration and broadly similar
sampled resident resources. Lower mean power does not establish reduced energy:
the candidate workload interval is longer. These are workload samples, not a
maximum-capacity memory stress result.

### Analysis receipts

The analyses use the existing `pro/summarize.py`,
`pro/kernel/analyze-integrated.py`, and `pro/analyze_resources.py` on completed
session files. They run no inference and make no service or GPU changes.

| Session artifact | SHA-256 |
| --- | --- |
| `summary.json` | `396347778ec367dd8c4aa8b965417b77f71a4ffd5809d4397815508a289b180c` |
| `pairwise.json` | `a6a8e007767dd497087e804423d18c2081c51dca9c0f82a97b99fc801ee125b0` |
| `resources-summary.json` | `d40ccce90077d6cf3430967c3448b8a4e69bfb0d7feba8d6cc49d0455d018b79` |

Raw receipts remain under
`BASE/sessions/20261213T222117Z-final-core-confirmation/`.
The evidence packaging step preserves these analyzed files with their actual
source/binary identity. This core confirmation does not resolve separate
component-test or private-replay investigations.

## Large confirmation: 20261213T222248Z-final-large-confirmation

### Method, identity, and completion

This final-build session completed one original/candidate A/B block, with
**one observation per workload and arm**. Each arm records a metadata row and
two timed workloads: large foreground prefill and forced 512-token completion.
It provides a confirmation observation, not a repeated distribution or a new
ABBA estimate.

The original and candidate executable hashes and all eight mapped engine-library
hashes exactly match their respective core-confirmation entries above. Both arms
use the same model, template, protocol, corpus, context/vision allocation, and
workload command; candidate flags are the selected BF16 head and 1,000 ms target.
The live candidate revision matched
`1b474faeb5810a7f5ee082b49bf802c7b4a94452357735c2095b8b7dfd9e4145`
in the captured native manifest
`cc2c94c251f26cd9d7fc12abccac8d224a43bdb19a86b37e21050b46e65ded6f`.

The session exited zero, restored the original production service, verified
recovery, cleared `needs_recovery`, and passed the native two-turn
conversational check.

### Measured results and output checks

| Observation | Original | Final candidate | Candidate change |
| --- | ---: | ---: | ---: |
| 34,918-token prompt TTFT | 44,345.162 ms | 44,381.278 ms | +0.081% |
| Large-prompt total time | 44,951.140 ms | 44,990.062 ms | +0.087% |
| Large-prompt ingestion | 789.099 tokens/s | 788.465 tokens/s | -0.080% |
| Decode after large prompt, 28 tokens | 44.628 tokens/s | 44.437 tokens/s | -0.427% |
| Forced 512-token decode | 52.000 tokens/s | 52.644 tokens/s | +1.237% |
| Forced completion total time | 10,017.990 ms | 9,897.936 ms | -1.198% |
| Forced completion TTFT | 190.469 ms | 191.073 ms | +0.317% |

The strict pair checker found two complete, timing-comparable pairs with no
request-hash, text, finish, prompt-count, cache-count, predicted-count, or
reported token-ID differences, and no analyzer errors.

The large-prompt case processed all 34,918 tokens with zero cached tokens,
generated the same 28-token response, and ended with `stop`. Its ordinary
OAI reader does not report token-ID arrays. The forced completion processed
12 fresh tokens, reused none, generated exactly 512 tokens, and ended with
`limit`. Its complete 512-element token-ID array matched exactly.

The observed forced-length gain supports modest final-bundle decode improvement.
The large-prompt result does not establish an ingestion improvement, and its
short 28-token decode was slightly slower. These are single observations under
one order; do not turn them into a universal performance claim or merge them
with the earlier same-binary OFF/ON BF16 isolation estimates.

### Sampled resources

| Observation | Original | Final candidate |
| --- | ---: | ---: |
| GPU samples | 98 | 98 |
| Workload interval, s | 54.972 | 54.891 |
| Maximum VRAM, MiB | 12,353 | 12,353 |
| Maximum process RSS, MiB | 1,455.71 | 1,454.32 |
| Mean process CPU, occupied cores | 1.0022 | 1.0024 |
| Mean GPU utilization | 99.18% | 98.23% |
| Graphics clock range, MHz | 1,316–1,328 | 1,316–1,328 |
| Memory clock, MHz | 715 throughout | 715 throughout |
| Mean power, W | 210.37 | 209.97 |
| Temperature range | 50–62 °C | 55–64 °C |

These samples use the same workload-only interval and nominal 0.5-second
methodology as the core analysis. Full context/vision resources were retained.
The small mean-power difference is not an energy-efficiency conclusion.

### Analysis receipts

| Session artifact | SHA-256 |
| --- | --- |
| `summary.json` | `cc054a2a44b3e89bcbada69b99c1d1578965a71cb7f23931f79fea3545c971da` |
| `pairwise.json` | `f76a71bfb20a1c6d93e690e765dd0855433d46fd64cab86365760055084bfc82` |
| `resources-summary.json` | `b78953dedcbf16d2fb5bcac47cf75b4dcadc674851fc714a191dc9a4a6b2075b` |

Raw receipts remain under
`BASE/sessions/20261213T222248Z-final-large-confirmation/`.
The analyses and source identities are preserved separately from earlier
performance sessions and from the component/private-replay acceptance work.

## Acceptance boundary after all GPU work

All GPU sessions have ended and the original production service is active.
The targeted final native HTTP/state, template/tokenizer, reversed-slot,
capacity/recovery, and near-64k qualification passed its recorded checks.

The separate final low-level component session,
`20261213T222435Z-state-components-final`, executed six cases with all 33/33
layers offloaded. Save-load and fragmented-context tests passed for both
original and candidate. Rollback failed for both; the process intentionally
returned exit 1, and automatic service restoration and the native conversation
check still passed with no recovery errors. Later partial rollback, dirty-state,
and multi-sequence stages were not reached.

Private replay execution also completed: output bytes matched in all three
comparisons and structural review passed. Manual semantic review remains
blocked/incomplete. Byte equality does not establish the content's factual or
conversational correctness.

These limits remain explicit alongside the actual final-build performance
confirmations. The experiment does not establish production readiness, and no
production deployment is claimed.
