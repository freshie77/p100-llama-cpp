# Matrix and attention implementation, ablations, and remaining limits

This section describes the implemented SM60 paths and measured computational evidence.
It does not replace the matched engine throughput, Runtime, state, or restoration results.
The v5 implementation is recorded in build06 / build-prefill-bulk01; its manifest SHA256 is
d74c1bb97a6b6c2078506142e7c1949e232551f5dbde67838cc9b7e4120e16db.
Build07 / build-prefill-pipe01 additionally retains the opt-in QK lookahead experiment;
its manifest SHA256 is 3ec911d4ca347ab31e3fbac2e0d69e430bc0914c002445db6a13544755125f1b.

## Implemented execution paths

The engine retains the production quantized weights, existing FP16 matrix arithmetic,
FP32 recurrent arithmetic, attention coverage, and KV precision. Model dimensions and
SM60 capability guard each new matrix path.

| Change | Mechanism and scope | Independent control |
|---|---|---|
| FFN staging | Convert the shared activation once; feed the two original half GEMM results directly into SwiGLU. Avoid intermediate half-to-float-to-half traffic. | ANDREW_GP100_FFN_REUSE |
| Direct NN weights | Dequantize Q4_K/Q6_K directly into the column-major NN operand. The 150,994,944 checked actual-model half values matched original dequantization exactly. No persistent weight cache. | ANDREW_GP100_GEMM_NN |
| Measured dense dispatch | Select measured layout/algorithm combinations for the actual FFN and remaining projection shapes. Exact N129 was corrected for the common pending-output-token append. | ANDREW_GP100_GEMM_ALGO=2 and ANDREW_GP100_PROJ_SMART |
| Paired FFN | One strided-batched call for gate/up at N128/512/1024, using TN2/TN2/NN2. Two half outputs occupy one original float output allocation after a full-range alias proof. Extra transient weight memory: 96 MiB. | ANDREW_GP100_FFN_PAIR |
| QK batching | Batch four KV-head groups with the measured original-output QK algorithm. | ANDREW_GP100_ATTN_BATCH=2 |
| Softmax reuse | Retain eight score values per thread between the max and probability passes, preserving operation order. | ANDREW_GP100_ATTN_REUSE |
| Concurrent PV | Run four original per-KV-group PV GEMMs on context-owned streams, handles, and workspaces. The main stream forks after softmax and joins before accumulation or buffer reuse. | ANDREW_GP100_ATTN_PV_STREAMS |
| Optional 4K attention | Extend head batching and concurrent PV to exactly 4096 queries. Queries 2049–4095 keep the prior fallback. | ANDREW_GP100_ATTN_4K |

Each KV tile already uses four ordinary PV GEMMs in the original engine, one per
KV group. Each has M=256, N=4*nq, and K=tile length: four query heads already share
the group's V through adjacent column ranges. The four streams cover all four KV
groups. Rejected mode1 changed these four ordinary calls into a four-item strided
batch; neither formulation consists of sixteen separate query-head GEMMs.

The selected dense setting is GEMM_ALGO=2. GEMM_ALGO=1 remains a numerical ablation:
it reduced isolated error against FP32 but changed sampled incremental output texts.
All-head batched PV mode1 was also rejected because its FP32-reference error grew
about 1.8 times. Neither is part of the proposed reference preset.

The experimental softmax code also fixes a real shared-memory race: maximum and sum
reductions now use separate shared arrays. Previously a fast warp could overwrite
the maximum before another warp had read it. The retained failing checks include
incorrect probabilities and infinities; this was not resolved by loosening a tolerance.

## Reproduction and ablation

The exact build/argument/environment combinations are in astra63/prefill_variants.json.
The reference variant is prefillv5: foreground microbatch2048. The optional prefillv5u4
variant uses batch8192, microbatch4096, and ATTN_4K=1. Both preserve the maintenance-only
2048-token cap through ANDREW_MAINTENANCE_MAX_BATCH=2048. No 8192-query optimization
was selected: its cold 8K screen was slower than 4096.

The concise reference environment is astra63/prefill-proposed.env. Flags are read once
per process, so each ablation starts a fresh engine process. Pairing, layout, and
algorithm choices interact; isolated kernel savings are not additive engine TPS.

Standalone checks compile with the corresponding astra63/compile-*.sh scripts.
GPU checks run through the existing supervised, exclusive-lock session wrapper.
For example, with a new run identifier:

```bash
bash astra63/prefill_session.sh matrix-verify-new \
  previous:gemmfull129:1 \
  previous:attentionraggedcheck:1 \
  previous:attentionlargecheck:1
```

The focused attention executables use the actual device-source kernels and the same
full attention pipeline. attention-ragged-check 4 1 checks q129/513/1025 at
60000+q keys with causal and irregular masks. attention-large-check 4 1 checks q4096
at 8192/64096 keys with both masks. Both completed with zero output-bit mismatches
and nonfinite values. The original 48-case stream-plus-reuse suite also passed
bitwise, including literal 60000-token tails.

Representative measured kernel results:

| Experiment | Original/current comparison | Measured result |
|---|---|---|
| FFN down N1024 | Original TN default vs selected NN default | 16.242 to 7.394 ms; sampled bitwise; include about 0.16–0.20 ms additional NN dequantization |
| FFN up N129 | Earlier selected NN3 vs NN default | 1.695 to 1.342 ms; both match original N129 output |
| FFN down N129 | Earlier selected NN default vs NN4 | 1.666 to 1.305 ms; both match original N129 output |
| Paired FFN N128 | Two TN2 calls vs paired TN2 | 1.867 to 1.761 ms; same dequantization cost |
| Whole attention, q128 / 60000 keys / causal | Original vs QK batch + PV streams + reuse | 22.612 to 12.736 ms; bitwise |
| Whole attention, q4096 / 64096 keys / causal | Original vs proposed 4K path | 361.683 to 331.486 ms; bitwise |

Primary raw evidence is in prefill-compute03/04, prefill-kernels02/04/05,
prefill-concat01, prefill-projection01, prefill-batches01, prefill-ragged01, and
prefill-lookahead01.
MATRIX-ATTENTION.md records exact bounds, harnesses, and rejected alternatives.

## Retained QK lookahead experiment

ANDREW_GP100_ATTN_QK_LOOKAHEAD=1 overlaps the next 2048-key tile's QK with the
current tile's four PV GEMMs. It reuses S after softmax has finished reading it;
PV reads the distinct P buffer. The main stream then joins PV and accumulates
the current output before running the next softmax. The existing chunk size,
softmax order, FP32 output accumulation order, and final partial-tile width stay
unchanged. The main cuBLAS handle explicitly uses its existing owned workspace,
separate from the four worker workspaces; there is no additional allocation.

Eligibility requires the existing streamed-PV path: SM60, one sequence,
16 query heads / 4 KV groups, head/value dimension 256, F16 KV and compute,
at least 4096 keys, main stream 0, and no active graph capture. Lookahead
additionally limits queries to 128–1024. Existing mask/shape checks still apply.

The new attention-lookahead-check 5 1 compared against both the current
stream-plus-reuse path and original attention. All twelve shape/mask cases
passed, comparing 27,262,976 output values against each control with zero bit
mismatches or nonfinite values. FP32-reference errors were identical. Timings
are medians of three measured, alternated runs after warm-up.

| Queries | Keys | Pure causal stream ms | Lookahead ms | Time change |
|---:|---:|---:|---:|---:|
| 128 | 8192 | 1.772 | 1.823 | +2.91% |
| 128 | 60128 | 12.787 | 13.055 | +2.10% |
| 512 | 8192 | 5.965 | 5.818 | -2.46% |
| 512 | 60512 | 42.880 | 41.605 | -2.97% |
| 1024 | 8192 | 11.326 | 11.157 | -1.50% |
| 1024 | 61024 | 82.090 | 80.608 | -1.81% |

The irregular-mask cases showed the same direction: 128 queries regressed
1.55–2.01%, while 512/1024 improved 1.51–3.17%. The full engine was not timed
with this flag enabled. Scaling the causal 60K savings over eight attention
blocks suggests roughly 1.1% of the measured 512-token append time and 0.7%
at 1024, before accounting for integrated effects; these are estimates, not
measured throughput gains. The reference preset therefore leaves lookahead
off. Its bounded gain and small-query regression support ending this avenue
without delaying the final workload matrix.

## Optional 4096 microbatch and numerical scope

Changing the engine microbatch from 2048 to 4096 is a separate numerical decision
from changing the kernel implementation at a fixed shape. In the initial v4u4
comparison against production microbatch2048, all ten sampled argmax IDs matched,
but logits and state hashes differed: maximum logit difference 0.310993, maximum
RMS difference 0.0468105, and maximum KL divergence about 8.25e-8. These are scoped
observations, not a universal behavioral-equivalence proof. A subsequent same-geometry
control compared production and v4 both at microbatch4096: all ten captures
(2,483,200 logits), ten recurrent hashes, and four full-state hashes were bitwise
equal. Thus the standard-append differences came from changing batch geometry.
The separate ragged 4096-versus-production2048 comparison reached maximum logit
difference 4.364 at the 1537-token stage. Subsequent same-geometry v5 controls
passed at both microbatch2048 and microbatch4096: each compared 24 captures containing
5,959,680 logits, 24 recurrent-state hashes, and four full-state hashes, all bitwise.
These results are recorded in prefillv5_ragged_vs_prod_logits8192.json and
prefillv5u4_ragged_vs_prod4_logits8192.json under astra63/prefill_measurements/.
The same-shape 4K attention extension itself passed its four strict bitwise cases.

A matched natural chain also exposed a performance tradeoff: an actual 2049-token
append at resident depth 61759 took 3494.158 ms when microbatch2048 split it into
2048+1, versus 3795.558 ms as one microbatch4096 request, an 8.63% time increase.
The request, cached depth, and output IDs/text were identical. Admission shaping
is therefore a separate measured workload decision; the supplemental
prefill_tail_sweep.py checks 513/1025/2049/2304/3072/4095/4096 fresh tokens at
resident depth 60000 without changing the standard benchmark protocol.

At q4096, source-level attention scratch grows from 178.20 to 706.77 MiB, an extra
528.56 MiB. The explicit concurrent-PV workspaces reserve 16 MiB per backend
context; cuBLAS handle/internal overhead is included in actual measured peaks.
The earlier v4u4 cold 64K run peaked at 13073 MiB, before the attention extension.
The final integrated dual-context/vision measurements decide whether the optional
microbatch4096 preset is appropriate; source allocation estimates are not a
substitute for that gate.

## Measured remaining bottlenecks

The overlap-aware v4 profile is recorded in
astra63/prefill_measurements/prefillv4_profiles.json. PV time below is the union of
its four stream intervals, not the sum of overlapping kernel durations.
Full-attention time includes its QK/PV/softmax components.

| Workload | Dense GEMMs ms | QK ms | PV union ms | Softmax ms | Weight dequantization ms | Full attention active ms |
|---|---:|---:|---:|---:|---:|---:|
| Cold 8192 | 6954.2 | 160.8 | 157.8 | 58.7 | 254.4 | 468.7 |
| 60000 + 128 | 131.5 | 38.8 | 44.1 | 12.0 | 48.3 | 99.8 |
| 60000 + 2048 | 1741.0 | 542.3 | 532.7 | 182.8 | 63.5 | 1310.8 |

Large up GEMMs reach about 17.42 TFLOP/s. The complete cold 8K dense partition
achieves about 16.30 TFLOP/s using the model's measured classical dense count of
13.837 GFLOP/token. That count alone requires 20.76 TFLOP/s for 1500 tokens/s and
27.67 TFLOP/s for 2000, before attention, recurrent work, conversion, or launches.
Full attention adds about 4.19 GFLOP/token averaged over an ideal cold 64000 prompt,
or 7.86 GFLOP/token for an append at 60000, before masked-tile padding. The remaining
bulk limit is mainly arithmetic in this implemented algorithm family.

Dense SM60 MMQ lacks native DP4A and the stock path requantizes activations to Q8_1.
Forcing that path would not preserve the current arithmetic precision. A full half
weight cache cannot fit with the required resident state: FFN weights alone need
9 GiB. A bounded 1.5 GiB Q6 cache could avoid roughly 10 ms per fully warm append
using measured conversion costs, but would add memory-lifetime and vision-pressure
work for a few-percent opportunity. It was not implemented or claimed as a gain.

No direct DRAM bandwidth counter was obtained for these profiles. NVML memory
utilization is a busy-time percentage, not GB/s. The rejected Q4 shared-bank swizzle
preserved every tested half value but slowed conversion about 1.1%, demonstrating
that the static bank-conflict hypothesis did not provide a useful optimization.
