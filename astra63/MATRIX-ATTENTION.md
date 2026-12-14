# Matrix and attention prefill experiments

This checkpoint describes the experimental CUDA changes and their standalone checks.
All GPU execution belongs to the parent supervised session runner, under the shared
exclusive hardware lease. The helpers reject any exposed device set other than the
primary SM60 device. No production deployment is implied.

## Implemented engine controls

- ANDREW_GP100_FFN_REUSE=1: enable the existing fused FFN staging path for the
  actual 4096 → 12288 → 4096 model. The two GEMMs keep their half outputs and share
  one exact F32-to-F16 activation conversion before the original SwiGLU expression.
- ANDREW_GP100_FFN_PAIR=1: at measured N128/512/1024, run the two FFN GEMMs as
  one strided batch, using TN2/TN2/NN2 respectively. Two half outputs fit in the
  original gate F32 allocation after a full-range alias proof. Extra transient
  weight scratch is 96 MiB; there is no extra output allocation. The flag enables
  required fused staging at those shapes independently of FFN_REUSE.
- ANDREW_GP100_ACT_REUSE=1: independently enable the existing epoch/owner/tensor
  keyed activation conversion cache for the same model shape.
- ANDREW_GP100_GEMM_NN=1: dequantize contiguous Q4_K/Q6_K FFN weights directly
  into the column-major NN operand. Scope: SM60, one 2D matrix, N128–2048,
  4096↔12288, existing half compute. Exactly N4096 is also supported for the
  measured foreground-batch ablation; N2049–4095 remains unchanged. No persistent
  weight copy.
- ANDREW_GP100_GEMM_ALGO=1: measured up algorithm selection plus down ALGO5.
  Down ALGO5 changes accumulation order and improves the sampled FP32-reference
  error; it is not a bitwise-equivalence claim. This is a retained numerical
  ablation, not the proposed selected preset: root's whole-model screen found
  changed incremental texts and maximum logit delta 0.5626.
- ANDREW_GP100_GEMM_ALGO=2: proposed selected original-output-family choices.
  Scoped kernel and native comparisons establish sampled equivalence, not a
  universal proof. New source revisions and unsampled prompt tails still require
  qualification.
- ANDREW_GP100_PROJ_SMART=1: measured bitwise-family dispatch for K4096,
  M8192/4096 at exactly N128/512/1024/1170/2048/4096, plus M4096 at N129.
  Layout selection includes the type-specific Q4/Q6 conversion penalty. N129
  FFN up NN DEFAULT and down NN ALGO4 are separately selected under GEMM_ALGO;
  both matched the original N129 half outputs. Other shapes keep prior dispatch.
- ANDREW_GP100_ATTN_REUSE=1: retain each thread's eight score values between the
  max and probability passes. Chunk size, mask handling, and reduction order stay
  the same.
- ANDREW_GP100_ATTN_BATCH=2: batch the four QK GEMMs with ALGO4, then retain
  four original sequential PV ALGO4 GEMMs. Elementwise kernels cover all 16 heads.
  At q2048 this adds 264.28 MiB transient scratch. Mode 1 remains available only
  to reproduce the rejected all-head-PV numerical regression.
- ANDREW_GP100_ATTN_PV_STREAMS=1: safe QK batching plus four original PV ALGO4
  GEMMs on dedicated context-owned streams/handles/workspaces. Each ordinary GEMM
  already merges four query heads into N=4*nq columns for one KV group; four
  streams cover the four KV groups. Rejected mode 1 strided-batches these same
  four calls, rather than sixteen smaller query-head calls. Each tile forks
  after softmax and joins before accumulation; there is no device-wide barrier.
  Workspace cost is 16 MiB/context. Resources initialize before graph capture.
  Eligible prefill stays uncaptured to preserve concurrency; single-token
  generation remains graph-eligible. Unsupported shapes keep sequential PV.
- ANDREW_GP100_ATTN_4K=1: additionally permit head batching/PV streams at
  exactly q4096. Queries 2049–4095 retain the prior per-KV-group path. At q4096 the
  source-level scratch allocation grows 178.20→706.77 MiB, delta 528.56 MiB;
  actual integrated dual-context and vision peaks require qualification.
- ANDREW_GP100_ATTN_QK_LOOKAHEAD=1: experimental overlap for the existing
  four-group streamed F16 path with q128–1024. After current softmax, precompute
  next-chunk QK into the now-unused S buffer while PV reads the distinct P buffer.
  Softmax and FP32 O accumulation retain their original chunk order. The main
  handle temporarily uses its existing private workspace. No extra buffers.
  The twelve isolated cases passed bitwise, but q128 regressed and q512/1024
  attention gains were only 1.5–3.2%. It remains off in the reference preset;
  no integrated engine gain is claimed.
- ANDREW_GP100_GRAPHS=1: allow SM60 through the existing graph architecture gate;
  all other graph eligibility checks remain.

The shared-memory softmax race is fixed unconditionally in the experimental source.
The max and sum reductions use distinct 32-byte shared arrays. Previously a fast
warp could overwrite the shared max with its partial sum before another warp had
loaded the max. Retaining scores made the hazard reproducible: one failing half
case had 768 incorrect probabilities in exactly three warps and 75 infinities,
while thread 0's max/correction were correct. The strict failures are retained in
prefill-compute01 and prefill-kernels03; they were not numerical tolerances.

## Measured decisions

Run directories are relative to the project root's runs/ directory.

- prefill-compute03 / prefill-compute04: up N2048 TN default 12.505 ms versus
  NN ALGO3 11.838 ms, sampled bitwise. Down N1024 TN default 16.242 ms versus NN
  default 7.394 ms, sampled bitwise, or NN ALGO5 6.395 ms with NRMSE about 0.0034
  versus 0.01615 for the original default. Layout conversion must be included.
- prefill-kernels02: all 150,994,944 actual-model dequantized half values matched.
  Each tested matrix had 50,331,648 values. Direct NN conversion cost an extra
  0.16–0.20 ms versus original dequantization, avoiding a separate roughly
  0.69 ms half transpose.
- prefill-kernels02: batching both QK and PV reduced attention time but increased
  FP32-reference NRMSE about 1.8×. It was rejected.
- prefill-kernels03: QK-only batched ALGO4 matched every sampled output bitwise.
  Four-head QK q128 fell from 0.266 to 0.165 ms. PV had no acceptable batched
  algorithm/layout win.
- prefill-kernels04: all 81 strict softmax cases and both 48-case whole-attention
  suites passed with zero bit mismatches/nonfinite outputs, including literal
  60000-token partial tiles. QK batching plus score reuse reduced whole attention
  time by about 6–15% in matched causal 60000-token cases.
- prefill-concat01: selected paired TN2 at N128 takes 1.761 ms versus 1.867 ms
  for two separate TN2 calls, saving 0.106 ms with equal dequantization cost.
  The raw NN-pair saving was 0.177 ms but TN won after conversion costs. At N512,
  paired TN2 saves 0.543 ms versus the separate NN GEMMs plus 0.33 ms of NN
  dequantization; paired NN2 saves 1.106 ms at N1024. N513 was effectively tied after selecting
  separate up ALGO1; N2048 had no gain and is excluded from the pair engine path.

The prefill-projection01 stream check passed all 48 cases bitwise, including
partial tiles. At 60000+q causal context its whole-attention times were approximately
23.68→13.64 ms for q128, 57.08→48.43 for q512, 103.25→93.35 for q1024,
and 198.38→185.70 for q2048 (paired synthetic pipeline measurements).

prefill-kernels05 also passed all 48 combined PV-stream plus score-reuse cases
with zero bit mismatches and nonfinite values. For literal nkv60000 with pure causal
mask=0, baseline→combined ms were 22.612→12.736 (q128), 52.779→42.449 (q512),
93.932→81.101 (q1024), and 175.869→157.240 (q2048). Mask=1 starts from the causal mask, overrides every 97th key entry to -3
(including entries beyond the causal boundary), and introduces additional
-infinity holes. It is an arbitrary irregular mask, not strictly causal;
its q128 pair was 23.734→13.078 ms.
These distinct mask subsets must not be conflated.

prefill-ragged01 passed all six q129/513/1025 attention cases with zero bit
mismatches/nonfinite values. The N129 GEMM sweep found that up NN DEFAULT
(1.342 ms) preserves the original output and outperforms the earlier selected NN
ALGO3 (1.695 ms); down NN ALGO4 (1.305 ms) likewise matches original N129 and
beats the earlier NN DEFAULT (1.666 ms). These exact choices form build06's
routine-append dispatch correction; other unswept sizes are not inferred from it.
The four q4096 attention cases were also bitwise: pure causal nkv8192 fell
48.776→43.951 ms, and nkv64096 fell 361.683→331.486 ms. This supports the opt-in
exact4096 extension, subject to integrated engine/VRAM qualification.

prefill-lookahead01 passed all twelve q128/512/1024 cases at nkv8192 and
60000+q, with both masks. The candidate matched current streamed PV plus reuse
and original attention bitwise across 27,262,976 values per comparison, with
zero nonfinite values and unchanged FP32-reference errors. For pure causal
60000+q, stream_ms→lookahead_ms was 12.787392→13.055296 (q128, +2.10%),
42.879936→41.605152 (q512, -2.97%), and 82.090210→80.608131 (q1024, -1.81%).
At 8192 keys, time changes were +2.91%, -2.46%, and -1.50% respectively.
The irregular-mask cases had the same direction. These are whole-attention
pipeline measurements with fork/join overhead, not full-engine measurements.
The flag remains off because the attention-only gains are small and q128
regresses; no further integrated qualification is required for an unselected
experiment. The frozen build07 / build-prefill-pipe01 manifest SHA256 is
3ec911d4ca347ab31e3fbac2e0d69e430bc0914c002445db6a13544755125f1b.

Lookahead source bounds are the existing streamed path (SM60, F16 KV/compute,
one sequence, 16 query heads / 4 KV groups, D=DV=256, main stream 0, no graph
capture, supported broadcast mask, at least 4096 keys), plus q128–1024.
After current softmax, the four PV workers read P and V while the main stream
writes next QK into S. Main-stream joins still precede current O accumulation
and next softmax. The final partial tile uses its own key_count for both the
leading dimension and output-group stride. The main cuBLAS workspace is
explicitly distinct from worker workspaces, and its prior selection is restored
on exit; ownership and buffer lifetimes are unchanged.

These are kernel measurements, not fresh-token engine throughput. Root-run native
and HTTP benchmarks provide the actual model throughput and behavior qualification.

## Reproducible standalone checks

Compile scripts run through andrew-workload, expose no GPU while compiling, and
write their executable one directory above the repository.

- compile-dequant-check.sh, then dequant-check.py: actual GGUF Q4/Q6 values and
  fused transpose timing.
- compile-gemm-check.sh, then gemm-check N [main_only]: TN/NN algorithm sweep,
  paired timings, every output versus original and FP32 reference. main_only=0
  includes 8192/4096, 4096/4096, 1024/4096, and 32/4096 projections.
- compile-attention-check.sh, then attention-check: 81 strict softmax cases,
  including masks, full and partial tiles, float/half, q128–2048. Argument 1
  selects the formerly intermittent final float case for diagnostics.
- compile-attention-safe-check.sh [separate|barrier|unsafe ...]: rebuild alternate
  synchronization formulations from the same current device source. Default builds
  separate-array and extra-barrier variants; unsafe reconstructs the historical
  aliasing for diagnosis. It does not modify engine source.
- compile-attention-batch-check.sh, then attention-batch-check: QK-only mode 3,
  strict bitwise comparison with original attention, plus FP32-reference errors.
  Arguments 3 1 also enable score reuse. Mode 1 reproduces rejected all-head PV.
  Cases cover q128/512/1024/2048, contexts 8192/60000/61440 and each base+q,
  causal and arbitrary masks: 48 cases.
- compile-attention-stream-check.sh, then attention-stream-check: mode 4 uses
  four original PV GEMMs on independent handles, workspaces, and nonblocking
  streams. Per-tile event fork/join is included in timing. Arguments 4 1 add
  score reuse. The engine stream path uses the same arithmetic and event order;
  it additionally guards graph capture and owns resources per backend context.
- compile-attention-lookahead-check.sh builds a new attention-lookahead-check
  executable. Arguments 5 1 compare the proposed pipeline with current streamed
  PV plus reuse and with original attention, including FP32-reference errors.
  It covers q128/512/1024 at nkv8192 and 60000+q, both masks (12 cases). Timings
  are stream_ms versus lookahead_ms; historical checker files are unchanged.
- compile-attention-ragged-check.sh builds a separate binary from the same device
  source and stream driver, replacing only its case loop: q129/513/1025,
  nkv60000+q, both masks (six cases). Run attention-ragged-check 4 1.
- compile-attention-large-check.sh similarly builds q4096, nkv8192/64096,
  both masks (four cases). Run attention-large-check 4 1. This standalone check
  intentionally measures a proposed 4096-query head-batching extension; its
  compilation does not change engine source; the later build06 source extension
  enables exactly q4096 only under ANDREW_GP100_ATTN_4K=1.
- compile-ffn-concat-check.sh, then ffn-concat-check N: one interleaved gate/up
  GEMM versus two separate GEMMs. Modes 1/2 are concatenated NN/TN, modes 3/4 are
  strided-batched NN/TN. Packing cost is reported separately. Intended batches:
  128, 512, 1024, 2048, 513, 1170. The engine implements the measured strided-batched
  subset using existing output storage; interleaved-row concatenation is not used.

prefill_tail_sweep.py is a separate supplemental protocol, invoked as
`python3 astra63/prefill_tail_sweep.py PORT tails-60000 REPS`. It seeds 60000 tokens
once and restores the same snapshot outside each measurement, then evaluates
exact fresh tails 513/1025/2049/2304/3072/4095/4096 with generation32. Its records retain
the standard source/tail corpus and fresh/cache assertions while identifying the
supplemental protocol explicitly. The frozen standard workload is unchanged.

The standalone whole-attention drivers use deterministic nonrational synthetic
inputs; actual model logits, recurrent continuity, Runtime state behavior, and peak
dual-context VRAM must come from the separate native/HTTP qualification.

## Remaining ceiling audit

The stock MMQ dispatch in llama.cpp/ggml/src/ggml-cuda/mmq.cu rejects dense
SM60 before its GGML_CUDA_FORCE_MMQ check. The exception below native DP4A
capability is MoE. common.cuh supplies a scalar four-byte multiply/add emulation,
so source forcing is possible, but it does not expose a native integer-dot unit.
The MMQ implementation also quantizes activations to Q8_1. It is not a
precision-neutral substitute for the current F16 activation arithmetic. An exact
F16 fused-dequant GEMM would be a separate implementation still needing evidence
against the already fast library kernels.

Actual text/maintenance runs with two 65536-token slots, F16 KV, and the GPU vision
projector peaked at 12549 MiB in prefill-pair01; the measured microbatch4096 run in
prefill-safe01 peaked at 13025 MiB. inventory.json records 16384 MiB on the primary
device, giving 3835/3359 MiB headroom respectively, before the new 16 MiB of PV
workspaces. These are text-path peaks, not a proof of worst-case vision reserve.
Full FFN half caching alone would occupy 9 GiB. The classical dense weight count
implies about 12.89 GiB for all such half weights, so full predecode cannot fit
alongside the required model/state. A selective 1.5 GiB cache of the 16 Q6-down
matrices could avoid about 10 ms per fresh request using measured conversion cost;
it remains an unimplemented small-append optimization requiring safe eviction and
vision/dual-slot qualification. It cannot explain a large bulk throughput jump.

Measured half GEMM throughput reaches about 17.42 TFLOP/s for up NN3 at N2048
and N4096, versus about 16.49 for original TN2048. The selected original-output
family for down NN default reaches about 14.99 at N2048 and 16.84 at N4096.
The measured-model classical dense count, 13.837 GFLOP/token, would require
13.84/20.76/27.67 TFLOP/s for 1000/1500/2000 token/s before attention, recurrent
work, and launches. Full attention adds approximately 4.19 GFLOP/token averaged
over a cold 64000-token prompt, or 7.86 GFLOP/token for an append to 60000,
before masked-tile padding. This is a practical argument about the measured
classical GEMM implementation, not a universal mathematical impossibility claim.

The Q4 shared-bank swizzle experiment is retained in the separate benchmark
artifacts and rejected: it passed all actual-weight bit checks but was about
1.1% slower. Static bank mapping alone did not identify a useful throughput fix.
