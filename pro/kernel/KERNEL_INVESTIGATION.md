# PRO CUDA kernel investigation

## Verified baseline

Source baseline: e9fcc42115953704eefab56485ca46c520660604.
The exact production model is Qwen3.5 9B Defiant Fable Q4_K_M. Its model SHA256 is d33db5e583b9c9251402e876443791bc979f12af934bfb0630eadfb456279f84. The controlled kernel-only result is recorded below. Integrated qualification remains separate.

The baseline already contains these relevant optimizations:

- GP100 half2 quantized matrix-vector kernels and activation-conversion caching in mmvq-gp100.cu.
- Single- and multisequence in-place recurrent-state and convolution handling, including cache alias/lifetime checks.
- Fused Q/K normalization, beta sigmoid, softplus/bias/multiply and gated head normalization.
- CPW=4 Gated DeltaNet prefill, with 1/2/4/8 override support.
- Pre-Volta cuBLAS-based attention and existing GEMM paths.
- Role-based scheduling and bounded prefill admission in the server.

These are preserved baseline capabilities. Historical percentages in docs/delta-net-fusions.md, docs/fp16-mmvq.md, docs/concurrent-decode.md and docs/prefill-candidate-review-20261130.md are not new PRO results. Much of the older kernel evidence used a different 27B model on two GPUs.

## Candidate: exact BF16 output projection

The model's output.weight is BF16 [4096,248320], 2,034,237,440 bytes, at absolute GGUF byte offset 10,970,400. It is approximately 29.8% of the 6,828,993,824-byte model file. The token embedding has a different Q4_K tensor; the output head cannot be assumed quantized simply because the filename says Q4_K_M.

Source tracing shows one-token output projection uses ggml_cuda_should_use_mmvf and the generic BF16 mul_mat_vec_f kernel. That kernel chooses 256 threads for K=4096. It supports dynamic dimensions, expert/channel/sample selection, fusion, multiple columns and other shapes. In this exact use it does eight BF16 pairs per thread, two FP32 multiply-adds per pair, then an eight-warp reduction. The compiled sm60 specialization contains three CTA barriers, including initialization and a final barrier that this one-column output does not need.

Hypothesis: a fixed-shape kernel can reduce address/control overhead and barriers without changing weights, precision, product order or reduction order.

Implementation:

- mmvf-gp100-bf16-head.cuh contains the fixed 4096-column, 256-thread kernel.
- mmvf.cu enables it only with GGML_CUDA_GP100_BF16_HEAD set to a nonzero integer.
- Dispatch additionally requires sm60, exact [4096,248320] BF16 weights, one input column, one channel and sample, contiguous inputs/output, and no IDs or fusion descriptor.
- Every other shape and mode keeps the original kernel. The default keeps the original kernel too.
- Each thread visits the same columns and performs the same two FP32 multiply-adds in the same order.
- Each warp uses the existing warp_reduce_sum<32>. One lane writes its warp partial. A single CTA barrier makes all eight partials visible.
- The first warp reduces eight partials padded with the same 24 zeros. No BF16-to-FP16 conversion or FP16 accumulation is introduced.

Source reasoning predicts equivalence. The measured tests below establish bitwise equality for the six tested activation vectors; they do not exhaust every possible input.

## Reproducible numerical and timing test

Run build-bf16-head-bench.sh from this directory through the experiment's supervised build mechanism. It extracts the baseline kernel function verbatim from the pinned source revision and compiles it together with the actual candidate header. Thus the baseline reference is not a handwritten approximation of the original arithmetic.

The executable takes:

    bf16-head-bench MODEL_GGUF 10970400 21

Expose only GPU-84d9e89a-352f-b30b-a38e-b82ba39c74ab. The executable also verifies compute capability 6.0 and PCI bus 0000:04:00.0. Run only under the parent experiment's exclusive primary-GPU lease and restoration guard.

It maps the exact GGUF read-only and uploads its original BF16 output weights. It tests six seeded FP32 activation vectors: uniform, normal, large outliers, tiny values, zero and alternating signs. Every output logit is compared bitwise; nonfinite results are failures. It records top-1 indices, maximum absolute/relative error, activation fingerprints and all 21 individual CUDA-event timings per kernel in alternating AB/BA order after three warmups. First-launch timings are recorded separately and are not claimed as independently cold-cache measurements. Register counts and static/dynamic shared memory are recorded too.

This microbenchmark does not establish model-level answer quality, two-slot correctness, client TTFT or integrated throughput. Actual model comparisons and the shared workload corpus remain required.

## Rejected source hypotheses

### Lane-zero GDN exponentials

The GDN source repeats scalar gate calculations across warp lanes. Initial inspection suggested calculating the gate in lane zero and broadcasting. Compiled CUDA12.9 sm60 SASS for the S_v=128, CPW=4, fused Q/K and beta specialization already has exactly two MUFU.EX2 and one MUFU.RCP instructions in its token loop. Restricting active lanes would not remove those warp instructions and would add predicates/branching and shuffles. No implementation was made and no speedup is claimed.

### Replacing GDN token-offset products with pointer increments

The source uses 64-bit stride expressions. Compiled SASS places the long multiply setup outside the token loop and advances pointers with adds inside it. A source rewrite to manually advance pointers would duplicate work already performed by the compiler. No implementation was made.

### Requantizing or converting the BF16 head to FP16

This would change model values or arithmetic and would not be an exact optimization of the specified model. It was not attempted. No secondary-GPU offload or removal of the output head is proposed.

### Repeating historical CUDA-graph and fusion experiments blindly

Baseline documentation records graph and generic fusion regressions on other model/hardware layouts. Those numbers neither prove the current single-P100 workload benefits nor justify removing existing code. No baseline feature is removed.

## Controlled P100 component result: December 13, 2026

Session 20261213T204202Z-kernel-01 completed on the primary P100 under the shared exclusive lock and supervised production restoration guard. The session's completion receipt reports success. Recovery reports the primary service restored and verified with no errors. The separate native two-turn SSE check passed, including the follow-up response and prompt-cache reuse. Existing opaque snapshots were preserved; no automatic production slot-restore call was issued. These operational receipts belong to the parent session and are separate from the kernel measurements.

Raw observations are preserved byte-for-byte at results/kernel-results-20261213T204202Z.jsonl, SHA256 63989ad96386d8e99837b97868cde102d3841b094021d3bcd13e4f8228d389be. kernel-results-summary.json is reproduced by:

    python3 pro/kernel/summarize-kernel.py

The benchmark binary SHA256 is f730b380c85c685f2bc1282f7142048d00cec6ac37e2ee3abff13cfe90803901. The candidate header SHA256 is 3d52787f1b165de4b694eb686cf233e34ba0a7d89e017193bf44e6d825b79635. After the session, the candidate kernel's 120 normalized SASS instruction lines were compared between the harness binary and the full server's mmvf.cu object; they match exactly, SHA256 6ead7ee9f355c92add439849d85a55e45cc08da3d1d9b08fb1a929e42fd9b1c1. Provenance is recorded in results/kernel-source-provenance.json.

### Numerical result

All 1,489,920 logit comparisons (six activation vectors x 248,320 outputs) were bitwise equal. There were zero nonfinite outputs, zero maximum absolute/relative error and identical top-1 indices in all six cases. The original production BF16 output weights were used directly.

### Warm kernel timing

Each row has 21 alternating AB/BA pairs after three warmup pairs. Units are milliseconds. Percentiles use linear interpolation.

| Activation | Baseline mean | Candidate mean | Baseline median | Candidate median | Kernel latency reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 4.487322 | 4.279749 | 4.487680 | 4.278944 | 4.6258% |
| Normal | 4.488120 | 4.283133 | 4.487584 | 4.282976 | 4.5673% |
| Outliers | 4.488125 | 4.278939 | 4.487200 | 4.276864 | 4.6609% |
| Tiny | 4.485854 | 4.277300 | 4.486080 | 4.277920 | 4.6492% |
| Zero | 4.488286 | 4.280811 | 4.487712 | 4.280576 | 4.6226% |
| Alternating | 4.488404 | 4.282208 | 4.487552 | 4.282272 | 4.5940% |
| All 126 pairs | 4.487685 | 4.280357 | 4.487088 | 4.280096 | 4.6199% |

Pooled baseline p05/p95: 4.483232/4.492384 ms. Candidate p05/p95: 4.267752/4.291896 ms. The candidate was faster in all 126 paired observations. The mean saving was 0.207329 ms per output projection. Latency reduction is 100 x (1 - candidate_mean / baseline_mean); the corresponding isolated-component throughput increase is 4.8437%.

These are descriptive measurements from one controlled session. No independence assumption, confidence interval or universal speedup claim is made. First-launch observations are retained in the raw file and excluded from warm statistics; their order is fixed baseline then candidate, so they are not an independently controlled cold comparison.

### Decision and remaining qualification

Retain this candidate for integrated comparison. The exact-weight component tests establish a small, consistent kernel latency improvement and bitwise equality on the tested vectors. The flag remains opt-in. These results do not establish a 4.6% improvement in Andrew's generation throughput, TTFT or end-to-end latency. Ordinary generation, prefill, two-slot scheduling, retained-state continuation, streaming and answer-quality comparisons must be evaluated by the parent integrated workload sessions.

## Integrated BF16 qualification procedure

### Isolate the flag before attributing a whole-model gain

Use the same frozen candidate executable and shared libraries for both arms, with the adaptive prefill slice disabled in both. Set GGML_CUDA_GP100_BF16_HEAD only in the ON arm. Every server process must start fresh because the flag is cached in a function-local static value. The parent harness already starts a private server for each arm, retains the exact model/template/context/two-slot configuration, clears inherited GGML_/CUDA_/LLAMA_ARG_/GP100_ overrides, records loaded-library hashes, and alternates arm order across blocks.

At the time of this review, pro/benchmark.py labels the original production executable as baseline. A production-versus-candidate comparison remains necessary for qualification, but it compares the complete candidate bundle. To attribute the BF16 contribution independently, the parent should also use the same candidate binary as both control and treatment, with only the BF16 flag differing. Record libggml-cuda.so and other loaded-library hashes: the llama-server executable SHA alone does not identify the CUDA kernel in a dynamically linked build.

The reviewed scheduler patch had removed the original aged-quantum branch even when the new slice flag was disabled. The parent has arranged to preserve that original branch as the disabled-feature fallback. Until that fallback is rebuilt, slice_ms=0 alone does not make a production-versus-candidate mixed-workload comparison scheduler-equivalent. A same-candidate OFF/ON comparison avoids this attribution issue in either case.

### Workloads that exercise this kernel

The qwen35 graph gathers requested output positions before the LM head. A normal single-sequence next-token step therefore supplies a contiguous F32 [4096,1] activation to the BF16 [4096,248320] output matrix, with no output bias/fusion or expert IDs. This is the specialized dispatch shape. The final requested output of ordinary prefill can also use this path. A two-column output batch intentionally takes the generic fallback.

Use the frozen shared core workload for short responses, the paired follow-up, fresh prefill, exact-repeat cache reuse and background/foreground overlap. The shared large workload's forced 512-token raw completion is the stronger sustained decode measurement: it ignores EOS, requests token IDs and makes the amount of generation directly comparable. The large prompt tests the same kernel following substantially more attention/recurrent processing.

Run the established state/streaming qualification on the selected candidate configuration. The head specialization does not edit KV/recurrent storage, but integrated save/restore, resumed background generation and long-context continuation still check that the entire engine executes correctly.

A short separate profiler trace, if used, should show ggml_cuda_gp100_bf16_head_kernel in the ON arm. Exclude profiler-instrumented timings from the normal latency distributions. Static dispatch eligibility and matching environment are necessary evidence; a trace would additionally confirm dynamic execution.

### Pairing and performance analysis

Use the read-only analyzer:

    python3 pro/kernel/analyze-integrated.py SESSION/results

Several results directories may be supplied. It inventories rows by session, mode, block, case and repetition before comparing request hashes. Missing variants, duplicate rows, changed request hashes, changed output text, token IDs, finish reason and generated-token counts remain visible. In particular, if a changed first reply changes the follow-up input, the follow-up is reported as a different request rather than silently disappearing.

For latency/throughput comparisons, additionally require equal prompt-token and cache-token counts. Keep cold server startup, first request, subsequent uncached requests and cached repetitions distinguishable. Compare per-case distributions and paired deltas. Short responses are especially sensitive to token count and fixed overhead; use the 512-token result to assess sustained generation. The analyzer retains all recorded distributions and a separate set restricted to matched input/output/cache conditions. It also checks missing entire runs/declared blocks, completion receipts, finite timing values, workload arguments and recorded mapped-library hashes. Only the private per-process slot-save directory is ignored in command comparison. A launcher-only isolation flag is kept distinct from isolation supported by matching CUDA-library evidence. The script preserves the non-timing overlap and qualification receipts. It does not turn missing measurements into passing acceptance.

Require complete SSE streams and successful run receipts; common.py rejects incomplete streams before emitting a timing row. Compare token IDs for the raw completion, text and finish reasons for all matched requests, and exact replay output for hybrid-state qualification. Native direct prompts about Andrew's history do not carry his Runtime memory foundation, so equality supports engine output preservation but cannot prove autobiographical factual correctness.

The kernel-only saving is about 0.207 ms per output projection. Against an approximately 20 ms whole-token path, a roughly 1% decode difference is a scale estimate, not a measured result. It would be incorrect to expect or claim a 4.6% whole-model gain from the kernel percentage. Review repeated measurements, clocks and contention before attributing a small integrated delta. Retain independent numerical/component evidence even when a whole-model timing difference is unresolved.

### Source invariants and remaining correctness scope

The specialized kernel's last weight access is BF16 pair 508559359, containing scalar weights 1017118718 and 1017118719; these are exactly the final two elements of the 4096 x 248320 tensor. Its last activation pair contains elements 4094 and 4095, and its last output index is 248319. Pointer offsets use 64-bit arithmetic. No additional allocation, scratch-cache lifetime or asynchronous transfer is introduced.

All 256 threads reach the single CTA barrier. Exactly eight warp leaders write the eight shared partials before that barrier; the first warp reads those eight values afterward and explicitly supplies zero for its other 24 lanes. Both reduction stages use the existing 32-lane butterfly helper. BF16 values convert exactly to F32, and the FP32 multiply-add order matches the baseline specialization.

The opt-in branch is restricted to sm60, exact tensor geometry, contiguous layouts, one input column/channel/sample and no fusion/IDs. Multiple output columns, noncontiguous layouts, other widths/vocabularies/precisions and fused outputs retain the generic dispatch. The standard CUDA stream orders input production and output consumption. Pascal's baseline CUDA-graph path remains disabled; this change does not modify capture or graph lifetime handling.

No additional arithmetic defect was identified by this source review. Remaining evidence requirements concern actual server dispatch, full-model deterministic output/streaming, integration with cache/state and the workload-level performance distribution. The six exact-weight vectors cover 1,489,920 logits and include outliers/tiny values, but they are not an exhaustive proof for arbitrary nonfinite activations or every backend/platform. The candidate only selects the verified Pascal shape.

## Bounded configuration controls in the production baseline

These controls were found in the pinned baseline source, not invented for the candidate. They are ablations for the parent's controlled original-binary measurements. No measurements are claimed in this section. The reviewed pro/config_controls.py routes every control through the original production binary and retains context 131072, two slots and vision configuration. Ordinary controls use two shared tune repetitions; the paired attention-default/upstream controls use shared large mode. That mode executes one large prompt and one forced 512-token decode, irrespective of the reps argument. Treat these as bounded implementation controls rather than a precise small-delta performance estimate. Keep the exact model, template, context, two-slot configuration and common workload fixed while changing one item. Start a fresh process for every environment-variable variant because several dispatch choices are cached in static values.

| Control | Supported setting | Meaning and scope |
| --- | --- | --- |
| Batch/ubatch | 2048/1024 or 1024/512, versus 4096/2048 | Bounds physical prompt chunks and scheduler admission. These settings reduce scratch demand; they can trade prompt throughput for shorter individual decode calls. |
| CPU threads | --threads 16 --threads-batch 16, or both 8 | CPU work and scheduling control. Keep the full-GPU model placement fixed for attribution; do not infer that more threads help a GPU-dominated path. |
| Partial placement | --n-gpu-layers 32 | This revision counts the output layer. The selected control leaves one initial block on CPU, 31 blocks and the output head on GPU. A setting of 31 would leave two initial blocks on CPU. |
| Recurrent prefill implementation | GP100_GDN_CPW=1 | Selects one state column per warp instead of the baseline default four when processing multiple tokens. Single-token decode already uses one. Existing state and gate fusions remain active. |
| Broader recurrent ablation | GGML_CUDA_GP100_STATE_DISABLE=1 | Disables GP100 in-place GDN/SSM-convolution state handling and the associated gate/normalization fusions. It retains generic recurrence and is broader than the CPW comparison. |
| Attention implementation | GGML_CUDA_FA_GEMM=0, with --flash-attn on | Bypasses the pre-Volta cuBLAS attention specialization and retains upstream FA dispatch. It only matters where the default GEMM path is eligible. |
| Disable FlashAttention | --flash-attn off, F16 K/V, bounded ubatch 128 or 256 | A full attention implementation control with potentially large score buffers. Do not pair it with quantized V or the default ubatch 2048 at maximum depth. |
| Quantized attention cache | --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on | Explicit precision/memory control, not an exact-value optimization and not a proposed default. Recurrent state remains F32. |

### Recurrent support and effective workload coverage

The supported CPW override is in llama.cpp/ggml/src/ggml-cuda/gated_delta_net.cu:326. The launch uses the override only for n_tokens greater than one; the supported specialized choices are 2, 4 and 8, with 1 taking the single-column path. The clean bounded control is CPW=1 versus the existing default 4. The state-fusion switch is defined at gated_delta_net.cu:405; its users include the GDN gather path and the backend gate/norm/SSM-convolution pattern matchers in ggml-cuda.cu.

There is no advertised runtime environment/CLI switch for cparams.fused_gdn_ar or cparams.fused_gdn_ch in this revision. llama.cpp/src/llama-context.cpp:234 initializes both true, and the backend support probe resolves them automatically at line 561. Disabling every CUDA fusion with GGML_CUDA_DISABLE_FUSION would change unrelated matrix-vector paths, so it is not a focused recurrent comparison.

The existing tune workload's fresh multi-token prompt exercises recurrent prefill and is suitable for the CPW control. Do not infer long-context attention or cache quality from those two short repetitions.

### Attention eligibility, scratch size and precision

The GEMM attention implementation requires query batch at least 128 and KV depth at least 4096; see fattn-gemm.cu:315. It also rejects unsupported masks, sinks and nonzero attention bias/softcap. The shared tune workload uses notes(96), so its effective prompt depth must be checked before interpreting a GGML_CUDA_FA_GEMM=0 result. A short prompt below 4096 never selects the default GEMM path and cannot measure its ablation. The existing large-prompt workload supplies meaningful coverage without adding an arbitrary configuration matrix.

A separate GGML_CUDA_FA_GEMM_PREC=32 mode is supported as a precision reference. Default eligible pre-Volta GEMM attention uses FP16 accumulation in relevant matrix products; the precision reference changes arithmetic and may affect outputs. It is not part of the BF16-head optimization and is not required for that flag's OFF/ON comparison.

FlashAttention-off builds a materialized attention score tensor. At 65536 key positions, 2048 query positions and 16 heads, one F32 score tensor alone is 8 GiB: 65536 x 2048 x 16 x 4 bytes. This is a shape-based scratch estimate, not a measured allocation trace; temporary softmax buffers and graph reservation can increase peak demand. With a resident model/cache already consuming most of the 16 GiB P100, the default ubatch is unsuitable for a maximum-depth FA-off experiment. At ubatch 128/256, this one tensor is 0.5/1 GiB. Lowering ubatch bounds this risk but does not itself prove that a configuration will fit.

Quantized V explicitly requires FlashAttention in llama-context.cpp:3599. This build has GGML_CUDA_FA_ALL_QUANTS=OFF; fattn.cu:443 rejects unmatched K/V types under that build option, so use matching q8_0/q8_0 for the bounded cache control. Qwen3.5's hybrid-memory construction applies these cache types to its attention layers while retaining F32 recurrent state (llama-model.cpp:2524). Do not describe Q8 cache as unchanged model behavior, and do not extrapolate short-prompt timings to full-depth cache performance.

### Placement semantics and interpretation

llama-model.cpp:1467 computes the first GPU layer as max(n_layer_all + 1 - n_gpu_layers, 0), then assigns the output with layer index n_layer_all at line 1492. Consequently, n-gpu-layers=31 retains the 2.034 GB BF16 output head on GPU for this model; it does not offload the head to CPU. This source behavior should be checked against startup placement logs in the measured run. The first two model blocks are recurrent, so partial placement also changes recurrent backend execution and CPU/GPU boundaries. Treat it as a placement control, not as a standalone head optimization.
