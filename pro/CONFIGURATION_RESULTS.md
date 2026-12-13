# Original-production configuration controls

## Scope and outcome

Session `20261213T215403Z-configuration-controls` executed 13 configurations of the **original deployed production binary**, not the PRO candidate. Twelve configurations completed. The partial CPU-placement control failed with an actual CUDA illegal-memory-access error. The session itself completed its control plan, recorded the failed configuration, and restored/verified the original primary service. A session-level `complete.json` is not a claim that every configuration passed.

All controls kept the exact model, 131072 total context, two slots, original template and vision projector. Only the explicitly listed launch/environment settings changed. Ordinary controls used two repetitions of the frozen shared `tune` workload, each with 1746 fresh prompt tokens and no cache reuse. The default at the beginning and end gives four reference observations. The two attention-implementation controls used one shared 34918-token large prompt plus one forced 512-token decode each; the shared large mode does not repeat when `reps=2` is supplied.

The analysis matches case/repetition/request hashes before comparing text, finish and fresh/generated/cache counts. The JSON contains every recorded distribution and paired check. Small differences from two observations, or one in the attention controls, should not be treated as precise population estimates. [Reproducible analyzer](analyze_controls.py), [analysis JSON](results/completed/20261213T215403Z-configuration-controls/configuration-summary.json), [raw control outcomes](results/completed/20261213T215403Z-configuration-controls/results/control-results.json).

## Short-prompt controls

Medians are shown below. The reference row pools the two initial and two trailing default observations. Other rows have two observations each; rep 0 produces 28 tokens and rep 1 produces 25 in these completed controls, matching the corresponding reference replies.

| Control | TTFT, ms | Total, ms | Prompt tokens/s | Decode tokens/s | Prompt batches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Production defaults, pooled n=4 |1846.002|2353.571|950.651|50.295|1|
| Batch 2048 / ubatch 1024 |2634.685|3141.803|665.126|50.398|2|
| Batch 1024 / ubatch 512 |2703.878|3211.807|649.651|50.310|4|
| Threads 16 / batch threads 16 |1845.346|2349.498|951.237|50.664|1|
| Threads 8 / batch threads 8 |1846.012|2350.819|950.588|50.603|1|
| FA off **and** ubatch 128 |3499.278|4038.173|500.472|47.390|14|
| Q8_0 attention K/V |1855.292|2404.112|948.297|46.534|1|
| GDN one column/warp |1987.399|2503.246|883.125|49.540|1|
| GP100 state/fusion path disabled |1976.978|2517.100|887.448|47.296|1|

Every completed short-prompt control preserved the exact reference text, finish reason and fresh/generated/cache counts for its corresponding repetition. This limited corpus does not establish arbitrary long-context equivalence, particularly for the lower-precision cache.

The results support retaining the existing 4096/2048 foreground batch configuration. Smaller global microbatches increased foreground ingestion time substantially. The proposed scheduler instead limits eligible background work while preserving the foreground configuration. Reducing CPU threads to 16 or 8 produced no useful measured ingestion gain; process CPU utilization was already approximately one active core despite a larger configured pool.

The FA-off experiment also uses ubatch 128 to bound materialized-score scratch allocation, so its observed slowdown cannot be attributed to attention choice alone. It is a feasible combined control, not a clean single-variable FA ablation. The separate large-prompt comparison below isolates the supported default-versus-upstream FA dispatch.

The Q8 control retained context capacity but changed attention-cache precision. Its sampled peak primary VRAM was 10809 MiB versus 12345 MiB in the comparable short default legs, a 1536 MiB total-allocation reduction. Decode was slower in this short corpus. That observed VRAM difference includes scratch/allocation behavior; it is not a direct measurement of KV storage alone. Q8 is not proposed for the final exact-value candidate.

`GP100_GDN_CPW=1` and `GGML_CUDA_GP100_STATE_DISABLE=1` both lost performance in the recorded cases. They provide actual-hardware evidence that the existing four-column recurrent prefill and Pascal state/fusion paths are useful inherited capabilities. These baseline optimizations are preserved and are not credited to PRO.

## Attention implementation at large prompt depth

| One observation per setting | Default pre-Volta GEMM attention | Upstream FA dispatch (`GGML_CUDA_FA_GEMM=0`) |
| --- | ---: | ---: |
| Large-prompt TTFT |44.312004 s|52.107683 s|
| Native prompt time |44.220061 s|52.015155 s|
| Native prompt throughput |789.642 tokens/s|671.304 tokens/s|
| Large response output count |28 tokens|26 tokens|
| Forced 512-token decode |51.983401 tokens/s|52.090182 tokens/s|
| Forced 512-token total |10.021258 s|10.000377 s|

The original GEMM path was substantially faster on the 34918-token prompt under these conditions. That workload reaches the source-defined query-batch and KV-depth thresholds for the specialization; the short tune prompt would not establish its effect. The large responses differ in text and token count, so their end-to-end/output rates are not an exact-output timing pair. Input hashes and fresh-token counts match. The forced 512-token completion has identical text, token IDs, finish reason and counts; its small timing difference from one observation per arm does not establish a decode benefit from changing attention dispatch.

## Partial placement failure

The `--n-gpu-layers 32` control leaves one initial recurrent block on CPU in this source revision; the BF16 output head remains on GPU. The original server warned that layer 0 was on CPU while chunked fused Gated DeltaNet was assigned to CUDA0, then disabled that chunked fused path. At about 8.024 seconds in its log, it reported `CUDA error: an illegal memory access was encountered`. The SSE reader received initial content but no completed stream or timings and correctly rejected the run.

No successful latency/throughput sample exists for that control, and none is invented. The evidence establishes a failure of this bounded partial-placement configuration in the current original binary; it does not isolate the precise faulty kernel or prove that every possible CPU/GPU placement must fail. The final candidate retains all layers on the established primary P100 and does not use this placement. [Placement log](results/completed/20261213T215403Z-configuration-controls/results/05-baseline-tune/server.log).

This CUDA failure is separate from the later cancelled-unit supervision incident. The configuration-control session continued with fresh private processes, completed its remaining controls and restored production with verification. The later incident concerns launcher/guard process ownership, not an inference result from this placement test.

## Resources and decision

Sampled peaks for short controls were 12345 MiB at defaults, 12017 MiB with ubatch 1024, 11849 MiB with ubatch 512, 11989 MiB with FA off/ubatch 128, and 10809 MiB with Q8. These reductions came with the latency/precision tradeoffs above. They are not reasons to silently change the accepted production context or cache configuration. [Resource distributions](results/completed/20261213T215403Z-configuration-controls/resources-summary.json).

Retain the production all-GPU placement, 4096/2048 foreground batch sizes, F16 attention caches, default pre-Volta attention and current GP100 recurrent/state optimizations. No command-line configuration from this bounded sweep warrants promotion as a new optimization. The independently implemented BF16-head and background-scheduling changes are assessed in their own isolated and combined comparisons.

Reproduce this analysis without inference:

```bash
python3 pro/analyze_controls.py ../sessions/20261213T215403Z-configuration-controls/results \
  --output ../sessions/20261213T215403Z-configuration-controls/configuration-summary.json
```
