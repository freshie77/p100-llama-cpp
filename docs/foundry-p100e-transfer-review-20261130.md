# Foundry and p100e transfer review for dense Qwen3.5 9B

This is a source and methodology review, not permission to replace the existing engine or an accepted speed claim. Production remains native24. Both 65536-token FP16 contexts, opaque state, vision, source-chain/identity protections and support-GPU allocation remain required.

## Sources and licensing

p100e-engine is pinned at1b2d82bd95a2468eb50696dc1d58f969dba93636 (engramsoftware/p100e-engine). Actual LICENSE is MIT, copyright the p100e authors. THIRD_PARTY_NOTICES identifies ggml/llama.cpp and Kmic-68 MIT origins for fold GEMM, chunked recurrence, attention and SASS tooling. Copying substantial implementation requires retaining those notices. Source is reviewed offline under the existing prefill experiment directory; no p100e server/model is launched.

Owner Foundry is freshie77/foundry, active historical branch issue-47-foundry-prefill, HEAD22cde254dc1f8fac8a6bd91628f596836ddd3f2d. Its many historical branches include prefill staging, synchronization, route dispatch, expert ownership and coordinator lifecycle. Existing modified MoE files, benchmark patches, runtime tree and historical results are preserved without edits. No top-level standalone Foundry license was found in the bounded inventory; owner-authored diagnostics can be adapted within the authorized owner project, while copied upstream code retains its own licensing. This is not an assumption that every historical file is public-domain.

## What actually transfers

| Mechanism | Actual evidence and relevance | Current disposition |
| --- | --- | --- |
| MoE routing, expert stripes, grouped expert kernels, host expert staging | Foundry historical MoE runner. Andrew's9B is dense, fully GPU resident. | Not imported. |
| Tensor-parallel PHB exchange, host/device waits, pinned exchange buffer reuse | Foundry dense27B used two P100s; its MoE trace/profiler unions overlap. Some async variants had a rare unresolved divergence or slight decode loss. | Andrew uses one LM GPU. No support GPU takeover, collective changes or claims of transferable gains. |
| Q4_K vector conversion | Foundry full-output hashes, matched A/B/A and probability checks. | Already in native24 convert.cu; preserve, do not rebuild or count as new. |
| Q6_K vector conversion | Foundry8K gain with possible slight decode loss; opt-in. | Already available but not promoted. Must measure individually on current9B. |
| FFN FP16 intermediate/buffer reuse | Foundry isolated byte-equal outputs and matched27B TTFT/decode tests; alias/disjoint-range guards matter. | Present in current source; inspect actual eligible9B shapes before claiming execution. |
| NN direct dequantization and cuBLAS algorithms3/5 | Foundry measured27B split shapes8704x5120, not current9B. | native24 guards still target5120/8704. Current actual tensors are4096/12288, plus8192/1024/32 projections. A current-shape isolated algorithm screen is prepared; no old percentages transferred. |
| p100e fold FP16 products with FP32 folds/power-of-two prescaling | src/fast/gemm.cu/cuh and vendored gemm-fold. Short half accumulation chains alter arithmetic relative to native24 cuBLAS. SASS path checks kernel provenance with fold_bankfix.py. | Promising algorithm, not byte-identical by assumption. Requires numerical/model and full state gates, not framework replacement. |
| p100e segmented GEMM/prescale/GLU/norm fusion | Explicit buffers/strides in fast/gemm.cuh, scratch bytes, consumer aliases, half saturation statistics. | Transferable ownership/fusion ideas; numerical order, FP16 wire saturation and ggml consumers differ. No blind import. |
| p100e chunked GDN | fast/gdn_chunked.cu adapts Kmic-68 chunk matrices with scratch, FP32/FP64 forms. Actual function rejects unsupported shapes/alignment. | Different reduction/recurrence order. It cannot replace scalar recurrence without new full-input/state/snapshot/continuation validation. |
| p100e batched GDN verification | fast_gdn_verify_test compares sequential and batched T2..8 output/conv/SSM/snapshots bytewise and checks rollback. | Strong methodology; its tests validate p100e buffers/semantics, not Andrew opaque images. |
| Attention, paged quantized KV, decode graphs | Engine has its own layouts, paging/quantization and graph lifetimes; tested primarily27B and multiple GPUs. | Existing FP16 two-slot cache preserved. No KV quantization, speculative/MTP or engine swap. |
| Allocation/lifetime, stream submission | Foundry distinguishes kernel union, host API residence, GPU overlap and request wall time; p100e reuses explicit scratch and pipeline buffers. | Profile actual critical path. Do not add overlapping profiler categories or claim API backpressure as removable latency. |

## Matched GDN evidence already recovered

Existing GDN-CPW candidate (separate from narrow gather) passed all36 fresh cold/warm/incremental token comparisons and all4 opaque cross-version/cross-slot continuation checks. Near65024 cold aggregate100.371/100.476s native24 versus95.209/95.195s candidate. Both still fail80s. 8K cold11.134/11.141s versus10.475/10.475s; warm about1.32s unchanged. Ordinary/helper overlap foreground generation remained about34.7-34.9TPS. These are native components, not resolution of the old actual-production18.2-19.8TPS failures. Full raw failures, resource samples and production rollback evidence remain retained. Candidate is not accepted/deployed.

Current9B algorithm screening must run on04:00.0 only inside the established exact-state native guard, without competing inference, compilation, deployment or support-GPU interference. Synthetic equality on rational random inputs is only screening; actual-model continuation and full numerical/context gates follow before any promotion. Compare promising optimizations individually and record negative results.
