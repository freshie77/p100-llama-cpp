# P100 prefill candidates against revision 24

Production remains native24 / 7539ea94a69a622b03f9728ea1bd9891b21e6b0d. This source review has not established a performance improvement or accepted a new native binary. The existing strict production foreground floor failures remain open.

Pinned inspected sources:

| Source | Revision | License |
| --- | --- | --- |
| shinbunbun/llama-cpp-p100-patches | 1a54d61b201afb5dff9f5c3d4c834066f69f6009 | MIT, copyright shinbunbun |
| sirCamp/flash-attention-legacy | 160e04913e7d2f6b6ade86645485480254068a43 | MIT, copyright Stefano Campese |
| HeikoKramer68/vllm-tesla-p100 | fc8754f759e27b31cd0e8a4571e5dd82e7a136a8 | Apache-2.0, upstream and fork NOTICE |
| qr0n/p100-llama-cpp, original fork | dc5c644 | MIT; retains bundled llama.cpp licensing |

The installed CUDA library exactly matches the original retained build library, SHA256 ebcbd68a25e37269bb0c286b9fd0b21b6fa7bc7312d941883375b48ca4a1bbd4. Source getrows.cu was unchanged between that original core source and revision24 before the candidate patch. The active process maps cuBLAS 12.9.2.10. The actual GGUF has 217 Q4_K, 32 Q6_K, 177 F32 and 1 BF16 tensors; it contains no Q4_0 tensors. The two native KV contexts remain FP16.

| Target | Comparison with revision24 | Disposition |
| --- | --- | --- |
| Original fork GP100 half2 matrix-vector and multi-sequence decode | Existing patches 0007-0009 and 0011 already supply those paths | Preserve; do not claim a new gain |
| Original pre-Volta cuBLAS GEMM attention | Existing patch0010 already supplies it | Preserve as baseline |
| GDN prefill columns per warp | New original-fork patch0018 shares q/k loads and norms over multiple independent state columns; scalar order within each column stays unchanged | Separate compiled GDN candidate, no MMVQ changes included |
| GDN lanes per column, shinbunbun39 | Changes reduction width and accumulation partition; its source predates the fork's fused body/gather/multi-sequence paths | Requires adaptation and numerical comparison; not combined with CPW |
| Narrow scalar/batched get_rows, shinbunbun14+37 | Absent from revision24; flattens independent output elements while retaining actual source and destination strides | Separate compiled gather candidate |
| Q4_0 block extraction, shinbunbun38 | Requires Q4_0 source and FP16 output, with alignment checks | No matching actual model weights or FP16 KV source; do not assume a benefit |
| Weight/split prefetch, shinbunbun32+33 | Designed around host-offloaded experts and shared staging ownership; Andrew uses a dense model with all layers offloaded to its GPU | No measured applicable bottleneck; importing its staging changes is not justified |
| FlashAttention legacy Pascal kernel | FP32 CUDA-core tiles, online softmax, FP16 input conversion; PyTorch binding and layouts differ from ggml | Transferable technique, not a drop-in library; existing GEMM/tile attention must be the comparison baseline |
| FlashAttention legacy GDN scan/prep | Chunk64 recurrence over transformed chunk matrices, fused preparation and scan; remaining output matmuls are performed by PyTorch | A ggml port needs the full transformed-input/output graph and opaque recurrent-state checks, not just copying the scan kernel |
| FlashAttention legacy FP16 linear | HFMA2 with FP32 folds and stream-K; input/output FP16, no GGUF quantized weight interface | A separate quantized dequantization/packing path would need evaluation; preserve current quantization/backend |
| vLLM Pascal changes | SM60 compatibility guards and BF16 conversion fallbacks, model benchmarks use Qwen2.5 FP16/GPTQ INT8 on multiple GPUs | Not a Qwen3.5 Q4_K_M prefill benchmark or transferable throughput claim; retain llama.cpp |
| Original fork0014 recurrent zero fill | Current llama-graph.cpp already uses fill, not multiply-by-zero | Already incorporated |
| Original fork0015 precision selection | New upstream fallback uses FP32 outside verified cuBLAS12.4; current baseline defaults to FP16 | Review with matched numerical tests; reported failures were different hardware/software, not established on Andrew |
| Original fork0017 activation allocation | Fixes K*ncols beyond a fixed activation buffer for larger/drafter matrices | Inspect actual matrix dimensions before applying; no speculative model/backend replacement |

Build evidence is under engineering/experiments/p100-prefill-20261130 on disk13. Both candidates copy native24 and replace only libggml-cuda.so.0.22.0. Every other library retains the installed hash. Compilation used the retained exact nvcc flags and unchanged link objects; commands, source diffs, hashes and upstream revisions are recorded in each build-manifest.json. Candidate libraries were not loaded into production. The two changes remain independent candidates.

Required next measurements: matched native24 versus each candidate at 2048, 4096, 8192, 16384, 32768 and near-full 65024 tokens, both slot orientations; cold/incremental prefill, warm/cold TTFT, generation, mixed foreground decode/background prefill, GPU memory/utilization, batch/microbatch1024 and2048, then applicable rolling and ordinary conversation checks. Preserve output headroom, request deadlines, exact native slot images, foundations, all ready caches and guarded rollback. Exact continuation and numerical gates precede deployment. Do not combine candidates or add upstream percentages.

The original upstream headline results use different models, offloading, speculation and server settings. Neither their reported percentages nor the two successful compilation results establish a gain on Andrew.
