# PRO engine architecture

## Scope and provenance

PRO starts at production commit `e9fcc42115953704eefab56485ca46c520660604` on `fix/primary-priority-resident-20261212`. The independent branch is `experiment/qwen35-9b-pro-20261213`. The source and installed executable hashes match the captured production manifest. The older `/home/j/llama.cpp` checkout is not this engine's baseline. Original production files, configuration, libraries, and model remain separate from this experiment. See [model audit](model_audit/README.md), [build manifest](model_audit/production-build-manifest.json), and [experiment state](EXPERIMENT_STATE.md).

## Exact model and execution

The exact GGUF is Qwen3.5 9B Defiant Fable Q4_K_M, SHA256 `d33db5e583b9c9251402e876443791bc979f12af934bfb0630eadfb456279f84`, with 6,828,993,824 file bytes and 8,953,803,264 tensor elements. It has 32 blocks, embedding width 4096, and feed-forward width 12288. Every fourth block is full attention: eight attention blocks and 24 recurrent Gated DeltaNet blocks. This follows the file's full-attention interval of four and the actual loader, rather than a generic transformer assumption. [Metadata](model_audit/model-metadata.json); [Qwen3.5 graph and loader](../llama.cpp/src/models/qwen35.cpp).

Full attention uses 16 query heads, four KV heads, and 256-element key/value heads. Recurrent blocks use convolution kernel four, state width 128, 16 key heads, and 32 value heads. Normalization, gated attention, recurrent updates, dense feed-forward projections, and residual additions follow the baseline graph unchanged.

The tensors comprise 217 Q4_K, 32 Q6_K, 177 F32, and one BF16 tensor. The separate BF16 output projection is [4096, 248320] and occupies 2,034,237,440 bytes; the input embedding is Q4_K. Requantizing that output head would change the specified model. The exact production tokenizer and custom Jinja template are retained; the embedded GGUF template differs from the production template. [Tensor inventory and template audit](model_audit/README.md).

## State and context capacity

Production allocates 131072 total context positions across two 65536-position slots, with F16 attention K/V storage. The unpadded attention-only allocation derives to 4 GiB across eight attention layers; recurrent buffers, rollback state, graph workspace, model tensors, and the vision projector are additional allocations. This derived size is not an allocator measurement.

`llama_memory_hybrid` owns both attention memory and recurrent memory. Batch splitting preserves the recurrent rollback window. Full sequence serialization writes both components; partial-only checkpoints intentionally omit attention tensors while retaining recurrent state. Sequence removal consults recurrent validity before changing the attention cache. A KV-only copy cannot establish correct continuation. The server also serializes its prompt representation. [Hybrid memory](../llama.cpp/src/llama-memory-hybrid.cpp); [recurrent memory](../llama.cpp/src/llama-memory-recurrent.h); [server slot persistence](../llama.cpp/tools/server/server-context.cpp).

The production vision projector is loaded. The baseline server consequently disables context shifting and shifted-chunk cache reuse, including for subsequent text requests. Exact-prefix prompt reuse remains available. Qualification must therefore test capacity rejection, compaction, full hybrid-state restoration, and continuation after recovery; enabling generic context shifting would change the production configuration. [Model loading and prompt processing](../llama.cpp/tools/server/server-context.cpp).

## CPU prompt preparation

The existing resident-prompt protocol caches derived token vectors on the CPU. It is not a separate reasoning model or an autobiographical store. Preparation validates the exact tokenizer/template profile, renders and tokenizes an append, proves its delimiter/tokenizer seam, and returns an opaque reference bound to key, revision, slot, and engine epoch. Inference acquires that prepared vector only if those identifiers still agree. Stale references require reseeding complete messages.

The cache permits four entries, bounds each prepared vector at 131072 tokens, and limits rendered fragments to 2 MiB. Its qualified profile requires non-thinking text and excludes tools and media; other requests retain the ordinary complete path. This reduces repeated prompt construction without replacing GPU recurrent/KV reuse. [Resident cache](../llama.cpp/tools/server/resident-prompt.h); [native preparation and acquisition handlers](../llama.cpp/tools/server/server-context.cpp).

## Two slots and cooperative scheduling

Both physical slots belong to the primary model on PCI 04:00.0, UUID `GPU-84d9e89a-352f-b30b-a38e-b82ba39c74ab`. Task roles determine conversational priority; slot numbers do not represent people, input modalities, or independent identities. The secondary P100's delegation and audio responsibilities remain separate.

The server task queue admits requests, builds a shared native batch, executes it, then publishes results and revisits queued work. During decode, a worker handles read-only slot/metrics queries; mutating tasks wait for the existing execution boundary. Pausing skips a slot while retaining its task, sampler, prompt, and hybrid context. Closing an HTTP stream instead invokes cancellation and is not equivalent to suspension. [Queue](../llama.cpp/tools/server/server-queue.cpp); [scheduler and iteration](../llama.cpp/tools/server/server-context.cpp).

The baseline suspends background prefill for foreground work and permits measured shared decode under its existing 1.5-times-step-cost policy. PRO preserves that policy and adds an opt-in background prefill time target, complete-device synchronization, and adaptive batch sizing. Actual media presence is tested through the token container's media map: `has_mtmd` alone also marks ordinary text routed through a loaded vision frontend. Foreground batching remains unchanged. [Scheduling details and limits](SCHEDULING.md).

## Pascal paths and new kernel

The baseline already supplies GP100 half2 matrix-vector paths, activation-conversion caching, fused Q/K normalization, beta sigmoid, softplus/bias/multiply, gated normalization, recurrent-state handling, and CPW=4 Gated DeltaNet prefill. These are inherited capabilities, not new PRO improvements. [Kernel investigation and source references](kernel/KERNEL_INVESTIGATION.md).

PRO's opt-in BF16 output-head kernel specializes the exact one-column shape while preserving weight values, FP32 product order, and reduction order. One controlled P100 component session measured mean latency 4.487685 ms versus 4.280357 ms, with bitwise equality for all 1,489,920 tested logits. That is a 0.207329 ms component saving; it does not establish model-level TTFT or throughput improvement. [Raw-result summary](kernel/kernel-results-summary.json).

CUDA graphs are compiled in, but the backend explicitly disables them below Volta, including this P100. A CMake `ON` value is therefore not evidence of runtime graph replay. [CUDA graph enablement](../llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu).

## Reproducibility and outstanding risks

The independent build uses CUDA 12.9.86, GCC/G++ 11.4, CMake 3.22.1, Release mode, and CUDA architecture 60. CUDA/flash-attention/NCCL/native-CPU/OpenMP are enabled; forced MMQ and cuBLAS are disabled. Compile parallelism defaults to four jobs, bounded to eight. Matched runtime launches retain the production batch/microbatch of 4096/2048; thread sweeps explicitly set both inference and batch thread counts. Build-job counts are distinct from inference-thread counts. [Build script](build.sh); [original CMake cache](model_audit/production-CMakeCache.txt).

Outstanding integrated risks include small-batch throughput loss, numerical changes from different batching, checkpoint/restore latency, prompt growth, contention, sampling overhead, and long-context execution. The shared benchmark protocol and private server preserve model, template, context capacity, and slot count while measuring these effects.

Controlled sessions use a shared primary-GPU lock and supervised service recovery. Opaque snapshots are preserved privately; the guard does not claim atomic restoration into busy production slots. Native tests do not certify Runtime integration or autobiographical truth. Engine readiness requires the actual integrated results, not compilation, metadata inspection, or the isolated kernel win. [Session guard](session_guard.py); [benchmark harness](benchmark.py).
