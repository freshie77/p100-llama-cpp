# Exact model and production build audit

## Evidence and scope

This directory records a read-only audit of the exact production GGUF and the original production build. No model inference, service change, or GPU allocation was performed by the audit script. The complete tensor inventory, metadata values, tokenizer identities, build manifest and checksums are in `model-metadata.json`. The reproducible reader is `audit.py`; it imports the GGUF reader from this experiment's exact source baseline.

The baseline commit is `e9fcc42115953704eefab56485ca46c520660604`. The model is `/mnt/archive-disks/disk13/andrew-runtime-storage/models/qwen3.5-9b-defiant-fable-uncensored/Qwen3.5-9B-The-Defiant-Fable-Uncnr-Heretic-NEO-MAX-Q4_K_M.gguf`.

- File bytes: 6,828,993,824.
- File SHA256: `d33db5e583b9c9251402e876443791bc979f12af934bfb0630eadfb456279f84`.
- Tensor payload bytes: 6,818,023,424.
- Tensor elements: 8,953,803,264.
- GGUF version: 3; tensor count: 427; metadata entries: 63.
- Architecture: `qwen35`, 32 blocks, 4,096 embedding width, 12,288 feed-forward width.
- Declared training context: 262,144 tokens. Production allocates 131,072 total context across two 65,536-token slots.

## Hybrid architecture

The exact GGUF sets `qwen35.full_attention_interval=4`. The baseline loader in `llama.cpp/src/models/qwen35.cpp` flags every fourth block as full attention, giving full-attention blocks 3, 7, 11, 15, 19, 23, 27 and 31, with 24 recurrent Gated DeltaNet blocks.

Full attention uses 16 query heads, four KV heads, and 256-element key/value heads. RoPE dimension is 64 with sections [11, 11, 10, 0] and frequency base 10,000,000. RMS epsilon is approximately 1e-6.

Recurrent metadata is convolution kernel 4, state width 128, group count 16, time-step rank 32, and inner width 4,096. The Qwen3.5 loader derives 16 key heads, 32 value heads, a 2,048-element key dimension, a 4,096-element value dimension, and an 8,192-element convolution dimension. The convolution tensors and recurrent state are distinct from the attention KV cache.

The baseline `llama-memory-hybrid.cpp` combines attention and recurrent memory. Its batch splitting preserves recurrent rollback boundaries, and sequence operations affect both components. Native slot save packs prompt state and calls `llama_state_seq_save_file`; a conventional KV-only copy is not an adequate state-preservation test.

## Actual tensor storage

| Type | Tensors | Bytes |
| --- | ---: | ---: |
| Q4_K | 217 | 3,774,873,600 |
| Q6_K | 32 | 1,004,666,880 |
| F32 | 177 | 4,245,504 |
| BF16 | 1 | 2,034,237,440 |

The filename's Q4_K_M label does not mean every large tensor is quantized. The separate `output.weight` tensor is BF16, with shape [4,096, 248,320] and 1,017,118,720 elements. Its absolute GGUF data offset is 10,970,400 bytes, and it accounts for approximately 29.8% of the complete file. This is a concrete decode-bandwidth and launch target, but requantizing or replacing it would change the model and is outside the permitted optimization.

The separate input embedding has the same logical shape, stored as Q4_K in 572,129,280 bytes. In block 0, recurrent QKV and feed-forward down projections are Q6_K, while gate/up/out projections are Q4_K. In full-attention block 3, V and feed-forward down projections are Q6_K; the other large projections are Q4_K. The inventory records every block rather than assuming uniform quantization.

A theoretical unpadded F16 attention KV allocation for eight attention layers and all 131,072 production positions is 4 GiB: two K/V tensors x four heads x 256 values x two bytes x eight layers x 131,072 positions. This is a size derivation, not an observed allocator measurement. Recurrent buffers, model placement, graph workspaces, padding, and projector allocations are additional and must be measured in the integrated session.

## Tokenizer and exact production template

Tokenizer metadata identifies GPT-2 BPE with `qwen35` preprocessing, 248,320 vocabulary entries and 247,587 merges. EOS is ID 248046 and padding is ID 248044. The JSON evidence includes every tokenizer-array length and deterministic UTF-8/JSON hash, plus the special-token pieces.

The production template is `/mnt/archive-disks/disk13/andrew-runtime-storage/unified-p100-incremental-20/cognitive-qwen35.jinja`.

- Production template bytes: 7,850.
- SHA256: `d7e7061f8bf3c5bbf234a04488fb99b95980fc7165ef2bc9c906110132148c0b`.
- Embedded GGUF template length: 7,756 characters.
- The production file is preserved as `production-chat-template.jinja`.

There are exactly three production customizations:

1. `andrew_append_tools` can suppress the template's initial tool prepend.
2. Later system messages are rendered in conversation order instead of rejected.
3. When `enable_thinking=False`, assistant think-wrapper rendering is retained across historical messages.

The benchmark must use this exact production template. A stock embedded template would change both behavior and prompt-cache reuse.

## Original build configuration

The original CMake cache is `/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/builds/primary-priority-e9fcc42-20261212/build/CMakeCache.txt`, preserved as `production-CMakeCache.txt`. It points to `engineering/workspaces/native-priority-production-20261212/llama.cpp`, not the older main checkout at `/home/j/llama.cpp`.

The build is Release, CUDA 12.9.86, compute architecture 60, GCC/G++ 11, and CUDA host compiler G++ 11. GGML CUDA, flash attention, graphs, NCCL, native CPU code, CPU repacking, OpenMP and llamafile paths are enabled. Forced MMQ and forced cuBLAS are disabled. GGML BLAS is disabled. Server/tools/examples are enabled; tests and UI are disabled. `LLAMA_BUILD_MTMD=OFF` is the recorded CMake value; actual binary runtime capabilities must be confirmed from the executable and loaded model configuration, not inferred from this one option.

NCCL resolves to `/home/j/.local/lib/foundry-p100/nccl-2.26.2/libnccl.so.2`. The executable has build-directory RPATH dependencies, while the live service's `LD_LIBRARY_PATH` puts the installed bundle first. Consequently binary SHA alone is insufficient provenance: `session_guard.py` captures actual mapped engine-library paths and checksums from the live process before any controlled session, then compares them after service restart.

The original deployed server SHA256 is `df6e4cf169a64f13b5bcc3ef5f61d379182d6382bfa5220418a8e3debf80cd82`. Its full companion-library manifest is preserved in `production-build-manifest.json`.

## Guard policy and review limits

The parent-owned `pro/session_guard.py` supports a bounded isolated primary-GPU session under the shared host lock. Its tests are in `test_session_guard.py`; the review receipt identifies the reviewed source hash and executed failure paths.

Native production snapshot restore is intentionally not automatic. The current native REST API defers restoration behind a busy slot and offers no atomic expected-task/admission guard. A GET-idle followed by POST-restore can overwrite newer progress if a request arrives between those calls. The guard therefore preserves complete opaque snapshots privately and delegates normal post-restart recovery to the existing Runtime/native-instance mechanism. It does not claim that resident caches were restored from its snapshots.

The functional recovery check is a self-contained two-turn streamed phrase-recall/arithmetic conversation sent directly to the native server. It does not write Runtime's canonical conversation or validate autobiographical knowledge. The common benchmark corpus also contains autobiographical questions without Andrew's actual memory foundation; those rows measure relative native output/performance and cannot certify Andrew's autobiographical truth or complete Runtime integration.

Remaining acceptance requires actual controlled primary P100 sessions, exact-model loading, equivalent tokenizer/template behavior, private-server hybrid-state restore, two-slot scheduling/streaming tests, integrated workload comparisons and measured resource use. Metadata inspection and passing guard unit tests alone are not that acceptance.
