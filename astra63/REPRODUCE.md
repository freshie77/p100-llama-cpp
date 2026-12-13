# Reproducing ASTRA6.3 on rescue2

The private root is `/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/qwen35-9b-astra63-20261213`. The repository is in src. The original branch tip used for all controls is e9fcc42115953704eefab56485ca46c520660604. The selected engine is a93499677407cb79398970317db55966a9c4f650. Subsequent commits add test harness changes and reports. To reproduce the build ID use a fresh copy of the engine commit with its complete history. Use the current branch's harness when testing it. Do not modify the live checkout or reuse a different experiment's files.

## Build

Use GCC and G++ 11.4.0, CUDA 12.9.86, CMake 3.22.1, driver 580.178.04 and the host's native AVX2 build. The script selects Release, SM60, CUDA graphs, Flash Attention and shared libraries. It disables compiler caches, downloads and embedded UI builds. The live server also runs with its web UI off. On a fresh build CMake may warn that no web assets are present. No web assets are needed for the API.

Run the following from the private root. Use a new build directory for a rebuild. The GPU harness consumes build-final/bin. Never change it during an active session. The initial build directory named build contains the earlier screening executable and must not be used for the selected comparison.

```bash
export PATH=/usr/local/cuda-12.9/bin:/usr/local/bin:$PATH
/usr/local/sbin/andrew-storage check
S="$PWD/src/astra63"
MODEL=/mnt/archive-disks/disk13/andrew-runtime-storage/models/qwen3.5-9b-defiant-fable-uncensored/Qwen3.5-9B-The-Defiant-Fable-Uncnr-Heretic-NEO-MAX-Q4_K_M.gguf
nice -n 16 bash "$S/build.sh" "$PWD/build-final"
bash "$S/compile-check.sh"
bash "$S/test-tokens.sh" "$MODEL"
CUDA_VISIBLE_DEVICES="" ANDREW_QWEN_MEMO=1 /usr/local/bin/andrew-workload "$PWD/build-final/bin/llama-resident-prompt-check" "$MODEL"
```

The resident test was also run with memoization off, using five order-balanced pairs on CPU 12. The vocabulary-only programs use no GPU. The exact template is checked against the shared server metadata in each hardware block. Keep generated files outside Git.

## Hardware sessions

Only run during an authorized benchmark interruption. Each invocation acquires the cross-experiment host lock for the full session. It fails before stopping on active tasks, an unexpected model server, additional primary clients, an active dependent service, protocol hash drift or a port conflict. It creates a transient systemd unit with a 12-minute lifetime, whole-cgroup termination and an independent ExecStopPost that starts the original unit. A normal exit and Python exceptions go through the restoration routine. A hard kill has only the systemd service-start fallback. In that case inspect saved state and test live conversation before declaring recovery.

The wrapper uses native slot save/restore in the server's RAM directory, unique temporary names, a private CUDA cache, port 18963 and per-block slot directories. It checks the live service's original argv and configuration, the native application answer, both snapshot receipts and the secondary GPU process list. The checks skip visible newer work. The API can defer a restore if work is admitted between the last status check and the restore command, so this cannot guarantee an atomic admission barrier. A restart changes the server instance and invalidates old opaque prepared-prompt references. Recovery checks verify service and sequence restoration, not survival of client-side handles.

Use new run IDs for every invocation. The production executable always runs privately on port 18963 during a comparison. The flags for final are ANDREW_GP100_HEAD=1, ANDREW_QWEN_MEMO=1 and ANDREW_MAINTENANCE_FENCE=1. All three are opt-in. The installed service is never given these settings.

```bash
bash "$S/session.sh" pair-repeat-a prod:core:3 final:core:3
bash "$S/session.sh" pair-repeat-b final:core:3 prod:core:3
bash "$S/session.sh" state-repeat-a prod:state:1
bash "$S/session.sh" state-repeat-b final:state:1
bash "$S/session.sh" capacity-repeat-a prod:capacity:1
bash "$S/session.sh" capacity-repeat-b final:capacity:1
bash "$S/session.sh" projection-repeat kernel:test:1
bash "$S/session.sh" tuning-repeat prod:tune:3 head:tune:3 memo:tune:3 cpw2:tune:3 threads:tune:3 small:tune:3
bash "$S/session.sh" fence-repeat fence:interrupt:3 prod:interrupt:3
bash "$S/session.sh" variants-repeat fa256:tune:3 plain256:tune:3
```

The separate placement screen in variants01 used --n-gpu-layers 32 with the experiment flags off. It aborted with a CUDA illegal access and is excluded from the repeat sequence. The discarded slice experiments used the pre-fence source described below. The first baseline captured installed service metadata and passive timings with inventory.py and measured the production executable in isolation before the experimental GPU screens.

common.py is the frozen cross-experiment workload. The fixed-conversation-v1 prompts come from the read-only Runtime fixture. qualification.py is the frozen shared qualification-v1.py extension. The native fixture tests behavior at the model boundary and bypasses Runtime retrieval. No authenticated chat is written. extra.py supplies synthetic append, boundary and sustained-generation checks. An earlier baseline-only capture measured the production executable on its own two original native prompt sequences. No equivalent private replay is in the final harness. Compare only rows with the same request hashes. No private text or token files are committed.

## Identifying the screening binaries

The first build directory was configured at the baseline commit. Both early screening builds therefore printed b48-e9fcc42 even with local changes. Use the launch.json revision field, which hashes server-context.cpp, along with the feature environment. The fresh selected build identifies itself as b50-a934996. The paired control launches used the actual packaged binary and its libraries. The paired candidate launches used build-final and its libraries. The release file hashes and the selected build hashes are in measurements/manifest.json.

| Runs | Server source | SHA-256 prefix |
| --- | --- | --- |
| Every prod block | e9fcc42 | c8a8ce8b4f2a |
| sweep01 head and slices | d0210a5 before the fence was added | 9098c19f97ba |
| sweep03 single-feature and tuning blocks | d0210a5 | aaaa1ca39d2d |
| pair01 and pair02 final, state02 and placement/attention screens | a934996 | 1308e246e7a7 |

For sweep01 only, in a separate disposable copy at d0210a5 remove the server-context.cpp fence change introduced between e9fcc42 and a934996. That diff touches only the fence when restricted to this path. The exact file digest was independently reconstructed from Git and verified against the sweep01 launch record. The following commands verify it without checking out a different commit or modifying any file.

```bash
git show d0210a5:llama.cpp/tools/server/server-context.cpp \
  | sed '/^        \/\/ Keep at most one maintenance prefill in flight\./,/^            slots\[\*prompt_slots.begin()\].task->params.cognitive_maintenance;/d;s/if (ret == 0 \&\& (has_output || drain)) {/if (ret == 0 \&\& has_output) {/' \
  | sha256sum
# 9098c19f97ba5646b5ac87122178a87bf6a480973e086266c1eb2003351e9805
```

The early microbatch tests used ANDREW_PREFILL_SLICE values 256, 512 and 1024, with the common interrupt workload. The retained tree omits this rejected feature. The hardware runner should always target the selected build for new comparisons.

## Evidence

The measurements directory contains per-block JSONL, launch and scheduler records, GPU samples, host samples, recovery receipts and summaries. Each host.tsv row records monotonic nanoseconds, summed user/system CPU ticks, RSS bytes and available host KiB. GPU CSV units are in the column names or standard nvidia-smi units. Startup is excluded from sampled utilization approximately, using the readiness time and 200 ms nominal cadence. CPU cores are process CPU time divided by wall time. High-water marks include startup. Request TTFT starts immediately before the loopback POST and stops at the first nonempty SSE content. Total ends on the terminal event. Native prompt_ms excludes parts of admission and transmission. TTFT minus prompt_ms includes queuing and other overhead and is not a pure tokenizer time.

To recompute descriptive statistics from the checked-in quantitative data, run `python3 src/astra63/analyze.py`. For new sessions, collect.py accepts completed run IDs, reads only this experiment's raw data, and strips generated text, token lists and snapshot names. It expects the initial inventory.json, build and screening artifacts. The original unfiltered benchmark records and logs stay under the private root. The session runner does not publish results or alter any systemd configuration. The paired verification in analyze.py is keyed to the original run IDs and the frozen input hashes. Additional runs receive independent performance distributions. A new paired experiment should explicitly bind its own IDs in the checks. The retained candidate source is unchanged since a934996.

For a fresh run on a separate host, the hardware identity, paths and site-specific supervision in session.sh and session.py require review. These are deliberately rescue2-specific scripts. Never disable the preflight with optimized Python. No additional server is needed to inspect this branch's evidence.
