# PRO Qwen3.5 9B inference-engine qualification report

**Status: controlled experiment complete. The opt-in candidate has measured benefits and targeted preservation evidence, but is not fully qualified for production integration. The shared native recurrent-rollback failure remains unresolved.**

PRO has implemented two opt-in changes: an exact-shape Pascal BF16 output-head kernel and completion-aware background prefill slicing. In the completed combined comparison against the original production binary, median foreground waiting during compaction fell from 2202.953 to 621.585 ms (71.78%), while background completion rose from 5.489 to 7.502 seconds (36.67%). Short-response decode improved about 0.94%. A separate same-binary OFF/ON comparison measured a 1.65% sustained-decode gain from the BF16 specialization with two observations per arm. Ordinary prompt-ingestion differences were small and mixed; the data does not establish an improvement in every latency metric.

A later queued-cancellation incident exposed a supervision defect and required manual recovery. The corrected supervisor subsequently passed live direct-guard SIGKILL recovery and cancellation while waiting for the shared lock. Final-build timing confirmation and targeted native state, pause/resume, near-capacity, reversed-slot-role, template and manifest checks completed. A bounded recurrent-rollback assertion fails in both original and candidate libraries, preventing later native stages from running. Private replay preserved all three tested outputs exactly, but independent contextual semantic review was blocked and is incomplete. These limits prevent a blanket production-qualification claim.

The computational implementation measured in the corrected sweep, BF16 isolation and combined core is commit `67becc5183402f8465ca5b5b0dfa8726f73a401d` on `experiment/qwen35-9b-pro-20261213`. It includes the terminal-tail estimator correction. A later metadata-only correction is commit `73d14323540f425d84cc4fecbc9673212c985a79`; it removes an optional scheduling key from a cross-backend retained-state compatibility map. The numerical implementation is unchanged. The rebuilt executable and properties are separately identified and have passed the targeted native checks and supplemental timing confirmations below. Measurements remain attributed to their actual recorded build. Results labeled **pre-correction** precede the terminal-tail fix. No experimental engine has been deployed.

## 1. Verified baseline and independent workspace

| Item | Verified value |
| --- | --- |
| Authoritative source repository | `/home/j/p100-llama-unified` |
| Production source branch | `fix/primary-priority-resident-20261212` |
| Production source commit | `e9fcc42115953704eefab56485ca46c520660604` |
| Independent branch | `experiment/qwen35-9b-pro-20261213` |
| Independent source | `/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/workspaces/qwen35-9b-pro-20261213/src` |
| Independent build | Same workspace's `build` directory |
| Original deployed executable | `/mnt/archive-disks/disk13/andrew-runtime-storage/unified-p100-resident-e9fcc42/bin/llama-server` |
| Original executable SHA256 | `df6e4cf169a64f13b5bcc3ef5f61d379182d6382bfa5220418a8e3debf80cd82` |
| Toolchain | CUDA 12.9.86, GCC/G++ 11.4, CMake 3.22.1, Release, sm60 |

The source baseline was verified against the installed production manifest and source hash. The original repository's checked-out branch was not assumed to represent the live engine. The independent clone, branch, build cache, binaries, generated CUDA artifacts and results remain separate from the other experiment and production. [Production manifest](model_audit/production-build-manifest.json), [original CMake cache](model_audit/production-CMakeCache.txt), [model/source audit](model_audit/README.md).

The primary device is the Tesla P100-PCIE-16GB at PCI `04:00.0`, UUID `GPU-84d9e89a-352f-b30b-a38e-b82ba39c74ab`. The second P100 at `03:00.0` retains its existing independent inference/audio workload; the Quadro K2200 remains the display device. The observed host has two Xeon E5-2698 v3 processors, 64 logical CPUs, 236 GiB Linux-reported RAM and about 210 GiB available at the initial audit. Both P100 power limits were 250 W. These are observed host values, not hardware assumptions. [Initial observation](initial-observation.json).

## 2. Exact model and retained architecture

The exact production file is `Qwen3.5-9B-The-Defiant-Fable-Uncnr-Heretic-NEO-MAX-Q4_K_M.gguf`, 6,828,993,824 bytes, SHA256 `d33db5e583b9c9251402e876443791bc979f12af934bfb0630eadfb456279f84`. It contains 8,953,803,264 tensor elements across 427 tensors. Of its 32 blocks, 24 use recurrent Gated DeltaNet and eight use full attention. It is not treated as a conventional attention-only transformer. The output projection is a separate BF16 `[4096,248320]` tensor occupying 2,034,237,440 bytes; the embedding is Q4_K. Neither was converted or requantized. [Exact inventory](model_audit/model-metadata.json), [architecture](ARCHITECTURE.md).

Every matched private-server launch retains the production allocation and front end:

| Setting | Value |
| --- | --- |
| Total context | 131072 |
| Slots and per-slot context | Two slots, 65536 each |
| GPU placement | All model layers on the established primary GPU |
| Logical batch / physical microbatch | 4096 / 2048 unless explicitly identified as a configuration control |
| Attention K/V | F16 / F16 unless explicitly identified as the nonpromoted Q8 control |
| Flash attention | Enabled except the explicit bounded attention control |
| Vision projector | Original projector loaded and offloaded, original image-token limits |
| Prompt template | Original custom `cognitive-qwen35.jinja` |
| Cognitive scheduler | Original cooperative two-slot scheduler enabled |
| Idle slot/RAM prompt caching and checkpoints | Original production settings preserved |

The two slots remain execution states of one primary model with roles determined by the active tasks. They do not become different people, input modalities or independent identities. The secondary GPU's independent cognitive and audio responsibilities are unchanged.

Hybrid serialization includes both attention memory and recurrent state. A KV-only copy is not used as a substitute. The existing resident-prompt CPU preparation/cache protocol, revision checks, tokenizer seams and native-state boundaries remain in place. The original vision-enabled server disables ordinary context shifting. Qualification must therefore distinguish capacity rejection and state/compaction recovery from a context-shift feature that is unavailable in this production configuration. [Architecture and source links](ARCHITECTURE.md).

## 3. What changed

### Exact BF16 output-head specialization

`GGML_CUDA_GP100_BF16_HEAD=1` enables a specialized matrix-vector path only for compute capability 6.0, the exact BF16 output-head shape, one contiguous F32 activation column, contiguous output, and no fusion or expert IDs. Other shapes/platforms keep the existing path. The specialization preserves the original BF16 values, FP32 multiply-add order and reduction order. It removes generic addressing machinery, unrolls the fixed pair loop and reduces CTA barriers from three to one. Both inspected kernels use 31 registers without spills. [Kernel investigation](kernel/KERNEL_INVESTIGATION.md), [implementation](../llama.cpp/ggml/src/ggml-cuda/mmvf-gp100-bf16-head.cuh).

### Completion-aware background prefill

`LLAMA_ARG_COGNITIVE_PREFILL_SLICE_MS` enables a target duration for background-only text prefill. An initial batch of at most 64 tokens establishes cost; later eligible batches use 80 percent of the requested budget and remain bounded by the configured batch/microbatch and a 32-token floor. Completed device work is synchronized inside the existing queue-yield boundary. Foreground batching and the baseline shared-decode policy remain unchanged. Unset or zero restores the original scheduler behavior, including its existing aged-quantum branch. [Scheduling design and tests](SCHEDULING.md).

A review caught a production-applicability issue: ordinary text passing through the loaded vision front end has a multimodal wrapper even when it contains no media. Eligibility now checks the actual media map. Another review found that a short final batch can overestimate the next full batch's per-token cost. Commit `67becc5` excludes output-producing terminal batches from estimator learning while preserving their synchronization and queue boundaries. A focused test verifies that a one-token/180 ms tail does not shrink an already learned allowance, while a genuine full-batch slowdown still does.

Neither option changes the model, context capacity, tokenizer, slot count, sampling protocol, recurrent-state storage, streaming format or production deployment. They remain opt-in.

### Runtime metadata compatibility correction

Read-only inspection of the active Runtime broker found that `inference_state_features` is treated as a cross-backend retained-state contract. Advertising the optional primary scheduling feature there would reject an unchanged auxiliary backend when that route is configured. Commit `73d1432` removes the optional feature-map key while retaining the explicit scheduling configuration field. The inspected broker's auxiliary URL was already empty; this is a real configured-auxiliary compatibility issue, not evidence that the experiment disabled a currently active route. No Runtime or secondary source/configuration was edited. The final private `/props` and candidate native manifest must agree on the rebuilt server revision. [Integration audit](RUNTIME_INTEGRATION_CONTRACT.md), [candidate manifest recipe](NATIVE_MANIFEST.md).

## 4. Measurement and evidence rules

All actual GPU sessions acquire `/run/lock/andrew-qwen35-9b-p100-0400.lock`. The lock spans state capture, primary-only service interruption, private measurements, original-service restoration and functional verification. Sessions use a bounded systemd unit and an independent `ExecStopPost` recovery action. The test process retains a guard-owned process group, and only its own private processes are cleaned up. Protected secondary-GPU, RCS and speech-recognition process identities are checked during the lease. The initial launcher had a queued-cancellation failure despite these mechanisms; the incident, correction and two successful live fault checks are described in the recovery section. The original failed attempt remains classified as manually recovered. [Session guard](session_guard.py), [launcher](run_session.py).

Both independent experiments use the same frozen `common.py` protocol, SHA256 `5dffbac97f3cb17f3d8bb1fc4092d7b0a6dabec906f64a5d6ab22a648bd36742`, for the shared comparison. It uses greedy sampling, seed 42, actual SSE streams, first nonempty content for TTFT, terminal stream time for end-to-end latency, and native prompt/decode/cache accounting. The core comparison uses A/B/B/A server order, three repetitions per server leg, giving six observations per case and variant. Background compaction is interrupted at offsets of 0.25, 0.65 and 1.05 seconds; both streams must finish.

The five exact prompt strings consumed by the common protocol are packaged in `used-prompts.json` with the original source-file hash and the consumed-list hash. Unused `conversation_state`, `memory_expectation`, participant and other source-container metadata are omitted. The historical questions in that fixture do not receive Andrew's Runtime foundation, so generated responses to them are numerical/output checks, not verified historical accounts. A repeated prompt labeled `warm` in the shared protocol can be warm at the model/process level without reusing prompt tokens; the report uses actual `cache_n` values.

Each server leg records its executable, command, environment, actual mapped engine-library hashes, configuration, model-load time and resource samples. The stricter pair analyzer inventories every expected case before matching input hashes; changed first replies cannot silently remove changed follow-up requests from acceptance. [Pair analyzer](kernel/analyze-integrated.py), [resource analyzer](analyze_resources.py).

Sharable raw evidence is collected through an explicit whitelist. Opaque native snapshots, state binaries, private replay input arrays and private generated content are excluded. Incomplete attempts occupy a separate `partial` directory. Every copied or derived artifact has a SHA256 manifest and transformation description. [Evidence index](results/index.json), [collector](collect_results.py).

## 5. Verified kernel component result

The actual primary P100 ran six activation families against the exact production BF16 weights: uniform, normal, outlier, tiny, zero and alternating inputs. All 248320 logits for each family were bitwise equal: **1,489,920 tested values, zero mismatches and zero nonfinite values**. Twenty-one alternating pairs per family produced 126 warm timing observations per kernel.

| Measurement | Existing kernel | Specialized kernel |
| --- | ---: | ---: |
| Mean output-head time | 4.487685 ms | 4.280357 ms |
| Median | 4.487088 ms | 4.280096 ms |
| Sample p95 | 4.492384 ms | 4.291896 ms |
| Mean saving | | 0.207329 ms, 4.620% latency reduction |

The candidate was faster in all 126 recorded pairs. Its normalized generated device code matched the independently built server object's specialization. This is a verified component improvement. It is **not** a 4.6 percent whole-model generation or TTFT improvement; whole-model attribution remains a separate comparison. [Raw kernel session](results/completed/20261213T204202Z-kernel-01/evidence-manifest.json), [kernel summary](kernel/kernel-results-summary.json).

### Isolated whole-model BF16 contribution

Session `20261213T214700Z-bf16-isolation-large` uses the same `67becc5` candidate executable and mapped libraries for both arms, with the scheduler slice disabled. Only `GGML_CUDA_GP100_BF16_HEAD` changes. Both A/B and B/A blocks have identical model, template, context, workload command, non-BF16 environment and mapped-library hashes. Thus the reference here is the candidate with its new kernel **off**, not the original deployed executable. The original-production comparison is a separate final combined qualification.

| Measurement, median of two observations per arm | Candidate head OFF | Candidate head ON | Change |
| --- | ---: | ---: | ---: |
| Forced 512-token decode throughput | 51.780361 tokens/s | 52.636885 tokens/s | +1.654% |
| Forced 512-token end-to-end time | 10.062169 s | 9.899529 s | -1.616% |
| Large-prompt TTFT, 34918 input tokens | 44.347090 s | 44.393858 s | +0.105%; no ingestion improvement established |
| Decode after the large prompt, 28 output tokens | 44.504864 tokens/s | 45.167667 tokens/s | +1.489% |

All four case pairs have identical input hashes, text, finish reasons, fresh/cache counts and output-token counts. Both forced 512-token pairs also have identical complete token-ID sequences. The analyzer reports no missing pairs or errors and verifies flag isolation with actual mapped-library evidence in both blocks. The result supports a small integrated decode gain consistent with the component saving; two observations per arm cannot establish a tight population estimate or a universal speedup. [Paired evidence](results/completed/20261213T214700Z-bf16-isolation-large/pairwise.json), [summary](results/completed/20261213T214700Z-bf16-isolation-large/summary.json).

## 6. Initial integrated scheduler result: reject the 100 ms setting

Session `20261213T205543Z-sched100-core-04` completed all four core server legs against the original deployed binary. The BF16 specialization was disabled, isolating the scheduling change. This policy predates the terminal-tail estimator correction.

| Metric, median of six observations | Original production | 100 ms scheduler | Interpretation |
| --- | ---: | ---: | --- |
| Foreground TTFT during compaction | 2192.516 ms | 284.197 ms | 87.04% lower waiting time |
| Foreground total during compaction | 2233.686 ms | 325.828 ms | Both streams completed |
| Background compaction total | 5481.771 ms | 24333.249 ms | 4.44 times longer; unacceptable practical cost |
| Background prompt throughput | 833.403 tokens/s | 174.913 tokens/s | 79.01% lower throughput |
| Ordinary short TTFT | 196.355 ms | 195.122 ms | No material change established |
| Ordinary short decode | 51.626 tokens/s | 51.626 tokens/s | No material change established |
| Ordinary short total | 1027.650 ms | 1028.121 ms | No material change established |

The baseline used three prompt batches for a 4174-token compaction; the 100 ms candidate used 130 or 131. The smallest completed batch cost about 180 ms, while the policy budget reserved only 80 ms. This made the requested target unattainable and repeatedly selected the 32-token floor. The gain in conversational waiting is real, but it does not justify retaining this setting as the final recommendation.

All 54 paired request hashes matched. Fifty-two output strings matched exactly. The two compaction differences added only the word `back` to the instruction to link corrections to their source; they did not change the instruction's meaning. Different numerical batching can change token choices, so this result is not full-model bitwise equivalence. Ordinary follow-ups reused 69 prompt tokens and evaluated 28 new tokens. The shared `warm` repeat reused zero prompt tokens and reevaluated its 1170-token prompt. [Core summary](results/completed/20261213T205543Z-sched100-core-04/summary.json), [full pair inventory](results/completed/20261213T205543Z-sched100-core-04/pairwise.json), [scheduler analysis](SCHEDULER_RESULTS.md).

## 7. Scheduler targets before and after the estimator correction

A separate bounded sweep bracketed three candidate targets with original-production baseline runs. Each candidate target has three observations. These results remain valuable as the reason for tuning and fixing the estimator; they are not final-policy results.

| Target | Foreground TTFT median | Observed TTFT range | Background total median | Prompt batches |
| --- | ---: | ---: | ---: | --- |
| Original production, six bracket observations | 2205.955 ms | 1792.972–3646.692 ms | 5481.391 ms | 3 |
| 1000 ms | 581.889 ms | 552.604–665.277 ms | 9054.115 ms | 14–15 |
| 500 ms | 436.292 ms | 308.667–441.760 ms | 10970.980 ms | 27–37 |
| 250 ms | 299.601 ms | 227.467–358.513 ms | 14870.472 ms | 72–98 |

Later requests at the smaller targets used progressively smaller chunks. Source review identified terminal-tail cost observations as an inappropriate estimate for the next full prefill batch. The corrected policy was measured separately below. The 1000 ms setting was the best background-efficiency choice in this pre-correction sweep and was subsequently selected using the corrected sweep and combined qualification. [Raw sweep evidence](results/completed/20261213T210137Z-scheduler-target-controls/evidence-manifest.json).

### Corrected sweep and provisional selection

Session `20261213T214619Z-scheduler-tail-controls` measured the rebuilt committed policy after excluding terminal batches from learning. Original production brackets the sweep with six total observations; each candidate target has three. The source and library fingerprints are retained with the raw runs.

| Target | Foreground TTFT median | Observed TTFT range | Background total median | Prompt batches, in request order |
| --- | ---: | ---: | ---: | --- |
| Original production | 2203.728 ms | 1786.736–3631.399 ms | 5471.481 ms | 3, 3, 3 in each bracket |
| Corrected 1000 ms | 508.017 ms | 232.458–583.825 ms | 7823.578 ms | 15, 11, 9 |
| Corrected 500 ms | 307.112 ms | 216.411–439.774 ms | 8772.051 ms | 26, 23, 22 |
| Corrected 250 ms | 329.117 ms | 302.602–361.013 ms | 14807.081 ms | 73, 73, 73 |

The 1000 ms setting is selected for combined qualification: in this sweep it reduces median foreground waiting by 76.95% while increasing background completion time by 42.99%. The 500 ms setting is an explicit lower-latency alternative with more background cost. Fixed request offsets interact with batch boundaries, so the three-observation medians do not establish a universal monotonic latency curve or a hard response-time guarantee.

The corrected estimator no longer accumulates the short-tail penalty seen in the earlier sweep. At 1000 ms, background batches decline from 15 to 11 to nine as full-batch cost observations improve. All compared request hashes, finish reasons, fresh prompt counts and cache counts match. Each candidate phase's first compaction adds the semantically equivalent word `back` and emits 25 instead of 24 tokens; every other compaction and every foreground `42` matches. End-to-end totals include that small output-count difference, so these results are not a bitwise-equivalence claim. [Corrected analysis](SCHEDULER_TAIL_RESULTS.md), [raw corrected sweep](results/completed/20261213T214619Z-scheduler-tail-controls/evidence-manifest.json).

## 8. Combined engine against original production

Session `20261213T215015Z-combined-core` compares the original deployed engine with candidate `67becc5`, using the 1000 ms scheduler target and BF16 head together. A/B/B/A server order and three repetitions per leg yield six observations per case/variant, 108 timed requests and 54 input pairs. This is the headline original-versus-combined result; it predates the later metadata-only rebuild.

| Median | Original production | Combined candidate | Observed change |
| --- | ---: | ---: | ---: |
| Foreground TTFT during compaction | 2202.953 ms | 621.585 ms | -71.78% |
| Foreground total during compaction | 2243.536 ms | 661.028 ms | -70.54% |
| Background compaction total | 5488.927 ms | 7501.895 ms | +36.67% |
| Short-response total | 1020.793 ms | 1013.829 ms | -0.68% |
| Short-response decode | 51.963 tokens/s | 52.452 tokens/s | +0.94% |
| Follow-up total | 1096.573 ms | 1087.146 ms | -0.86% |
| Fresh 1170-token prefill TTFT | 1774.715 ms | 1784.802 ms | +0.57% |
| Repeated full-prefill TTFT | 1778.942 ms | 1753.336 ms | -1.44% |

Original interruption TTFT ranged from 1802.018 to 3644.252 ms; the candidate ranged from 228.130 to 719.831 ms. All foreground requests arrived before background first text and completed first. Candidate background batches were 14, 11 and nine in each process as the nonterminal cost estimate learned. The earlier isolated sweep's 508 ms median remains a tuning result: preceding foreground work and fixed arrival offsets change which batch boundary an interruption encounters.

All 54 input hashes, finish reasons, fresh-prompt counts and cached counts match. Fifty-three texts match exactly. One compaction adds the equivalent word `back` and emits 25 rather than 24 tokens. Empty OAI token-ID arrays do not prove token-ID equality; the separate forced-generation test supplies that evidence. Follow-ups retain 69 cached and 28 fresh tokens. The `warm` repeat still reprocesses all 1170 tokens.

The fresh-prefill median increase of 10.087 ms is retained in the report alongside the improvements. Six observations and overlapping ranges do not justify a claim of zero latency impact in every condition. The combined change is justified for continued qualification by its much shorter interference delay and modest decode gain, with its background-throughput cost stated explicitly. [Detailed combined analysis](COMBINED_CORE_RESULTS.md), [summary](results/completed/20261213T215015Z-combined-core/summary.json), [strict pair inventory](results/completed/20261213T215015Z-combined-core/pairwise.json).

## 9. Original-binary configuration controls

Session `20261213T215403Z-configuration-controls` executed 13 settings of the original production binary. Twelve completed; the one-block-on-CPU placement failed with CUDA illegal memory access. The control session completed its plan and restored production, but that does not turn the failed setting into a passing test.

The short control prompt contains 1746 fresh tokens. Defaults bracket the sweep with four total observations; each other short control has two. Medians below preserve matching per-repetition output counts.

| Configuration | TTFT, ms | Decode, tokens/s | Result |
| --- | ---: | ---: | --- |
| Pooled production defaults | 1846.002 | 50.295 | Reference |
| Batch2048 / ubatch1024 | 2634.685 | 50.398 | Slower prompt ingestion |
| Batch1024 / ubatch512 | 2703.878 | 50.310 | Slower prompt ingestion |
| Threads16 / batch threads16 | 1845.346 | 50.664 | No useful measured ingestion gain |
| Threads8 / batch threads8 | 1846.012 | 50.603 | No useful measured ingestion gain |
| FA off and ubatch128 | 3499.278 | 47.390 | Combined feasible control; slower |
| Q8_0 attention K/V | 1855.292 | 46.534 | Lower precision, slower decode |
| GDN one column/warp | 1987.399 | 49.540 | Retain existing four-column path |
| GP100 state/fusion disabled | 1976.978 | 47.296 | Retain existing state/fusion path |

At 34918 prompt tokens, the existing pre-Volta GEMM attention path produced first text in 44.312 seconds versus 52.108 seconds with upstream FA dispatch. This is one observation per setting; the large replies differ in length/text, so their output timing is not an exact-output pair. The forced 512-token completion does match completely and shows no meaningful decode benefit from changing attention dispatch in this small control.

The FA-off control also lowers microbatch size to bound scratch demand, so its cost cannot be attributed to FA alone. Q8 reduced sampled peak primary allocation by 1536 MiB in the short controls, but changes cache precision and slowed decode; it is not a proposed default. All completed short controls preserved their reference output strings/counts, which is not broad quality qualification for a precision change.

With `--n-gpu-layers 32`, this revision places one initial recurrent block on CPU and retains the output head on GPU. The original server warned about a CPU/CUDA fused-GDN placement mismatch and then encountered illegal memory access. Its stream never completed, so no performance sample is reported. The exact failing kernel/root cause is not isolated by this control. The final candidate retains all-GPU placement and the original batch, F16 cache, attention and recurrent settings. [Full control analysis](CONFIGURATION_RESULTS.md), [raw outcomes](results/completed/20261213T215403Z-configuration-controls/results/control-results.json).

## 10. Observed resources

These figures describe the completed, pre-correction 100 ms core session, not the final selected configuration or maximum-capacity workload. Resource sampling was approximately every 0.5 seconds and can miss brief peaks. CPU consumption is process user-plus-system CPU time divided by wall time; one core means one fully occupied CPU core.

| Observation | Original core legs | 100 ms candidate core legs |
| --- | ---: | ---: |
| Sampled peak primary VRAM | 12353 MiB | 12327 MiB |
| Mean process CPU | About 1.005 cores | About 1.003 cores |
| Maximum sampled process CPU | 1.124 cores | 1.130 cores |
| Maximum sampled steady RSS | 1452.5 MiB | 1453.5 MiB |
| Process high-water RSS, including load | About 6911 MiB | About 6911 MiB |
| Graphics / memory clocks during requests | Approximately 1328 / 715 MHz | 1328 / 715 MHz |
| Observed load-to-ready time | 5.522–5.524 s | 5.589–5.629 s |

GPU utilization was high while requests were active. The lower average power seen with very small chunks is not an energy-efficiency win: the workload took substantially longer. The small VRAM difference is an observation of allocation/workload behavior, not a separate memory optimization claim. The host's other services remained operational; these CPU/RAM numbers describe the primary test process rather than total host activity. [Raw resource distributions](results/completed/20261213T205543Z-sched100-core-04/resources-summary.json).

The selected combined session also remained near one active process CPU core, with sampled peak primary VRAM of 12353 MiB for the reference and 12327 MiB for the candidate. Steady RSS stayed near 1452 MiB. Candidate graphics clocks were 1328 MHz throughout its sampled workload. These measurements preserve the context allocation and do not establish total-system energy savings. [Combined resource distributions](results/completed/20261213T215015Z-combined-core/resources-summary.json).

## 11. Service recovery and preserved state

Completed benchmark leases restored the original deployed executable/configuration and passed identity/protected-process checks plus a self-contained two-turn streamed native conversation. A later cancelled qualification required manual recovery after a supervision failure; it is explicitly separated below. The check recalled `copper lantern` and returned that phrase with the arithmetic answer `42`. These were real inference requests, not health-endpoint checks. They did not write to the canonical Runtime history. [Kernel recovery](results/completed/20261213T204202Z-kernel-01/recovery.json), [core recovery](results/completed/20261213T205543Z-sched100-core-04/recovery.json), [functional receipt](results/completed/20261213T205543Z-sched100-core-04/functional-check.json).

**Service restoration does not mean identical warmed native caches were restored.** The first PRO lease durably preserved complete opaque native snapshots of the original 16868-token and 11859-token slots, with fsync, sizes and hashes. They remain private. The guard did not blindly replay those images into a later live server: the existing native restore API can defer work while a slot processes a request, and cancellation/admission is not an atomic restore transaction. Newer live work must take precedence. The subsequent smoke check leaves its own native test cache; existing Runtime/native-instance recovery remains responsible for reseeding canonical conversational state. Canonical histories and historical archives were not rewritten. [Snapshot fingerprints and restoration scope](results/completed/20261213T204202Z-kernel-01/session-receipt.json).

The partial core03 attempt is preserved separately. Its baseline completed, but a temporary bind probe rejected TCP TIME_WAIT before the candidate could start. The harness was corrected to use address reuse; core04 then completed both variants. Core03 supplies baseline and recovery evidence only and is never counted as a successful comparison. [Partial attempt](results/partial/20261213T205143Z-sched100-core-03/evidence-manifest.json).

### Queued-cancellation incident: manual recovery, not a pass

The state/capacity unit launched at 16:58:34 EST on December 13 was cancelled at 17:01:59 while queued for the shared lease. Systemd tracked the outer workload wrapper as the main process. Cancelling it did not stop the guard child; that child later acquired the lease and stopped the primary at 17:02:08. The post-stop recovery process could not acquire the lock still held by the guard. At 17:02:59 it failed, after which systemd killed the remaining guard and private benchmark processes. The primary remained inactive.

Root then invoked the existing manual recovery path. Recovery verified at 17:04:25 EST, with original primary PID 4113131, unchanged configuration/executable/library identity, unchanged protected processes, a passed native two-turn check and no recovery errors. The qualification has no successful completion receipt or benchmark exit status. It is packaged as **partial, manually recovered after supervision failure**, never as a successful automatic-recovery or state/capacity test.

The launcher now makes the Python guard systemd's direct main process and moves the workload wrapper inside the owned child group. Two later live checks passed: SIGKILL of the guard automatically invoked `ExecStopPost`, which restored and conversationally verified the original primary; cancellation while waiting for the shared lock left the original active PID unchanged and created no session state after lock release. The SIGKILL unit's `Result=signal` is expected for the injected fault, while its recovery process exited 0. These checks qualify the corrected paths without erasing the original manual-recovery incident. [Correction and live proof details](SUPERVISION_INCIDENT_20261213.md), [supervision evidence](results/supervision/index.json). This failure belongs to benchmark supervision and is separate from the original binary's partial-placement CUDA failure. [Incident account](results/partial/20261213T215834Z-state-capacity-qualification/INCIDENT.md), [journal](results/partial/20261213T215834Z-state-capacity-qualification/incident-journal.txt), [explicit recovery classification](results/partial/20261213T215834Z-state-capacity-qualification/evidence-manifest.json).

### Final independent restoration audit

At 17:29:01 EST on December 13, the final read-only audit acquired the shared lock and verified original primary PID 1253 was active/running. The production command, selected environment, configuration hashes, executable hash and mapped engine-library hashes exactly matched the first captured production state. The audit found no protected-process errors, no unverified sessions and no active owned experiment units. It binds the last successful two-turn functional receipt; it did not stop a service or issue a new inference request. [Sealed final host audit](results/supplemental/final-host-audit-20261213/final-host-audit-20261213.json), [audit implementation](final_host_audit.py).

All PRO GPU sessions are terminal. The original service is restored, protected RCS/audio/secondary services retain their process identities, and no experimental binary or configuration was installed into production. The warmed-native-cache limitation above remains explicit; operational restoration is not a claim of byte-identical live slot contents.

## 12. Final native functional qualification

Session `20261213T221426Z-state-capacity-final` compared original production with the rebuilt `73d1432` candidate using the unchanged shared qualification, followed by a separately captured reversed-slot-role addon. Both variants produced all 18 expected rows and completed normally; original-service restoration and the native two-turn SSE check passed. This is one run per variant, baseline then candidate, and does not replace the repeated `67becc5` performance experiment. [Detailed qualification report](QUALIFICATION_RESULTS.md), [analysis JSON](results/completed/20261213T221426Z-state-capacity-final/qualification-summary.json).

| Native qualification | Observed result | Scope |
| --- | --- | --- |
| Full native slot save/restore | 41-token snapshot restored; identical follow-up text, 41 cached and 32 fresh tokens in both variants | Actual API round trip; opaque state excluded from publication |
| Explicit pause/resume | Foreground completed while paused; resumed background text equals unpaused reference | Background scheduling cost remains visible |
| Near-capacity inference | 64011 fresh prompt tokens plus 32 generated tokens succeeded; all 32 output IDs and text match | One near-capacity slot, not two simultaneously full slots |
| Oversized rejection/recovery | 65540-token request rejected with HTTP 400; subsequent inference passed | Configured slot capacity remains 65536 |
| Reversed slot roles | Background slot 0, foreground slot 1; both streams completed, foreground returned `42` and finished first | Public synthetic addon excluded from common timing ranking |
| Native template/tokenization | All four complete rendered byte strings and token-ID arrays match | Append-tools on/off, object/string tool arguments; original versus candidate native endpoints |
| Native bundle identity | Live backend revision equals manifest revision; all nine feature-map keys match original | Metadata compatibility verified; no live Runtime deployment or auxiliary transfer claimed |

Near-capacity native prompt time was 91.438240 seconds for the original and 91.665388 seconds for the candidate, with 32 prompt batches each. This is a capacity success and no ingestion speedup claim. Sampled primary VRAM peaked at 12353 MiB for both, process RSS near 1476 MiB, and CPU usage near one active core. The one-run figures are preserved without overstating precision. [Resource evidence](results/completed/20261213T221426Z-state-capacity-final/resources-summary.json).

Ten of eleven generated-output pairs match exactly. The reversed compaction differs only by `back`, producing 25 rather than 24 output tokens; every finish reason and fresh/cache prompt count matches. All four template comparisons cover full bytes and arrays, not only prefixes or hashes. Their native checker records `cpu_reference=null`, so this report does not claim an unperformed CPU-to-native rendering comparison.

The final candidate's live backend revision is `1b474faeb5810a7f5ee082b49bf802c7b4a94452357735c2095b8b7dfd9e4145`, matching the native manifest. Its native feature map exactly matches the original, resolving the optional-feature compatibility issue introduced in the measured implementation. The manifest identifies actual artifacts and build receipts without claiming every helper was freshly recompiled. [Identity receipt](results/completed/20261213T221426Z-state-capacity-final/results/00-candidate-qualify/native-build-identity.json). A later read-only compatibility audit also verified every remaining static property, default generation settings, initial slot equality and both 65536-token slot configurations. Only the declared scheduler/private-path settings and source/process-local identifiers differ. This is captured as a [separately sealed supplement](results/supplemental/20261213T221426Z-state-capacity-final-runtime-properties/runtime-property-compatibility.json), preserving the earlier package unchanged.

Native snapshot success does not complete every component-level state requirement. The earlier `20261213T221815Z-state-components` attempt failed original-baseline rollback before candidate execution and remains preserved. The final six-case comparison reproduced the same first rollback assertion failure in both variants, while save/load and fragmented-state checks passed. This shared unresolved checkpoint discrepancy, and the later native stages that were not reached, remain an integration blocker. [Component diagnosis](STATE_COMPONENT_RESULTS.md).

## 13. Final-build performance confirmation

Both supplemental final-build sessions completed on the actual primary P100 and restored the original service with verified native conversation: `20261213T222117Z-final-core-confirmation` used one AB block and three core repetitions per arm; `20261213T222248Z-final-large-confirmation` used one AB block and one large/forced-decode observation per arm. They used the unchanged shared corpus and methodology. Their executable/library identities are recorded separately from the earlier six-observation `67becc5` ABBA comparison, which remains the principal estimate. [Full final-build analysis and artifact identities](FINAL_BUILD_CONFIRMATION.md).

| Final `73d1432` confirmation | Original production | Final candidate | Observed change |
| --- | ---: | ---: | ---: |
| Core interruption TTFT, median of 3 | 2199.632 ms | 619.739 ms | −71.825% |
| Core background completion, median of 3 | 5481.830 ms | 7523.743 ms | +37.249% |
| Short-conversation decode, median of 3 | 51.844957 tokens/s | 52.346843 tokens/s | +0.968% |
| Forced 512-token decode, one observation | 52.000164 tokens/s | 52.643594 tokens/s | +1.237% |
| Forced 512-token completion total | 10017.990 ms | 9897.936 ms | −1.198% |
| 34918-token prompt TTFT, one observation | 44345.162 ms | 44381.278 ms | +0.081% |
| Decode of that prompt's identical 28-token answer | 44.628025 tokens/s | 44.437495 tokens/s | −0.427% |

The final-core checker matched all 27 requests without missing/duplicate rows, input-hash, fresh/cache-count or finish differences. Twenty-six texts are exact. The first compaction again adds `back` and one output token; the strictly equal-output compaction pairs still show a 36.584% background-time increase. Ordinary TTFT remains mixed: short TTFT increased 0.893 ms and foreground prefill increased 8.019 ms. The final large comparison has two exact output pairs, including all 512 actual token IDs in the forced completion. The large chat response has no reported generation-ID array, so its text equality is not relabeled as token-ID equality.

The final candidate executable SHA256 is `754b0ad5772e5eca3a482f22ff135506fc2d1894b06028e8d55483da21325564`; the original remains `df6e4cf169a64f13b5bcc3ef5f61d379182d6382bfa5220418a8e3debf80cd82`. Each process mapped its own recorded bundle libraries, and the final native manifest revision matched `/props`. These one-order confirmation samples support the observed modest decode gain and foreground/background tradeoff. They are not pooled into the earlier ABBA distributions and do not establish universal ingestion or throughput improvement. [Final core package](results/completed/20261213T222117Z-final-core-confirmation/evidence-manifest.json), [final large package](results/completed/20261213T222248Z-final-large-confirmation/evidence-manifest.json).

## 14. Qualification boundary and final decision

The controlled experiment is complete. The results support an independently reviewable opt-in implementation: the BF16 specialization has verified exact arithmetic on the tested vectors, modest measured decode gains, and the selected scheduler substantially reduces foreground waiting with a documented background-completion cost. The candidate is **not fully qualified for production integration**. The unresolved shared native rollback assertion and the coverage it blocks must remain visible; matching an inherited failure does not turn that requirement into a pass. No merge or deployment into production is part of this result.

### Shared native rollback discrepancy

The final component session `20261213T222435Z-state-components-final` ran all six planned processes. Each records full 33/33 layer offload to the primary P100 and the intended mapped CUDA library. It used the same unchanged test executable/source and equivalent command arguments for the original and candidate library variants. The final summary is `complete=true`, `ok=false`; the suite correctly returned exit 1 and automatic service recovery passed.

| Component | Original libraries | Candidate libraries | What is established |
| --- | --- | --- | --- |
| Recurrent rollback | Failed | Failed | Same first full-checkpoint logit assertion at position 6, vocabulary index 0; unresolved |
| Save/load | Passed | Passed | File restore, sequence-removal isolation and host/device migration at production total allocation with a short populated prefix |
| Fragmented restore | Passed | Passed | Original three-sequence, c256 fixture restored sequence 1 and completed subsequent decode; no reference-logit comparison |

The rollback fixture decodes nine tokens, removes the final three, saves the resulting pending recurrent rollback state, restores into a fresh context and replays one token at a time. With the unchanged `1e-5` tolerance, the original reported `4.10915 != 3.6606`, and the candidate `6.46595 != 5.9549`, at the first failing vocabulary element. This is a shared failure at the same assertion, not numerical equality or a root-cause diagnosis. The executable exits there, so later partial-only restoration, restoration into a dirty context, multi-sequence split replay and sequence-1 independence remain unqualified in both arms.

The corrected reporting harness enabled the INFO verbosity needed to observe full offload, retained strict placement/library checks, continued only recognized native comparison assertions in fresh processes, and still failed the final suite. No tolerance, engine behavior, native test source or model data was changed to manufacture a pass. The original baseline-only failed attempt remains preserved separately. The final comparison is catalogued under unsuccessful qualification with `execution_complete=true` and `acceptance_passed=false`, not as a successful benchmark. [Full diagnosis](STATE_COMPONENT_RESULTS.md), [final component outcomes](results/partial/20261213T222435Z-state-components-final/results/summary.json), [earlier failed attempt](results/partial/20261213T221815Z-state-components/evidence-manifest.json).

### Private replay and semantic-review boundary

The actual-input replay completed three exact historical ordered-message arrays, including their retained foundation, without truncation or synthetic padding. Prompt counts were 9937, 15097 and 20398; each original/candidate pair produced identical complete bytes with 61, 52 and 79 output tokens, respectively. Reconstructed full-request hashes, prompt/output counts and stop reasons match, and every response stopped below the 1024-token limit. Two pairs parse as JSON objects; the full fixture produces identical non-JSON text in both variants. Empty OAI generation-ID arrays do not supply token-ID evidence. [Public replay findings](PRIVATE_REPLAY_RESULTS.md).

The historical HTTP tools/response-schema/sampling envelope was unavailable, so replay used a recorded greedy envelope. The shared non-JSON observation cannot establish compliance with an unknown historical schema. Automatic approval review rejected the proposed raw private-content read into the tool transcript. No bypass was attempted; the permitted local review used deterministic byte/hash/usage/finish and payload-free structure checks. Independent contextual semantic review is explicitly incomplete: task fulfillment, grounding, factual accuracy, attribution and continuity were not assessed. Exact preservation of the three tested outputs is supported; baseline quality and broader semantic equivalence are not certified. [Approved structural-review receipt](results/completed/20261213T221949Z-private-replay/public-structural-review.json).

Only the public summary, filtered method/recovery metadata and approved review receipt are published for this session. Raw private inputs, generations, server logs, state images and private review notes remain outside the repository. These inputs are excluded from shared cross-experiment timing rankings.

### Final acceptance record

| Acceptance area | Observed result | Retained limit |
| --- | --- | --- |
| Exact model / source / independent build | Model, committed engine tree, actual artifacts and native manifest/properties verified | Initial isolated build was fresh; no claim that every final helper was freshly rebuilt |
| BF16 arithmetic and decode | Bitwise component agreement; isolated OFF/ON, repeated combined and final-build measurements completed | Workload-specific gains; no universal speedup claim |
| Corrected scheduler | 1000 ms selected and confirmed in repeated and final-build comparisons | Foreground gain trades against slower background completion; no hard latency bound |
| Native full-slot state and pause/resume | Tested snapshot replay and explicit pause/resume passed in both variants | Does not erase the lower-level rollback failure |
| Native state components | Save/load and fragmented restore passed; rollback failed in both | Later partial/dirty/multi-sequence rollback stages not reached; overall component qualification incomplete |
| Foreground priority / complete streaming | Original and reversed slot orientations passed with completed streams | Native roles, not an exercised live Runtime logical-slot flip |
| Production context capacity | 64011-token prompt plus 32 outputs succeeded; oversized rejection and recovery passed | Two simultaneously full slots were not tested |
| Tokenizer / production template | Existing resident-prompt tests and four complete original/candidate native byte/token comparisons passed | Native template receipts have no CPU reference; broader structures remain outside the fixture |
| Vision and model architecture | Original recurrent/attention architecture and vision-projector configuration retained | No image-comprehension, audio or full media-inference qualification |
| Configuration controls | 12 of 13 original settings completed; partial placement failed explicitly | Original placement/cache/foreground batch settings retained |
| Private actual inputs | Three complete output-byte matches under equivalent reconstructed requests | Manual contextual semantic review incomplete; historical schema/tools envelope missing |
| Resources | Core, large, configuration-control and near-capacity evidence retained | Resource sampling may miss peaks; no total-system energy-savings claim |
| Automatic recovery | Original queued failure preserved/manual recovery; corrected live SIGKILL and queued-cancellation tests passed | Demonstrates tested failure paths, not every hardware/filesystem failure |
| Runtime integration metadata | Final native manifest/revision and nine-key feature-map parity verified | Live Runtime routing/publication, logical adoption and auxiliary transfer were not exercised |
| Final production restoration | Independent locked audit passed; original active service identity and protected processes match | Identical warmed production slot contents were not automatically restored |

The independent branch contains the implementation, build/benchmark/recovery tools, raw public evidence and these limits. No production binary, configuration or historical archive was overwritten. A future production-readiness decision requires resolving the shared checkpoint discrepancy and any relevant untested Runtime/media/semantic requirements; this report makes no claim that those requirements have already passed.

## 15. Reproduction and deliverables

From this independent source tree on rescue2, `pro/build.sh` recreates the complete private server and tools with the recorded CUDA 12.9/sm60 configuration. Compile parallelism defaults to four jobs and is bounded to eight. The script writes executable/shared-library/source/configuration fingerprints through `pro/capture_build.py`. Use the host's existing workload wrapper for substantial work:

```bash
nice -n 15 ionice -c 3 /usr/local/bin/andrew-workload bash pro/build.sh
```

Actual GPU work must use the supervised launcher, for example:

```bash
python3 pro/run_session.py --label selected-core --timeout 1200 -- \
  --mode core --blocks 2 --reps 3 --slice-ms 1000 --bf16-head
```

The 1000 ms setting is the selected experimental policy, with its measured foreground/background tradeoff retained. It is not approved for production deployment. The launcher temporarily interrupts only the primary service under the common lease and restores/verifies it before release. Do not run the private GPU harness outside that guard. Source, build scripts, benchmark tools, architecture/kernel/scheduling documents, raw public evidence, known limits and the readiness decision are prepared on the independent branch; no production merge or deployment is performed.

The completed-evidence collector can be rerun idempotently on recovered sessions. It refuses changed packaged bytes and refuses active/unrecovered sessions. Private replay contributes only explicitly validated hash/count/JSON-status metadata and method information. The original detailed private records remain on rescue2 for the owner; publishing a result does not require publishing private conversational inputs or opaque cognitive state.
