# PRO experiment continuity — 2026-12-13

## Scope and baseline

Independent branch `experiment/qwen35-9b-pro-20261213`, source baseline
`e9fcc42115953704eefab56485ca46c520660604` from the user's p100-llama-cpp
repository. The owner's amendment authorizes controlled temporary interruptions
of the primary service for hardware benchmarking. Permanent deployment and
production binary/configuration changes remain outside this assignment. All GPU
work has ended and the original primary service is active. This experiment does
not establish production readiness: low-level rollback qualification failed for
both bundles, and private semantic acceptance remains blocked/incomplete.

Both independent experiments use the shared host lock
`/run/lock/andrew-qwen35-9b-p100-0400.lock` and frozen common methodology
SHA-256 `5dffbac97f3cb17f3d8bb1fc4092d7b0a6dabec906f64a5d6ab22a648bd36742`.
The shared corpus SHA-256 is
`0c296399a238c2ef778d55ddcf08ed134f07749deec7752ac7b3b3e5028c0a4b`.
Implementation work remains independent; private production replay is excluded
from cross-experiment ranking.

Workspace:

```text
/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/workspaces/qwen35-9b-pro-20261213
```

Primary GPU UUID: `GPU-84d9e89a-352f-b30b-a38e-b82ba39c74ab`.
Secondary GPU services, speech recognition, and RCS are protected. Actual GPU
sessions use `pro/run_session.py`, systemd supervision, the shared lock, and an
independent recovery guard.

## Implemented and selected; not deployed

1. Opt-in GP100 exact-shape BF16 output-head specialization:
   `GGML_CUDA_GP100_BF16_HEAD=1`. Original weights, FP32 arithmetic, reduction
   order, vocabulary, and fallback paths are retained.
2. Opt-in adaptive background prefill target:
   `LLAMA_ARG_COGNITIVE_PREFILL_SLICE_MS=1000`, with the existing
   `LLAMA_ARG_COGNITIVE_SCHEDULER=1`. Completed-device timing and cooperative
   queue yield apply to eligible maintenance text. Text wrapped by the loaded
   vision frontend is eligible; actual media is excluded. Terminal prompt tails
   do not update the cost estimate. Disabled mode preserves the original policy.
3. Reproducible private builds, original-binary A/B measurements, resource and
   mapped-library fingerprints, restoration checks, and a native build manifest.

**The selected balanced target is 1,000 ms.** The 100 ms target was measured and
rejected because background completion increased to roughly 4.44 times the
baseline. The 500 ms setting remains an explicit lower-latency alternative with
a higher background cost. These settings are batch-time targets, not latency
guarantees.

The earlier corrected scheduler sweep on `67becc5` measured median foreground
interruption TTFT 2.203728 s to 0.508017 s and background completion 5.471481 s
to 7.823578 s at 1,000 ms. Its combined ABBA run measured 2.202953 s to
0.621585 s foreground waiting and 5.488927 s to 7.501895 s background completion.

The separate actual final `73d1432` core confirmation used one A/B block with
three observations per case/arm. It measured 2.199632 s to 0.619739 s foreground
interruption TTFT (-71.825%), with background completion 5.481830 s to
7.523743 s (+37.249%). Short decode increased 0.968%; ordinary TTFT changes
were small and mixed. Final large confirmation used one observation per
workload/arm: forced 512-token decode increased 1.237%, while 34,918-token
prompt TTFT was 0.081% higher. These small final-build confirmations remain
separate from the earlier ABBA estimates; see `FINAL_BUILD_CONFIRMATION.md`.

## Source and native integration identity

The principal corrected scheduler, BF16-isolation, and combined-core performance
runs measured `67becc5183402f8465ca5b5b0dfa8726f73a401d`.

The final engine commit is
`73d14323540f425d84cc4fecbc9673212c985a79`, rebuilt successfully with CUDA 12.9,
GCC 11, and architecture 60. It removes the optional
`bounded_background_prefill` advertisement from the shared feature map, while
retaining the explicit `background_prefill_slice_ms` configuration field.
The deployed broker checks primary feature parity when an auxiliary backend is
configured; this metadata correction preserves that contract. Inference
arithmetic and scheduling are unchanged. Earlier measurements retain their
actual `67becc5` build identity.

The private native manifest was generated with SHA-256
`cc2c94c251f26cd9d7fc12abccac8d224a43bdb19a86b37e21050b46e65ded6f`.
It binds the final context source hash
`1b474faeb5810a7f5ee082b49bf802c7b4a94452357735c2095b8b7dfd9e4145`
and actual native artifact hashes. `benchmark.py` now saves and checks the
running private candidate's `inference_backend_revision` against that manifest.
The final private qualification observed matching revisions and all nine native
features, unchanged model/template/default settings, and matching two-slot
configuration. The production broker and its configured manifest are unchanged;
no active broker routing/publication test is claimed.

The generator accepts later harness/documentation/results build commits when
their complete `llama.cpp` tree matches qualified `73d1432`. It records the
actual built commit separately from the qualified engine commit. After a
successful canonical private build, `pro/build.sh` now invokes the generator
after `capture_build.py`; alternate private build directories retain their
separate build receipts and skip this manifest hook.

## Evidence completed

| Evidence | Observed result and scope |
| --- | --- |
| Exact model audit | 8,953,803,264 elements; 24 recurrent and eight attention blocks; 6,828,993,824-byte GGUF, SHA-256 `d33db5e583b9c9251402e876443791bc979f12af934bfb0630eadfb456279f84`. |
| Resident prompt helper | 25 exact append, five invalid, and seven checkpoint-boundary cases passed without GPU. This preserves an existing feature. |
| Focused scheduler tests | Policy arithmetic and actual multimodal text-wrapper tests passed without GPU; actual-model measurements remain separate evidence. |
| P100 kernel session `20261213T204202Z-kernel-01` | All 1,489,920 logits bitwise equal and finite. Mean projection latency 4.487685 ms to 4.280357 ms across 126 alternating observations per arm: 4.620% component latency reduction. |
| Rejected 100 ms core, `20261213T205543Z-sched100-core-04` | Six observations per case/arm; median foreground interruption 2.193 s to 0.284 s, background 5.482 s to 24.333 s. 52/54 texts exact; two compactions added "back" with the same meaning. |
| Corrected target sweep, `20261213T214619Z-scheduler-tail-controls` | Three observations per candidate target and six bracketing baseline observations. Selected 1,000 ms; documented 500 ms alternative and background costs. |
| BF16 isolation, `20261213T214700Z-bf16-isolation-large` | Same candidate binary/libraries, head OFF/ON, scheduler slice disabled. Two observations per arm: forced 512-token decode median 51.780361 to 52.636885 tokens/s, +1.654%. All four output pairs exact; both forced-length token-ID sequences exact. |
| Combined core, `20261213T215015Z-combined-core` | Original production versus both optimizations, six observations per case/arm. 53/54 texts exact; one compaction added "back" with the same meaning. |
| Original configuration controls, `20261213T215403Z-configuration-controls` | Session completed with exit zero and verified production restoration. Detailed configuration comparisons remain in the report/evidence package. |
| Corrected supervisor fault probes | Live SIGKILL session `20261213T221032Z-supervisor-sigkill` restored production automatically and passed the native two-turn check. The queued-cancellation probe passed. These are recovery evidence, not performance observations. |
| Final native qualification, `20261213T221426Z-state-capacity-final` | Both arms completed 18 rows with all six explicit acceptance checks true; targeted native state/pause/capacity/reversed-slot checks and all four rendered-template/token-ID cases passed. Near-64k qualification retained the original full context/vision configuration. |
| Final core, `20261213T222117Z-final-core-confirmation` | Actual final binary; one A/B block, three observations/case/arm, 27 matched requests. 26 texts exact; first compaction adds "back" and one token. All hashes/counts/finishes otherwise match. |
| Final large, `20261213T222248Z-final-large-confirmation` | Actual final binary; one observation/workload/arm. Both paired outputs exact and the forced 512-token ID arrays identical. Large-prompt ingestion did not improve. |
| Private replay, `20261213T221949Z-private-replay` | Execution and recovery completed; original/candidate output bytes matched for all three private inputs. Structural review passed. Manual semantic review remains blocked/incomplete. |
| Final components, `20261213T222435Z-state-components-final` | Six GPU cases executed, all with 33/33 layers offloaded. Original/candidate save-load and fragmented-context cases passed; both rollback cases failed. Exit 1 preserves that failed qualification. Later partial/dirty/multi-sequence rollback stages were not reached. |

The earlier `20261213T205143Z-sched100-core-03` ran only the original binary;
the candidate was blocked by a harness TIME_WAIT check. It supplies no candidate
comparison. That check was corrected before Core04.

## Recovery incident and preserved native state

Cancelling queued session `20261213T215834Z-state-capacity-qualification`
exposed a supervisor defect and left the primary service inactive until manual
recovery. The original service and a two-turn native conversation were then
verified. That incident remains recorded as partial/manual recovery. The
launcher/guard were corrected, and the later live SIGKILL and queued-cancellation
probes passed. Do not convert the original incident into a successful automatic
recovery result.

Completed benchmark sessions listed above have their individual original-service
restoration and conversational receipts. The final native qualification, core/large confirmations, and private replay
also completed and recovered. The last component session intentionally exited
1 for its failed rollback checks, while automatic service restoration and the
native conversation check passed with no recovery errors. Its recorded restored
primary service is active/running, PID 1253. Root's final check found no active
owned benchmark units; all GPU work has ended.

The first PRO lease durably preserved complete opaque original slots containing
16,868 and 11,859 tokens under
`sessions/20261213T204202Z-kernel-01/opaque-snapshots/`, with fsync, sizes,
and hashes. They remain private and unchanged. Recovery does not blindly
restore those images over newer Runtime work: the native restore API can defer
an operation across a cancellation race. Canonical archives and histories are
untouched. Service, executable/configuration identity, and actual conversational
function are restored; exact pre-stop warmed native-cache restoration is not
claimed. Each new lease snapshots the actual entry state.

## Final acceptance boundary and handoff

Targeted native HTTP state, pause/resume, reversed-slot priority, capacity
rejection/recovery, near-64k, native template/tokenizer, and final property
checks passed. The lower-level component suite has an unresolved rollback
failure in both original and candidate bundles. Its later partial rollback,
dirty-state, and multi-sequence stages were not reached. Passing the narrower
server workflows does not close those missing component checks.

Private replay output bytes match in all three comparisons and the structural
review passed, but manual semantic review remains blocked/incomplete. Byte
equality and JSON structure do not establish factual, autobiographical, or
conversational correctness. Private inputs, outputs, and opaque states remain
outside the shareable evidence; this replay is excluded from cross-experiment
ranking.

No production-readiness claim is made. The final source/evidence audit and
independent review passed. Implementation, harness, documentation and public
evidence were committed and pushed as `8c05e434ea5d208e8b4fbf2223c9f0ec6978f1f5`;
the remote branch hash was independently verified. This closure update records
that completed delivery. See `DELIVERY_RECEIPT.json`. No merge or deployment
was performed or authorized.

Use `EXPERIMENT_PROGRESS_20261213.md` as the session ledger,
`FINAL_BUILD_CONFIRMATION.md` for actual final-build performance, and the
dedicated scheduler, Runtime-contract, component, native-manifest, and supervision
documents for the evidence and its limits.
