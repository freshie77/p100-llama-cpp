# Active PRO continuation — 2026-12-13

This checkpoint updates `EXPERIMENT_STATE.md` and the earlier pending-build
notes. The selected candidate combines the BF16 head with a **1,000 ms**
background prefill target. All GPU work has ended and the original primary
service is active. Targeted final native qualification and performance
confirmations passed their recorded checks. Both bundles still fail low-level
rollback qualification, and private semantic acceptance remains blocked/incomplete.
No production-readiness claim is made.

## Build and integration checkpoint

Measured performance engine:
`67becc5183402f8465ca5b5b0dfa8726f73a401d`.

Final engine:
`73d14323540f425d84cc4fecbc9673212c985a79`, rebuilt with CUDA 12.9/GCC 11/sm60.
It removes only the optional scheduler feature-map advertisement that would
otherwise impose a new primary/auxiliary parity requirement on the deployed
broker. The `background_prefill_slice_ms` configuration field remains.
Inference arithmetic and scheduling behavior are unchanged. Performance runs
retain their measured `67becc5` identity; final-build qualification is separate.

The private native manifest was generated with SHA-256
`cc2c94c251f26cd9d7fc12abccac8d224a43bdb19a86b37e21050b46e65ded6f`.
Its server-context hash is
`1b474faeb5810a7f5ee082b49bf802c7b4a94452357735c2095b8b7dfd9e4145`.
`benchmark.py` snapshots this manifest, saves the candidate's live
`inference_backend_revision`, and fails the session if the values disagree.

`pro/build.sh` now creates the native manifest after the ordinary build receipt
for the canonical private build directory. Alternate private build directories
skip this hook. The generator accepts a later harness/docs/results build commit
only when its complete engine tree equals qualified `73d1432`, and records the
actual build commit separately. No rebuild was performed while updating these
notes and this hook.

Engine changes/tests, the final harness, documentation, and public evidence
were committed and pushed on the independent branch. Payload commit
`8c05e434ea5d208e8b4fbf2223c9f0ec6978f1f5` was independently verified on the
remote. This closure update records delivery in `DELIVERY_RECEIPT.json`.
No production deployment or merge has occurred.

## Completed measurements

At 16:45 ET, root resumed after an interrupted status turn. The earlier rebuild
had completed, the original primary service was active, and the four secondary
GPU process identities were unchanged. No benchmark was left running during
that status gap.

| Session | Completed observation |
| --- | --- |
| `20261213T204202Z-kernel-01` | 1,489,920 bitwise-equal logits; 4.620% lower exact BF16 projection latency. Component scope. |
| `20261213T205143Z-sched100-core-03` | Original-binary observations only; candidate launch failed on the harness TIME_WAIT check. No A/B result. |
| `20261213T205543Z-sched100-core-04` | Original versus 100 ms scheduler, ABBA, six observations/case/arm. Foreground interruption median 2.193 s to 0.284 s; background 5.482 s to 24.333 s. Rejected 100 ms as balanced policy. 52/54 exact text pairs; two compactions added "back" without changing meaning. |
| `20261213T210137Z-scheduler-target-controls` | Initial 1,000/500/250 ms sweep exposed terminal-tail pollution of the completed-cost estimate. |
| `20261213T214619Z-scheduler-tail-controls` | Corrected estimator sweep: original foreground/background medians 2.203728/5.471481 s; 1,000 ms 0.508017/7.823578 s; 500 ms 0.307112/8.772051 s; 250 ms 0.329117/14.807081 s. Three observations per candidate, six baseline observations. |
| `20261213T214700Z-bf16-isolation-large` | Same candidate binary/libraries with head OFF/ON, slice zero, ABBA. Forced 512-token decode median 51.780361 to 52.636885 tokens/s (+1.654%); two observations per arm. All four output pairs exact; both forced-length token-ID pairs exact. Large-prompt TTFT did not improve. |
| `20261213T215015Z-combined-core` | Original production versus 1,000 ms plus BF16, ABBA, six observations/case/arm. Foreground interruption 2.202953 to 0.621585 s (-71.78%); background 5.488927 to 7.501895 s (+36.67%). 53/54 exact texts, with one equivalent compaction adding "back". |
| `20261213T215403Z-configuration-controls` | Original configuration control matrix completed with benchmark exit zero and verified production restoration. |
| `20261213T221426Z-state-capacity-final` | Actual final engine: 18 qualification rows per arm, all six explicit acceptance checks true, all four native rendered-template/token-ID cases exact, matching nine-feature/property contract, and verified restoration. |
| `20261213T222117Z-final-core-confirmation` | Final `73d1432`, single A/B, three observations/case/arm. Foreground interruption 2.199632 to 0.619739 s (-71.825%); background 5.481830 to 7.523743 s (+37.249%). 26/27 exact texts; one compaction adds "back" and one token. |
| `20261213T222248Z-final-large-confirmation` | Final `73d1432`, one observation/workload/arm. Forced 512-token decode +1.237%, all 512 IDs exact. Large 34,918-token TTFT +0.081%; its 28-token decode -0.427%. Both outputs exact and recovery verified. |
| `20261213T221949Z-private-replay` | Execution/recovery complete; byte parity 3/3 and structural review passed. Manual semantic review is blocked/incomplete; inputs and outputs remain private. |
| `20261213T222435Z-state-components-final` | Six full-offload GPU cases: both save-load and both fragmented-context cases passed; both rollback cases failed. All 33/33 layers offloaded. Exit 1 preserves failed qualification; automatic recovery verified with no errors. |

The earlier `67becc5` ABBA estimates and the smaller actual final-build A/B
confirmations are reported separately in `FINAL_BUILD_CONFIRMATION.md` and the
earlier analysis documents. They are not pooled into a new sample count.

The 1,000 ms setting is selected because it gives the best measured maintenance
efficiency among corrected candidates while substantially reducing foreground
waiting. The 500 ms setting is a documented lower-latency alternative with
greater background cost. Neither is a hard deadline. The combined-core figures
are the integrated candidate result; the isolated scheduler sweep has a
different foreground prelude and timing alignment. Ordinary foreground TTFT
changes were small and mixed.

Completed benchmark sessions above have their own successful restoration and
native two-turn conversational receipts. These do not replace the separate
fault-recovery evidence below.

## Supervisor incident and corrected-path evidence

Cancellation of queued `20261213T215834Z-state-capacity-qualification` exposed a
supervisor defect and left the primary inactive until manual recovery. Root
then verified the original executable/configuration and a native two-turn
conversation. That session remains partial/manual and supplies no final
state/capacity qualification result.

After the launcher/guard correction, live fault session
`20261213T221032Z-supervisor-sigkill` passed automatic original-service
restoration and the native two-turn conversational check. The queued-cancellation
probe also passed. Those probes validate the corrected supervision paths and
are packaged separately from performance benchmarks. The original failed
cancellation remains in the incident history.

## Final qualification and remaining work

`20261213T221426Z-state-capacity-final` completed under the shared host lock
with benchmark exit zero, the original service restored, recovery verified, and
no remaining recovery obligation. Its final candidate uses:

```text
GGML_CUDA_GP100_BF16_HEAD=1
LLAMA_ARG_COGNITIVE_SCHEDULER=1
LLAMA_ARG_COGNITIVE_PREFILL_SLICE_MS=1000
```

The session includes final native state/pause checks, near-capacity allocation,
template/tokenizer checks, and the live native-manifest identity comparison.
The targeted state/capacity, near-64k, template/tokenizer, native property, and
reversed-physical-slot checks passed their individual receipts. This observes
private native-server behavior; it does not claim an active broker adoption or
publication test.

The final component suite executed all six original/candidate GPU cases and
intentionally returned exit 1: rollback failed in both bundles, while save-load
and fragmented-context tests passed in both. Partial rollback, dirty-state, and
multi-sequence rollback stages were not reached. Those omissions remain an
acceptance limit even though targeted native-server state flows passed.

Private replay has completed with 3/3 byte-identical outputs and a passing
structural review. Manual semantic review remains blocked/incomplete. The final
performance/resource analyses, source/evidence audits, independent report review,
and payload commit/push are complete. All 19 manifests and 740 artifacts passed
the integrity audit. No further engine changes or GPU work are planned, and no
production readiness, merge, or deployment is claimed.

After the final component session, the recorded original primary service was
active/running as PID 1253. Automatic recovery was verified with an empty error
list. Root found no active owned benchmark units.

## Private inputs and restoration boundary

Private replay inputs match the recorded ordered-message hashes for three
complete production contexts, with historical token counts 9,937, 15,097, and
20,398. They use an explicit greedy HTTP envelope because the original
sampling/schema envelope was not retained. The inputs remain in
`BASE/private/real-production-v1`, outside shared/git evidence and
cross-experiment ranking. Byte parity and structural review are complete;
manual semantic acceptance remains blocked/incomplete.

The original complete opaque slots containing 16,868 and 11,859 tokens remain
preserved privately from Kernel01. The guard restores the original service,
binary/configuration identity, and actual native conversational function.
Existing Runtime/native-instance recovery is responsible for canonical context
reseeding. Exact pre-stop warmed-cache restoration is not claimed, and the
guard does not blindly restore old cache images over newer Runtime work.
Historical archives and canonical conversation records remain untouched.
