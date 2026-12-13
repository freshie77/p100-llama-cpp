# Native state component results — 2026-12-13

## Result and readiness

**The native component suite is not fully qualified.** The production-library and candidate-library arms both fail the unchanged recurrent rollback test at its first full-checkpoint logit comparison. Both arms pass save/load and fragmented-state restoration. No candidate-specific pass/fail regression was observed in these three components, but the shared rollback assertion remains unresolved and prevents later native coverage.

The completed guarded P100 session is `20261213T222435Z-state-components-final`. The source checkout is:

`/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/workspaces/qwen35-9b-pro-20261213/src`

Session evidence is under the sibling `sessions/20261213T222435Z-state-components-final/` directory. This diagnosis is based on those completed artifacts and read-only native-source review. It does not request or launch an additional test.

| Native component | Production-library arm | Candidate-library arm | What completed |
|---|---|---|---|
| `test-recurrent-state-rollback` | Fail, exit 1 | Fail, exit 1 | Initial full-checkpoint comparison reached and failed. |
| `test-save-load-state` | Pass, exit 0 | Pass, exit 0 | Required “All tests passed.” marker; generation, sequence-removal isolation, disk restore, host sequence migration and device sequence migration. |
| `test-state-restore-fragmented` | Pass, exit 0 | Pass, exit 0 | All three sequences processed, sequence 1 restored, and subsequent decode successful. |

All six processes record `full_model_offload_observed=true`, `cuda_library_mapped=true` and `skipped=false`. Each pair uses identical argv, native test executable SHA256, baseline-identical source proof and primary-GPU UUID. Actual mapped llama/common/ggml library paths match the selected variant in every case. The BF16-head opt-in is absent for production libraries and set to 1 for the candidate, as intended.

This component A/B uses the same unchanged test executable with production or candidate shared libraries selected at runtime. It is not a claim that the installed production bundle supplied separate historical test executables. These component outcomes complement the production-server versus experimental-server benchmarks elsewhere in the report.

## Exact failed branch

Source: `llama.cpp/tests/test-recurrent-state-rollback.cpp`, byte-identical to baseline commit `e9fcc42115953704eefab56485ca46c520660604`.

The fixture creates source and destination contexts with one sequence and eight recurrent rollback snapshots. It tokenizes a fixed synthetic prompt, resizes it to nine tokens, decodes the full source prompt, and removes its final three positions. The rollback point is therefore position 6.

It then calls `common_prompt_checkpoint::update_tgt(ctx_src, 0, 0)` and `load_tgt(ctx_dst, 0, 0)`. This serializes a context whose recurrent rollback restore is still pending and loads that state into a fresh context. The `replay_and_compare("full")` branch decodes one replay token on each context and compares the complete vocabulary logits with the unchanged `1e-5` tolerance. It reports the first differing vocabulary entry and returns false; the immediate caller returns 1.

Both arms fail at the first replay position and first vocabulary entry:

| Arm | Position | Vocabulary index | Source logit | Restored-context logit |
|---|---:|---:|---:|---:|
| Production libraries | 6 | 0 | 4.10915 | 3.6606 |
| Candidate libraries | 6 | 0 | 6.46595 | 5.9549 |

The earlier preserved production-only run also failed at this branch, with different absolute values. These observations support a shared failure at the same native assertion. They do not establish whole-logit equivalence, a common root cause, or why the absolute values vary. No claim is made that the optimization fixes or introduces this failure.

The first failure exits before all of the following later stages:

- A second rollback followed by partial-only checkpoint serialization/restoration.
- Restoring into a “dirty” context that already owns a different prompt's rollback snapshots.
- Multi-sequence rollback and split replay against a reference context, including the fixture's stricter `1e-7` comparison.
- A sequence-1-only continuation after sequence 0 diverges, which tests independence.

Those stages remain unqualified for both variants. The successful save/load and server roundtrip checks exercise different state paths and do not supersede this failure.

## Harness correction and preservation of the failed run

The earlier session `20261213T221815Z-state-components` is preserved unchanged. It stopped after the production rollback failure and did not reach the candidate. Its offload flag was false because the test's default common logging threshold is 3, while llama INFO messages map to threshold 4. The native full-offload line was therefore suppressed; mapping the CUDA library alone did not establish full layer placement.

The corrected Python runner supplies `-lv 4` to both arms while retaining the strict 33/33 offload gate. No native test, assertion tolerance, engine source, model, production binary, configuration or archive was changed for this correction. Its actual results confirm that the original assertion failure persists with GPU placement visible.

The runner now records recognized native comparison/state assertion failures and continues subsequent independent fresh-process cases so both library variants obtain the same coverage. This does not turn a failed assertion into a pass. The final summary is `complete=true`, `ok=false`, and the overall runner exit is 1. Unknown exits, crashes, timeouts, missing GPU evidence, skipped coverage, unexpected libraries and cleanup failures still abort.

A short CPU-only mock preflight checked syntax, regexes, continuation through six cases, nonzero final status when any case fails, and immediate abort on an infrastructure failure. The actual six-process hardware run then exercised that reporting behavior. No additional workload was launched by this audit agent.

## Scope of the passing components

The save/load test used total context allocation 131072, two sequences, batch 4096, microbatch 2048 and a short populated synthetic prefix. Its success does not alone demonstrate 64K live-state utilization or context-shift correctness; the separate server capacity session covers other conditions.

The fragmented-state test intentionally retained its original three-sequence, 256-token fixture. It verifies state restoration and successful subsequent decoding, not equality with expected logits and not a production three-slot configuration.

The rollback test used context 2048, one sequence, batch 64 and microbatch 32 because it holds several contexts simultaneously. The native internal multi-sequence fixture would use context 256, two sequences and microbatch 16, but was not reached. No production-sized allocation or broader rollback claim can be inferred from its bounded setup.

## Recovery and evidence receipts

The session guard recorded `benchmark_exit=1`, `needs_recovery=false`, `service_restored=true` and `recovery_verified=true`. The recovery receipt contains no errors, and the restored production service passed the actual two-turn conversational functional check. A failed component suite therefore remains visible without leaving production stopped.

| Receipt | SHA256 |
|---|---|
| Completed `results/summary.json` | `9e1ac434c2765b86014d565d9138d48f4008e9cc23dbb38c27d75abb38c78d31` |
| Frozen corrected `component_tests.py` | `e7e121e21f169e8ad56f4df1ecc741e90ec7e0de128fe7160b45dc0a46117e01` |
| Unchanged rollback test source | `66680ea4c236f1f594e16ce6ec8d5d37cfa448c263883102807f61978a5d5bb5` |
| Shared rollback test executable | `eac0fb59f2e434d878f7eec8c7942966d4f576c8104de71adaa3300d57d658df` |
| Production rollback log | `73adc552e3cd58150bf1d8256c348572251b3895178b826c2c408537b82b3857` |
| Candidate rollback log | `48dc571167a3d701656d1cfa729abeddcb2ab45790a2a58ef0fca9c675e9fd95` |

Individual `launch.json`, `result.json`, `ldd.txt`, `mapped-libraries.json`, `process-receipt.json` and `test.log` files reside in each `results/{baseline,candidate}-{rollback,save-load,fragmented}/` directory. The observation and reproducible reference commands are also documented in `pro/model_audit/COMPONENT_TESTS.md`.

The final readiness assessment must retain the shared unresolved rollback assertion and the unexecuted native stages. The other passing component and server tests support their own bounded scopes; they do not constitute a complete native recurrent-state acceptance.
