# Deployed Runtime integration contract

## Inspection boundary

This was a read-only source, process and service-configuration inspection on rescue2. It did not call Runtime/native HTTP endpoints, mutate histories, change service configuration, change either deployed binary, or run GPU work.

The active conversation service was `andrew-conversation.service`, PID 584980, running `andrew_runtime.cli`. Its actual `/proc` working directory resolved to:

```text
/mnt/archive-disks/disk13/andrew-runtime-storage/andrew-deploy/andrew-a4966b9191bf-32c07ea9d13d24dc/roles/runtime
```

Its whitelisted initial environment points `ANDREW_COGNITIVE_INFERENCE_URL` to `http://127.0.0.1:8095`, with `ANDREW_COGNITIVE_SCOPE=production`.

The active broker was `andrew-cognitive-inference.service`, PID 582992, running `andrew_runtime.cognitive_inference_service`. Its actual working directory resolved to:

```text
/mnt/archive-disks/disk13/andrew-runtime-storage/andrew-deploy/cognitive-broker/andrew-a4966b9191bf-32c07ea9d13d24dc/roles/runtime
```

The broker's observed settings were `ANDREW_INFERENCE_ROLLING=1`, `ANDREW_INFERENCE_CPU_ROLLING=0`, and an explicitly empty `ANDREW_INFERENCE_AUX_BACKEND`. The native backend argument was not overridden, so the deployed source's default is `http://127.0.0.1:8094`. These are relevant selected settings, not a copy of environment files or private configuration contents.

## Maintenance tagging reaches the native schema

The enabled broker constructs `RollingPreparation` when `ANDREW_INFERENCE_ROLLING=1`. Its live source uses the native sister-slot path, rather than the retired CPU rolling implementation. The important maintenance request constructors are:

| Runtime operation | Native endpoint | Explicit request fields |
| --- | --- | --- |
| Summary prefill | `/v1/chat/completions` | `max_tokens=0`, `cognitive_maintenance=true`, logical helper slot |
| Bounded summary generation | `/completion` | `cognitive_maintenance=true`, bounded `n_predict`, `t_max_predict_ms`, exact-token append/cache fields |
| Replacement-context prefill | `/v1/chat/completions` | `max_tokens=0`, `cognitive_maintenance=true`, `add_generation_prompt=false`, logical helper slot |
| Maintenance foundation reconstruction | `/completion` | `n_predict=0`, `cognitive_maintenance=true`, `cognitive_prefill_quantum_ms=250` |

The payloads are in `inference_rolling.py::_step_unpaused()` and `cognitive_inference_service.py::foundation_restore()`. `backend_json()` also recognizes maintenance helper compute before dispatch and defers a new helper quantum while conversation is reserved or preparing. It then calls `topology.route(path, data)` and serializes the returned payload. That routing function copies the body and changes `id_slot`; it does not remove or rewrite the maintenance tag. The tracked transport records physical-slot ownership and preserves the request body.

On the native side, `server-schema.cpp` explicitly registers `cognitive_maintenance` into the task parameters and aliases `cognitive_prefill_quantum_ms` to `t_max_prompt_ms`. The optimization therefore consumes an existing Runtime/native request contract. It does not require adding a new flag to Runtime requests.

This proves the configured source path and data contract. It does not prove that a particular live maintenance request was active at the moment of inspection; no Runtime endpoint or historical payload was queried for that purpose.

## Physical slots alternate without fragmenting identity

Runtime keeps logical roles stable while mapping them onto physical native slots:

```text
physical_slot = logical_slot XOR primary_slot
```

`BackendTopology.route()` applies that mapping to request bodies and slot-control paths. `slot_status()` maps results back into logical roles. Logical slot 0 is conversation; logical slot 1 is its sister/prepared successor. Generic independent work belongs to logical slot 2 when an auxiliary backend is configured.

| Mapping state | Conversation logical 0 | Successor logical 1 |
| --- | --- | --- |
| `primary_slot=0` | Physical 0 | Physical 1 |
| `primary_slot=1` | Physical 1 | Physical 0 |

`RollingPreparation._activate_locked()` checks that the prepared successor is current, resident and fits capacity, then flips `primary_slot` at a foreground boundary. On failure it restores the prior mapping. After successful adoption, the former conversation slot becomes the next successor slot. This is one continuous conversational context changing physical ownership, not distinct identities or input modalities. The inspection establishes the mechanism, not the current in-memory value of `primary_slot`.

The native `cognitive_foreground_slot()` also derives priority from task roles: a maintenance task in physical slot 0 with a non-maintenance/idle slot 1 selects physical slot 1 as foreground. The new prefill predicate examines runnable maintenance tasks across both physical slots and is not hard-coded to helper slot 1. The shared performance corpus itself uses foreground physical 0 and maintenance physical 1; a reversed-role qualification is separate coverage.

## Prefill-only terminal batches

Reaching the end of a requested text prompt unconditionally sets `SLOT_STATE_DONE_PROMPT` and marks the last batch entry as output-producing in `server-context.cpp`. This happens before `post_decode()` handles `n_predict_max==0`. A completed prefill-only request therefore still has `has_output=true` on its final short prompt batch, so the new estimator excludes that tail while preserving synchronization and numerical-readiness checks.

A time-budget/yield return of an unfinished retained prefix is different: it occurs after queued microbatches complete and does not pretend the full prompt ended. The original positive-budget prefill-only cap remains in force in addition to the new target. Checkpoint/aLoRA boundaries can also create short nonterminal batches; those are outside the terminal-tail claim. Production checkpoints are disabled and no adapters are loaded in the measured configuration.

## Optional-feature advertisement compatibility issue

The engine at commit `67becc5` added `bounded_background_prefill=1` to `inference_state_features`. The deployed `BackendTopology.validate_auxiliary()` treats that map as a cross-backend retained-state compatibility contract: every primary feature must exist with at least the same version on the auxiliary backend, except `native_state_copy` and `resident_prompt_protocol`.

Consequently, an unchanged auxiliary backend would fail validation if the new primary advertised this additional scheduling feature, even with the new scheduler flag disabled. `Coordinator.configure()` begins with `aux_ready=false`; if auxiliary validation raises, it records an unavailable auxiliary backend rather than setting it ready. An optional primary scheduling improvement must not accidentally introduce a requirement to update the secondary model service.

The precise current-state qualification is important: this broker's auxiliary URL is already empty, so its current startup bypasses `validate_auxiliary()`. The finding is a real incompatibility with the existing configured-auxiliary integration contract, not evidence that this experiment disabled a currently active auxiliary route. Secondary GPU processes remain a separate protected service set.

The candidate-only correction was committed as `73d14323540f425d84cc4fecbc9673212c985a79`: `bounded_background_prefill` was removed from the shared retained-state feature map while the explicit `inference_state_configuration.background_prefill_slice_ms` setting was retained. That configuration field is not among the fields requiring primary/auxiliary equality. This metadata correction changes neither inference arithmetic nor scheduling behavior. No Runtime or secondary configuration/source change was made. Final private qualification verified the corrected advertised properties on the rebuilt candidate, as recorded below; the earlier performance runs remain attributed to their measured `67becc5` build.

## Native build-manifest contract

With rolling enabled, `Coordinator.configure()` also requires the configured manifest's `server_context_sha256` to match the native `/props` value `inference_backend_revision`. It checks a fixed required subset of retained-state features, requires two 65536-position contexts and vision support, and forbids native recurrent checkpoints. The new optional configuration field is not rejected by these checks, but the complete configuration participates in the backend identity digest.

A later authorized deployment therefore needs a candidate native manifest matching the actual rebuilt server revision and library files. `pro/create_native_manifest.py` now prepares that private artifact after verifying the completed build receipts, the engine tree against qualified commit `73d1432`, the embedded source revision, and actual executable/library hashes. It supplies the required `server_context_sha256` and `files_sha256` keys, with toolchain and source provenance. It also supports later harness/documentation/results build commits whose engine tree is identical and records their actual build commit separately from the qualified engine commit. The format, exact generation commands, and private qualification contract are documented in `pro/NATIVE_MANIFEST.md`. The currently configured production manifest and Runtime environment remain unchanged. A generated manifest and private server benchmark alone do not exercise this broker startup contract.

## Observed final native qualification

Session `20261213T221426Z-state-capacity-final` compared the original binary
with the final `73d1432` candidate. Each arm completed 18 qualification records,
including six explicit acceptance checks, all true. These cover hybrid-state
roundtrip, explicit pause/resume, capacity rejection and recovery, completion,
and reversed physical-slot priority. The native template comparison also passed
all four append/string-object cases; this posthoc audit independently confirmed
exact rendered bytes and complete token-ID arrays. The session exited zero,
restored the original service, and passed the native two-turn recovery check.

The recorded property maps contain the same nine native feature entries.
Model path/type/alias, chat template, generation defaults, modalities, initial
slot state, and all remaining static properties match exactly. Both arms retain
two 65,536-token slots, batch 4,096, microbatch 2,048, F16 K/V, loaded vision, and
zero native recurrent checkpoints. The only state-configuration differences
are the candidate's 1,000 ms background setting and each run's private
`slot_save_path`. Build/revision identities differ as expected. The distinct
process instance and media marker are reported explicitly: both source versions
derive the instance from `ggml_time_us()`, and unchanged `server-common.cpp`
generates a random startup marker unless the environment pins one. Its SHA-256
is `621ca31367cad8571fb99449eed95e33812a1d78f6554b1e4fd76bc79d01e8d7`.

The candidate's observed `inference_backend_revision` equals its committed
context-source hash and native manifest value,
`1b474faeb5810a7f5ee082b49bf802c7b4a94452357735c2095b8b7dfd9e4145`.
The captured native manifest SHA-256 is
`cc2c94c251f26cd9d7fc12abccac8d224a43bdb19a86b37e21050b46e65ded6f`.
The recorded executable and all eight mapped candidate engine-library hashes
also match that manifest.

The posthoc receipt is
`BASE/sessions/20261213T221426Z-state-capacity-final/runtime-property-compatibility.json`,
SHA-256 `e675b14d190ae3c49c9908f012e3c6cf9717a15f16fc4b50018e308c7b2399b7`.
It fingerprints 40 input receipts, records every property difference, and
includes the engine-tree/source audit. The original and candidate `props.json`
SHA-256 values are respectively
`8cbc043c267a9147a6acd10acee524ce94ac1ed6befb1b21f6640ffd1ab28cd4` and
`02078248d48feae4c7fbf2c9da17f06d4ceb9fdac5baa9ce9c9768793a90fde7`;
`native-template-comparison.json` is
`7b4a8c75d0fd00f85ff8d3792d910072bb9cceb8627cf758b18e1cb89ea3c1a9`.

This is observed private native-server compatibility and qualification.
No active broker request, logical-role adoption, publication, or permanent
integration was performed by this audit. The reversed-slot case tests native
priority rather than a live broker `primary_slot` flip. Vision properties are
verified; image/audio inference and the separate component/private-replay
investigations are outside this receipt. The relevant deployed Runtime source
hashes below were rechecked and remained unchanged.

## Audited deployed source hashes

All paths below are relative to the active broker working directory's `andrew_runtime/`. The corresponding files in the active conversation release had the same hashes where checked.

| File | SHA256 |
| --- | --- |
| `cognitive_inference_service.py` | `12240241d83d08ed98014c9daca1485d8f1c8912ea3ef165769243a808f4cfae` |
| `inference_backend_topology.py` | `10884be86641a5460eadbb348f644514429c4363da8b2cdb9bfecace1607d0ee` |
| `inference_rolling.py` | `a57fa27a082a22ac92a6cc268cc75e5e5a340a311160538ab5174f70e041c714` |
| `inference_native_transport.py` | `17d1986c89e973fc078c66ec6e2ad9c9b34169b35395a862ce53499bd86f1cc4` |
| `inference_resident_prompt.py` | `2c9d0e988b44621c89664463d1b8f15156d12c9c28fa44817a1a8a0946be6c31` |
| `inference_cpu_rolling.py` | `dd8659179fbd261e0777baf158da4c7329b6aaa1f184022be703e6fd409b44b0` |

The Runtime sources, initial environment and service paths were only read. Their inspection does not authorize changing these deployed components.
