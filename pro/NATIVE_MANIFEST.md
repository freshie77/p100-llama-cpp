# Candidate native build manifest and integration recipe

## Purpose and scope

The final PRO engine source is `73d14323540f425d84cc4fecbc9673212c985a79`.
The candidate's server-context source SHA-256 is
`1b474faeb5810a7f5ee082b49bf802c7b4a94452357735c2095b8b7dfd9e4145`.

`pro/create_native_manifest.py` prepares the native manifest expected by the
existing Runtime. It reads the completed private build and writes only:

```text
/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/workspaces/qwen35-9b-pro-20261213/build/native-build-manifest.json
```

The script does not run an inference binary, access a GPU, query a Runtime or
server endpoint, change a service, or edit an existing production manifest. It
does not create a deployment. The current task authorizes private qualification
and temporary benchmark interruptions; permanent production integration remains
outside this assignment.

## Actual Runtime contract

The deployed broker source inspected was:

```text
/mnt/archive-disks/disk13/andrew-runtime-storage/andrew-deploy/cognitive-broker/andrew-a4966b9191bf-32c07ea9d13d24dc/roles/runtime/andrew_runtime/cognitive_inference_service.py
```

Its SHA-256 was
`12240241d83d08ed98014c9daca1485d8f1c8912ea3ef165769243a808f4cfae`.
The following behavior comes from `configure()`, lines 396–433, rather than an
assumed external schema:

| Manifest field | Existing consumer behavior | Candidate content |
| --- | --- | --- |
| `server_context_sha256` | Rolling mode requires a nonempty value exactly equal to live `/props.inference_backend_revision`. | SHA-256 of the committed final candidate `server-context.cpp`, verified against CMake's revision definition and the actual server implementation library. |
| `files_sha256` | Included in the Runtime's backend identity; when absent, the complete manifest is used instead. | Actual resolved native executable and shared-library hashes, with relative `bin/...` keys. |
| `source_commit` | Present in the deployed manifest; this Runtime check does not validate it independently. | The actual candidate build checkout commit, checked against build receipts; its engine tree must equal qualified commit 73d1432. |
| `schema`, `kind`, `toolchain`, `provenance` | Extra fields are not consulted by the inspected Runtime. | Candidate-specific audit information; no copied production identity or deployment path. |

The existing Runtime's revision check is not an independent binary checksum
verification. This generator supplies that separate verification by comparing
the actual artifacts against the completed build receipt before writing the
manifest. The private qualification must still compare the manifest with the
revision returned by the running candidate.

Other existing Runtime requirements remain relevant: two 65,536-token primary
contexts, native vision, zero native recurrent checkpoints, and the following
required feature subset at version 1 or higher:

`bounded_maintenance`, `exact_cached_append`,
`full_hybrid_rewind_state`, `numerical_readiness_validation`,
`deadline_weighted_batching`, `numerically_safe_recurrent_reset`,
`isolated_numeric_sanitize`, and `sanitized_state_restore`.

Configured auxiliary backends have an additional compatibility rule:
`BackendTopology.validate_auxiliary()` compares every primary feature-map entry
except `native_state_copy` and `resident_prompt_protocol`. The optional
`bounded_background_prefill` feature-map entry was therefore removed in final
commit `73d1432`; the optional setting remains visible through
`inference_state_configuration.background_prefill_slice_ms`. This preserves the
existing feature-map contract without changing the Runtime or secondary backend.
The broker's auxiliary URL was empty when inspected, so this is compatibility
with an existing configurable route, not evidence that an active auxiliary route
was failing. See `pro/RUNTIME_INTEGRATION_CONTRACT.md` for the complete source audit.

## Generation after a completed candidate build

The default location is fixed to this experiment. There is no output-directory
option and no fallback to a production path.

First, verify without creating or changing the manifest:

```bash
python3 /mnt/archive-disks/disk13/andrew-runtime-storage/engineering/workspaces/qwen35-9b-pro-20261213/src/pro/create_native_manifest.py --check
```

Then generate the private candidate manifest:

```bash
python3 /mnt/archive-disks/disk13/andrew-runtime-storage/engineering/workspaces/qwen35-9b-pro-20261213/src/pro/create_native_manifest.py
```

Both commands report the candidate source commit, context hash, executable hash,
native artifact count, output path, and manifest SHA-256. The check command
performs the same verification and reports the hash of the would-be output
without writing it. Generation uses a temporary file within the private build
directory and an atomic rename. An identical existing manifest is left alone.

The generator requires `source-head.txt` and `build-manifest-pro.json.git_head`
to agree on the actual completed build checkout. That commit's entire
`llama.cpp` tree, and the present engine working tree, must equal the tree at
qualified engine commit `73d14323540f425d84cc4fecbc9673212c985a79`.

This permits a reproducible build at a later harness/documentation/results
commit when the engine tree is unchanged. The manifest's `source_commit`
records that actual build commit, while
`provenance.qualified_engine_commit` records `73d1432` in full and both engine
tree identifiers are recorded. The present checkout HEAD is separately
identified. A changed engine tree is rejected. This avoids silently relabeling
a new build as an old measured binary, while allowing packaging-only commits.

The checks cover:

- The isolated source/build/output location and absence of an output symlink.
- The qualified engine tree, the actual built commit with that same tree, the
  matching engine working tree, and no untracked engine files or dirty engine
  files recorded in the build receipt.
- Matching `source-head.txt`, `build-manifest-pro.json`, `server.sha256`,
  CMake cache, and actual artifact hashes.
- Release CUDA compilation for architecture 60 from this candidate source tree.
- The server-context CMake revision definition and that revision's presence in
  the actual `libllama-server-impl.so`.
- Stable artifact metadata across verification, and unchanged build receipt
  bytes at completion.

The script verifies all 13 artifacts in the current PRO build receipt. The
top-level `files_sha256` contains the same 11 native bundle roles as the deployed
manifest: three executables (`llama-server`, `llama-tokenize`,
`llama-resident-prompt-check`) and eight native shared libraries. The two bench
artifacts are recorded separately under provenance. Library aliases are resolved
to the actual versioned file and their mappings are recorded.

A completed incremental server build can retain unchanged helper artifacts.
Their real digests are reported; the manifest does not claim that each helper
was recompiled during the last server rebuild. CMake compiler paths/settings and
the compiler/CUDA version output captured by the completed build are included.
System libraries, model files, the vision projector, and the running process's
mapped-library set remain separate qualification evidence.

The read-only `--check` passed against the final completed build with:

```text
source_commit:
  73d14323540f425d84cc4fecbc9673212c985a79
server_context_sha256:
  1b474faeb5810a7f5ee082b49bf802c7b4a94452357735c2095b8b7dfd9e4145
bin/llama-server SHA-256:
  754b0ad5772e5eca3a482f22ff135506fc2d1894b06028e8d55483da21325564
native files:
  11
```

`pro/build.sh` now invokes the generator after a successful build and
`capture_build.py`, only when the chosen build directory is the canonical
private `BASE/build` directory:

```bash
if [[ "$build" -ef "$experiment/build" ]]; then
    python3 "$src/pro/create_native_manifest.py"
fi
```

The directory identity check also handles equivalent spellings of that same
directory. Alternate private build directories keep their own
`build-manifest-pro.json` and skip native manifest creation. The generator
independently checks its fixed source/build/output locations.

Later harness/documentation/results build commits with the same qualified
engine tree are supported. A changed engine tree fails the manifest verification
and requires a separate reviewed qualification update. The hook was added
without rebuilding or modifying any engine source.

## Private qualification and later integration

During the already authorized supervised benchmark/qualification session, use
the candidate manifest alongside the candidate executable and preserve the
same shared corpus, GPU lock, original-state recording, recovery mechanism,
production restoration, and conversational recovery verification.

The selected candidate settings are:

```text
GGML_CUDA_GP100_BF16_HEAD=1
LLAMA_ARG_COGNITIVE_SCHEDULER=1
LLAMA_ARG_COGNITIVE_PREFILL_SLICE_MS=1000
```

The latter setting applies to requests already marked
`cognitive_maintenance=true`; ordinary foreground requests and native physical
slot routing retain their existing contract. The deployed broker's rolling
prefill, summary-generation, replacement, and maintenance foundation-restore
paths already send that tag. Physical roles can flip between slots; they are
not permanently tied to physical slot 0 or 1.

Capture the running private candidate's `/props` response and verify:

1. Its `inference_backend_revision` equals
   `native-build-manifest.json.server_context_sha256`.
2. Its required native feature subset is present, and the optional
   `bounded_background_prefill` entry is absent from the shared feature map.
3. Its configuration reports the selected 1,000 ms background setting, two
   65,536-token contexts, loaded vision support, and checkpoints disabled.
4. The running server executable and mapped candidate libraries have the
   manifest's actual artifact hashes. Preserve that result with the session's
   existing process/resource receipts.
5. Native maintenance-prefill, retained-state, and conversational checks pass
   for the final build, including any planned reversed physical-slot case.

These checks belong to the private candidate. Running this generator alone is
not a live Runtime integration test. The deployed production broker is not
reconfigured as part of manifest creation or benchmarking.

A later separately authorized permanent integration would require a new
candidate bundle carrying these verified binaries/libraries, its matching
manifest, the selected process settings, and the existing model/vision/context
contract. The broker's `ANDREW_INFERENCE_BACKEND_MANIFEST` would need to identify
that candidate manifest at its actual new location. Such an integration should
preserve the original bundle and its manifest and follow its own reviewed
rollout and recovery procedure. No production path or environment change is
made by this recipe.

## Evidence boundary

The principal corrected scheduler sweep and combined-core hardware performance
results were measured on `67becc5`. Final commit `73d1432` removes an optional
feature-map advertisement and leaves inference arithmetic and scheduling
unchanged. Those measured runs retain their actual source/binary identity; they
must not be relabeled as final-build runs.

The final build's native manifest and private compatibility/state qualification
supply the additional evidence for the metadata-compatible release candidate.
The manifest generator establishes artifact/source consistency, not an
additional performance result.
