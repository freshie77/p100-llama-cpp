# Component and private replay qualification

The root collaborator ran the hardware sessions below through the guarded primary-P100 workflow. This audit agent reviewed artifacts and changed the Python component reporting harness; it did not launch GPU work or stop services. Both runners require the live guard-owned shared flock.

## Observed component results — 2026-12-13

**Component qualification is incomplete because the native recurrent rollback assertion fails in both production and candidate libraries.** Save/load and fragmented-state tests pass in both. Passing server-level state roundtrips does not close the failed native assertion or the later native stages it prevents from running.

The corrected A/B session is `20261213T222435Z-state-components-final`. All six independent processes completed. Its `results/summary.json` has `complete=true`, `ok=false`, SHA256 `9e1ac434c2765b86014d565d9138d48f4008e9cc23dbb38c27d75abb38c78d31`. The runner exits 1, as required for any failed component. Every case records all 33/33 layers offloaded, the selected CUDA library mapped, and no skipped test. Paired launch receipts confirm identical argv, executable hash, native source proof, scope and primary GPU selection for each case.

| Component | Production libraries | Candidate libraries | Observed coverage |
|---|---|---|---|
| Recurrent rollback | Fail, exit 1 | Fail, exit 1 | Both fail the first full-checkpoint replay logit comparison at position 6, vocabulary index 0. |
| Save/load | Pass, exit 0 | Pass, exit 0 | All required native stages pass: generation, sequence-removal isolation, file restore, host migration and device migration. Production total allocation, short populated prefix. |
| Fragmented restore | Pass, exit 0 | Pass, exit 0 | Three sequences processed, sequence 1 restored, subsequent decode successful. This fixture does not compare reference logits. |

The native rollback fixture decodes nine tokens, removes the final three, serializes the resulting pending recurrent rollback state, loads it into a fresh context, and replays one token at a time. Its first full-vocabulary comparison uses an unchanged tolerance of `1e-5`. The corrected production result reports `4.10915 != 3.6606`; the candidate reports `6.46595 != 5.9549`. These are the values for vocabulary index 0 at the same first failing position. Absolute values also differed in the earlier production run. The evidence establishes a shared failure at this assertion; it does not establish numerical equality between variants or identify a root cause.

The native executable exits immediately at that failure. Partial-only checkpoint restoration, restoration into a dirty context, multi-sequence split replay, and sequence-1 independence are therefore **not reached and remain unqualified in both arms**. No tolerance, native source, engine behavior or model data was altered to obtain a pass. No candidate-specific component failure was observed among the completed cases; the shared native rollback failure remains an unresolved acceptance gap.

The earlier session `20261213T221815Z-state-components` is preserved unchanged. It failed production rollback before candidate execution. Its missing full-offload log marker was a separate harness observation error: common logging defaults to threshold 3, while llama INFO callbacks require threshold 4. The corrected runner supplies `-lv 4` to both arms and retains the strict offload requirement. It continues only recognized native comparison/state assertions in fresh processes, records each failed result, and still fails the final suite. Unknown failures, crashes, timeouts, skipped coverage, missing GPU placement evidence, unexpected libraries and cleanup failures abort.

After the corrected session, `state.json` records `benchmark_exit=1`, `needs_recovery=false`, `service_restored=true` and `recovery_verified=true`; `recovery.json` has no errors. The restored production service's two-turn functional check records `passed=true`. The failed qualification did not leave the service stopped.

## Run the state components

From the PRO source root:

```bash
/usr/bin/python3 /mnt/archive-disks/disk13/andrew-runtime-storage/engineering/workspaces/qwen35-9b-pro-20261213/src/pro/run_session.py \
  --label state-components --timeout 1800 \
  --runner pro/model_audit/component_tests.py -- \
  --variants baseline candidate --cases rollback save-load fragmented --bf16-head
```

The runner uses one unchanged test executable for each test, then chooses the original production or PRO candidate shared llama/ggml libraries through `LD_LIBRARY_PATH`. Both CMake caches have `BUILD_SHARED_LIBS=ON`, `GGML_BACKEND_DL=OFF`, `GGML_CUDA=ON`. This is an A/B of backend libraries under the same harness, not a claim that the original installed production bundle contains separate historical test executables.

Each test source is compared byte-for-byte with commit `e9fcc42115953704eefab56485ca46c520660604` before launch. The runner records executable and source hashes, the exact argv/environment, ldd output, actual mapped library paths/hashes, exit status and acceptance markers. It requires all 33 layers to be reported offloaded and the intended CUDA library to be mapped; a successful exit after a skip does not pass. It preserves the guard-owned process group, terminates and reaps an expired child, and refuses a non-exclusive primary GPU.

All variants use the exact original Q4_K_M GGUF, CUDA0 after UUID restriction, all GPU layers, split-mode none, fit off, FA on, F16 K/V caches, seed 42 and eight CPU threads. The candidate alone receives `GGML_CUDA_GP100_BF16_HEAD=1` when `--bf16-head` is supplied. No model conversion, layer offload fallback or vision claim is made by these text-only component binaries.

| Component | Exact test-specific arguments | Per-process limit | Acceptance and scope |
|---|---|---:|---|
| `test-recurrent-state-rollback` | `-c 2048 -np 1 -b 64 -ub 32 -n 1` | 180 s | Requires full/partial rollback checkpoint success, multi-sequence split replay match, and independent seq-1 decode. Several simultaneous contexts make production-sized allocation unsafe here. Its internal multi-sequence fixture fixes c256, np2, ub16 and rollback slots8. |
| `test-save-load-state` | `-c 131072 -np 2 -b 4096 -ub 2048 -n 16 -p 'The quick brown fox jumps over the lazy dog.'` | 300 s | Requires “All tests passed.” Exercises baseline generation, sequence-removal isolation, file save/load, host sequence migration and device sequence migration. Uses production total context allocation with a short populated prefix; does not prove 64K utilization. |
| `test-state-restore-fragmented` | `-c 256 -np 3 -b 256 -ub 256 -n 1` | 180 s | Requires all three sequences processed, sequence1 restored and subsequent decode success. np3/c256 preserves the original fragmented-allocation fixture. This is not a production three-slot configuration or an expected-logit comparison. |

The common argument prefix is:

```text
-m /mnt/archive-disks/disk13/andrew-runtime-storage/models/qwen3.5-9b-defiant-fable-uncensored/Qwen3.5-9B-The-Defiant-Fable-Uncnr-Heretic-NEO-MAX-Q4_K_M.gguf
-ngl all --device CUDA0 --split-mode none --fit off -fa on
-ctk f16 -ctv f16 --seed 42 -t 8 -tb 8 -lv 4
```

Do not pass `--output-file` to `test-save-load-state`: that option is not registered for its `LLAMA_EXAMPLE_COMMON` parser. The runner gives each case a new private cwd; the test's default `dump_state.bin` therefore stays in that result directory, outside git. Likewise, do not add the server-only `--kv-unified` flag to these COMMON test commands. The fragmented and isolation fixtures set the required cache layout in their own source.

The worst declared component process budget is 660 seconds per library variant, 1320 seconds for both, plus short linkage/cleanup overhead. Root may split cases into separate leases using `--cases`, or choose one variant for diagnostic purposes. A single-variant run is not A/B acceptance.

## Tokenizer and production template interfaces

The actual private native-server check passed in both arms during `20261213T221426Z-state-capacity-final`. Its `native-template-comparison.json` records `ok=true`, equal template/fixture fingerprints, and equal complete rendered bytes and complete prompt token-ID arrays for all four combinations of `andrew_append_tools` true/false and object/string tool arguments. The true variants contain 169 tokens; the false variants contain 439. These wholly synthetic fixtures check later system messages, historical think text, tool call/result rendering, normalization, and the generation prefix. This is bounded native parser/template/tokenizer coverage, not a general language-quality claim.

These CPU/vocabulary checks need no inference or GPU allocation. Root should still run them in the supervised workflow or a separately bounded CPU-only process. For each library variant, use the same test executable under the corresponding explicit library path; set `CUDA_VISIBLE_DEVICES=""`.

The exact template fixture is `pro/model_audit/template-fixture.json`. It is wholly synthetic and exercises later system messages, historical assistant think text, a tool call/result and the explicit `enable_thinking=false` / `andrew_append_tools=true` globals.

The production template command, with `CASE_DIR` denoting a new private directory, is:

```text
timeout --signal=TERM --kill-after=5s 30s
  /mnt/archive-disks/disk13/andrew-runtime-storage/engineering/workspaces/qwen35-9b-pro-20261213/build/bin/test-chat-template
  --no-common
  --json /mnt/archive-disks/disk13/andrew-runtime-storage/engineering/workspaces/qwen35-9b-pro-20261213/src/pro/model_audit/template-fixture.json
  --output CASE_DIR/rendered.txt
  /mnt/archive-disks/disk13/andrew-runtime-storage/unified-p100-incremental-20/cognitive-qwen35.jinja
```

Join the displayed argument lines into one argv; `timeout` is part of the command. The default common path in this particular test does not propagate arbitrary JSON template globals, including the two Andrew flags. `--no-common` is therefore required to test their direct Jinja semantics. Rendering this fixture successfully does not replace an actual native-server `/apply-template` parity check.

Tokenize the rendered file with special-token parsing enabled:

```text
timeout --signal=TERM --kill-after=5s 30s
  /mnt/archive-disks/disk13/andrew-runtime-storage/engineering/workspaces/qwen35-9b-pro-20261213/build/bin/llama-tokenize
  -m /mnt/archive-disks/disk13/andrew-runtime-storage/models/qwen3.5-9b-defiant-fable-uncensored/Qwen3.5-9B-The-Defiant-Fable-Uncnr-Heretic-NEO-MAX-Q4_K_M.gguf
  -f CASE_DIR/rendered.txt --ids --no-bos --no-escape
```

Capture stdout to `CASE_DIR/token-ids.txt` and stderr separately. Compare complete rendered bytes and complete token-ID output between original-library and candidate-library runs. Add `--no-parse-special` only for a separate raw-text fixture where special-looking strings are intended literally; do not add it to the rendered chat prompt above.

The exact `test-tokenizer-0` interface is:

```text
test-tokenizer-0 VOCAB_GGUF [PRIVATE_TEXT_FILE]
```

Without the text argument it requires adjacent `.inp` / `.out` golden fixtures. None are supplied with this model; do not create them beside the production GGUF. With a text argument it writes `PRIVATE_TEXT_FILE.tokcpp` and skips those golden cases. That mode is a tokenization exercise, not a passed external golden-tokenizer qualification, even if its generic success message appears.

On each already-running private native server, `POST /apply-template` uses the same OpenAI-compatible request parser as chat completion and returns `{"prompt": ...}`. Supply the fixture's messages/tools and `chat_template_kwargs={"enable_thinking":false,"andrew_append_tools":true}`; retain the response privately and compare it across variants. Then `POST /tokenize` with `content` equal to that prompt, `add_special=false` and `parse_special=true` gives native token IDs without decode. Use only the private port. These interfaces are grounded in `llama.cpp/tools/server/server-context.cpp`, `common/arg.cpp`, `tests/test-chat-template.cpp` and `tests/test-tokenizer-0.cpp`.

## Private actual-input functional replay

The exact retained production inputs are in PRO private storage, outside git and the shared comparison directory. Input SHA256 is `2222df557986e825b955556b99feccf54a85efda815279761153ed0a91c98b06`; provenance SHA256 is `772d3d756ecaa1948170ea1b8b0b4306f47910d61722336a507cc8ec8e3c7afc`.

```bash
/usr/bin/python3 /mnt/archive-disks/disk13/andrew-runtime-storage/engineering/workspaces/qwen35-9b-pro-20261213/src/pro/run_session.py \
  --label private-replay --timeout 1800 \
  --runner pro/model_audit/replay_qualification.py -- \
  --blocks 1 --limit 1024 --slice-ms 1000 --bf16-head
```

The observed replay used one AB block and a 1024-token generation limit. The runner also supports two blocks for ABBA; no extra run is implied by this reference command. Every server leg is freshly started through the existing benchmark harness at the full production 131072 total context, two slots, production template and vision/projector settings. The three input arrays are never truncated: their historical recorded sizes were 9937, 15097 and 20398 prompt tokens.

This is exact historical ordered-message replay with an explicit greedy envelope. The original tools/response-schema/sampling HTTP envelope and resident descriptors are unavailable. Therefore neither byte-identical historical HTTP behavior nor full Runtime integration is claimed. A generated JSON envelope is checked syntactically; semantic regression requires private inspection of the generated content.

The runner pins and copies the private inputs/provenance into the guarded session, captures the current harness, and uses the frozen common SSE reader. Raw rows and generated text remain in private measurements. `public-summary.json` contains only hashes/counts/JSON validity/finish reasons and explicitly excludes the measurements from cross-experiment ranking. The other experiment requested public or wholly synthetic shared supplements; no private payload remains in the shared directory.

### Observed private replay and its review boundary

The actual session `20261213T221949Z-private-replay` completed all three paired fixtures and restored production with verified recovery and no errors. Full ordered-message hashes and reconstructed effective-envelope request hashes match both arms. Complete output bytes are identical for all three pairs. Prompt counts are 9937, 15097 and 20398; completion counts are 61, 52 and 79 in each arm. Every response finishes with stop below the 1024-token limit.

The first two outputs are valid JSON objects. The longest fixture returns identical non-JSON text in both arms. Local structural checks found no complete JSON code fence, parseable embedded JSON container or think/tool-call wrapper. The original HTTP response schema was not retained, so format compliance cannot be inferred. This is a shared format observation, not an observed candidate-specific response difference.

**Manual contextual semantic review remains incomplete.** Automatic privacy review rejected printing private inputs/generations into the tool transcript. No bypass was attempted. The permitted checks were deterministic local comparisons and format metadata; task fulfillment, factual correctness, attribution, continuity and requested-format compliance were not assessed. Exact preservation of these three outputs is supported; general semantic quality is not certified. Generation token-ID arrays were empty, so no generation-token-ID or logit equivalence claim is made.

The sanitized receipt is `BASE/private/replay-review-20261213T221949Z-public.json`, SHA256 `5077342b444dcb064d2d14df2cc4b3d7d3c59b4cc28f0df5706673fd97e93bec`. It contains only counts, hashes, verdicts and limitations. The detailed review boundary remains in the adjacent private Markdown file. Raw inputs, generations and private measurements remain outside git/shared packaging.

## Remaining acceptance gaps

- The recurrent rollback assertion fails in both libraries. Later partial/dirty/multi-sequence native stages were not reached. Overall component acceptance is not a pass.
- Production-size allocation with a short prefix does not prove full 64K live state or context-shift correctness. Root's separate actual near-capacity/server state tests provide different evidence.
- The fragmented test verifies restoration and one decode, not equality with reference logits.
- Component rollback compares logits on its bounded fixtures; it does not simulate Runtime compaction, canonical-memory publication or long-running live scheduling.
- The native template/parser/tokenizer comparison passed its four synthetic fixtures; untested message structures and broader conversational quality remain outside that result.
- Private historical inputs prove actual recorded message arrays, not the original response schema/tools envelope, original physical slot cache or organic-user origin.
- Full model/projector server load plus text replay preserves vision configuration but does not test image comprehension.
- No cache restore into a newer live production slot is authorized by these tests. Service recovery and preservation of opaque snapshots remain the reviewed guard's responsibility.

## Pre-execution checks performed by this agent

Syntax compiled without bytecode writes. All three component test sources match the pinned baseline exactly. Both expected library directories contain CUDA/llama libraries. An attempted unleased component runner invocation was rejected before output-directory creation. Synthetic template JSON parsed successfully. Private replay passed mocked success and exception-cleanup paths, including restoration of the common request adapter. No GPU process, production HTTP request, service mutation or model inference was performed by this agent.

After the reporting correction, a short CPU-only preflight verified syntax/regexes, continuation through all six mocked cases when native assertions fail, final exit 1 for a failed suite, and immediate abort for a mocked infrastructure failure. All three native sources still matched the pinned baseline. The frozen corrected runner SHA256 is `e7e121e21f169e8ad56f4df1ecc741e90ec7e0de128fe7160b45dc0a46117e01`.
