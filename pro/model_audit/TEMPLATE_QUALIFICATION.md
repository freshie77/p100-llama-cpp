# Exact template and tokenizer parity

These helpers qualify the unchanged production template and vocabulary through two paths. They are separate from GPU inference performance. The fixture is wholly synthetic; it does not contain Runtime history.

## Source contract verified

The OAI parser in common/chat.cpp accepts a tool call's function.arguments as either a JSON object or a JSON string. It serializes nonstrings into the internal call representation. For this template, the supports_object_arguments workaround parses that representation back into an object before Jinja rendering. The native helper therefore tests both accepted inputs and requires identical complete rendered prompts and token arrays.

The production template has three deliberate custom behaviors:

- Later system rows are retained in their original conversational order.
- With enable_thinking=false, historical assistant think text is retained inside its wrapper, and the generation prefix contains an empty, closed think block.
- With andrew_append_tools=true, the template suppresses its tools-definition header. Existing tool calls and results still render. With the flag false, exactly one tools header appears.

Both append-tools settings are tested, including the actual tool arguments and result. The dummy tool is never invoked. The input is formatted only.

The /apply-template endpoint calls the same oaicompat_chat_params_parse path as native chat completion, without inference. /tokenize with add_special=false and parse_special=true matches the intended no-BOS, special-token-aware CLI call.

The tokenize example sets parse_special=true by default in common/arg.cpp. Its parser exposes --no-parse-special, but the positive --parse-special flag is registered only for the imatrix example in this revision. Do not add that unsupported positive flag to this runner.

## Bounded CPU check

Run after timed GPU work has finished, so CPU activity does not contaminate a comparison:

    timeout --signal=TERM --kill-after=5s 360s \
      python3 pro/model_audit/template_qualification.py \
      --out /mnt/archive-disks/disk13/andrew-runtime-storage/engineering/workspaces/qwen35-9b-pro-20261213/private/template-parity-01

Use the existing supervised andrew-workload process wrapper, with nice/ionice, for the actual invocation. The output directory must be new, inside PRO storage and outside the Git checkout.

The runner sets CUDA_VISIBLE_DEVICES to the empty string and OMP_NUM_THREADS=1, clears inherited inference overrides, and uses the same test executables under original-production and candidate library directories. It verifies ldd resolves every llama/ggml library into the selected directory. It also proves the renderer, tokenizer, vocabulary and common chat source are unchanged from the pinned production commit.

Each render/tokenize child has a 30-second limit and is terminated and reaped on interruption. llama-tokenize loads only vocabulary metadata; no model weights or generation are involved. The runner captures the exact executable hashes, argv, library resolution, logs and observed output.

Acceptance requires the semantic rendering checks and equality of complete rendered bytes, complete token-output bytes and parsed token-ID arrays across original and candidate libraries. This is preservation against the actual installed baseline, not an external Hugging Face golden-tokenizer test.

## Native server helper

On a guarded, already-loaded private native server:

    from model_audit.template_checks import check_native
    check_native(args.port, run_dir)

Call this after the measured corpus and before the server shuts down. Putting it before measurements would warm the template/tokenizer and change the frozen shared cold-request definition.

The helper refuses production ports 8094/8095, requires the live root-owned GPU lease, verifies the production template hash and writes only under the private run directory. It makes formatting/tokenization requests; it performs no generation, image processing, tool execution or Runtime writes.

For each append-tools setting it renders and tokenizes both object and string tool-argument forms. It saves full synthetic prompt bytes and token arrays as well as hashes and assertions. Its own source and fixture are copied into the result directory.

An optional cpu_reference argument can point at the completed CPU output directory. If supplied, the helper additionally requires exact native prompt/token equality with that directory's original-library direct-Jinja output. A failure is preserved explicitly and must be investigated; it is not silently weakened.

## Compare native variants

    python3 pro/model_audit/compare_native_templates.py \
      BASELINE_RUN/template-check CANDIDATE_RUN/template-check \
      --output PRIVATE_RESULT/native-template-comparison.json

This read-only comparator requires both native receipts to be complete and successful, requires identical template/fixture hashes and compares the full prompt bytes and complete token-ID arrays for all four cases. It returns nonzero on disagreement.

## Review of adjacent runners

The private actual-input replay runner already limits the slice value to 0..1000 ms, matching the engine. It continues to pin the exact message arrays, and it preserves the documented limit that the original HTTP schema/tools/sampling envelope was not retained. Its final JSON-validity and hash checks do not alone establish semantic correctness.

No new blocking defect was identified in the component state runner. Its original/candidate distinction is runtime-linked backend libraries under the same unchanged test executable, with actual process maps checked. The limited-size rollback and three-sequence fragmentation fixtures remain component tests; they are not production-capacity or production-slot-count claims.

The frozen common SSE reader requires nonempty textual content. Private replay of a valid response containing only native tool-call deltas or reasoning deltas would therefore require explicit diagnosis of the reader before calling it a model failure. The current replay intentionally omits the unavailable original tools envelope; this is a scope limit, not a reason to silently reinterpret a tool call as ordinary content.

## Preflight status

The three new helper files compile as Python source. Their interface and rendering assertions were checked against the inspected native parser and production template. No binary execution, GPU work, service action or HTTP request was performed by this helper-authoring task. Actual CPU and private-native receipts are required before reporting these checks as passed.
