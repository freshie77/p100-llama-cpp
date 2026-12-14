# Recurrent rollback and RMS alias checkpoint

This is an experimental source checkpoint. Parent owns all GPU sessions, builds, service control and production recovery. Original tests are unchanged. No production deployment was performed.

## Observed results

- Production and prior engines initially failed the unchanged native rollback test at the first full checkpoint restore. GP100 activation conversion scratch was process-global by device and numeric stream index, although independent CUDA backend contexts own different nonblocking streams with the same numeric indices.
- The implemented ownership correction keeps activation scratch in each backend context and frees it with that context. It adds no inference synchronization and retains the cache-disable ablation.
- Production with GGML_CUDA_GP100_NO_ACT_CACHE=1 passed full and partial comparisons, then failed dirty restore at position 6, token 0: 8.24747 versus 7.48226. This flag also disables normalization fusions, so it is not a storage-only ablation.
- The detailed history diagnostic in runs/prefill-kernels04/03-prodnoacthist-rollbackdiag/results.jsonl proved that second rollback corrupted all 24 convolution R rows. Their largest absolute element difference was 39.4910736. S rows happened to equal the original checkpoint in this identical-token return-to-the-original-position case.
- Partial save/load faithfully copied that corrupted state. Dirty restore reproduced the original 52,888,508-byte checkpoint exactly, and its 744,960 replay logits matched the first replay bitwise. The unchanged test had overwritten its reference during partial replay. Position 6 differed in all 248,320 logits, with maximum absolute difference 10.3412814.
- Safe01, containing the context-owned scratch correction but old history code, passed first restore but failed partial replay at position 6, token 0: 8.23579 versus 8.23678. Its environment included the prior output-head flag. The output-head kernel has only block-local shared reduction storage and no process-global scratch.
- Pair01, containing the first rolling-history implementation, aborted in both original and diagnostic tests before completing the first decode: ggml-backend.cpp:196 GGML_ASSERT(buffer), from llm_graph_input_mem_hybrid::set_input. This was a new input-plumbing bug, not a numerical test result.

## Current source corrections

The rolling-history path is restricted to Qwen3.5 with n_rs_seq > 0. Before any overwrite, it gathers prior logical R/S planes, including pending per-sequence rollback offsets. After T new tokens, old logical snapshot j moves to slot T+j; the recurrent and convolution writers populate only newly produced states. Moved inactive cells preserve their full history.

Per-sequence valid-history depth bounds accepted rollback. Native sequence checkpoints keep their existing byte format and still serialize only the logical current state; loading one resets historical depth to zero. The rs0 graph follows the existing path.

The Pair01 plumbing failure arose because the new graph consumes s_copy_history while the legacy s_copy leaf is unused and therefore unallocated. The corrected recurrent setter writes the allocated history tensor directly. Its first n_rs entries are the base source indices; the remaining entries expand those indices by snapshot plane.

The audit also found three duplicated hybrid setters that bypassed the recurrent setter. All three now refresh the recurrent memory-context pointer and delegate to the corrected setter. Hybrid graph-reuse checks include expanded-history shape and per-sequence token count. No remaining direct legacy s_copy data/buffer accesses were found outside the corrected common setter.

A separate inherited RMS alias hazard is fixed in mmvq-gp100.cu. The specialized GP100 norm kernel uses multiple blocks, each reading a whole input row before writing its own segment. RMS_NORM and MUL may be allocated in place, and the generic RMS+MUL fusion permits that alias. The host guard now rejects any output/input or output/weight span overlap and falls back to the safe generic one-block norm. Disjoint buffers retain the optimized kernel. No synchronization was added. Optional ANDREW_GP100_TRACE_NORM_ALIAS=1 logs actual guard hits. The standalone test now reproduces this hazard on the actual P100, and the native trace confirms that real final-norm allocations hit the guard. Pair01 aborted before numerical comparison, so the separate contribution of the alias guard to Safe01's partial mismatch was not isolated. The combined Build05 corrections pass the unchanged test and detailed history diagnostic.

## Ready validation artifacts

- ROOT/rollback-diagnostic, compiled from astra63/rollback-diagnostic.cpp. It does not read new private fields and remains runnable with original/prior libraries.
- ANDREW_ROLLBACK_HISTORY=1 retains first and partial references independently.
- ANDREW_ROLLBACK_BRANCH=1 tests alternate branch tokens, rollback offsets 1/3/5 after five individual appends, and a 3+2-token chunk case. It also checks rejection of rollback before any new token after current-state restore.
- ROOT/rms-alias-check, compiled from actual source kernels by astra63/compile-rms-alias-check.sh. It compares disjoint, unguarded alias, and guarded fallback output at K4096 and 1/2/8 rows. A separate, labeled occupancy-constrained launch exposes cross-block ordering without changing kernel arithmetic.
- Original tests/test-recurrent-state-rollback.cpp and all original thresholds remain untouched.

## Validated Build05 evidence

The immutable engine snapshot is build-prefill-stream01, manifest ac8cb27a35b9914297ea75091851fcebefce6c13a1fd5a13453460547d8e2852. All three checks below ran on the actual primary Tesla P100 in the parent's supervised prefill-stream01 session. Each corresponding exit.json records returncode 0. All earlier failures and their raw logs remain archived in their original run directories.

### Original unchanged native test

runs/prefill-stream01/01-historyfixed2-native-rollback/native.log reports successful recurrent rollback checkpoint restoration, covering the original full, partial and dirty-context cases. Its original multi-sequence split replay reports maximum logit difference 0, and its sequence-1-only continuation remains independent of sequence 0 with maximum difference 0. No original test or comparison threshold was changed.

The real model trace repeatedly reports `GP100 RMS alias fallback: input=l_out-31 output=h_nextn K=4096 rows=1`. This confirms that the allocator produces the input/output overlap rejected by the new guard.

### Detailed history and divergent-branch diagnostic

runs/prefill-stream01/02-historybranch2-rollbackdiag/results.jsonl ends with original_epsilon_pass=true, history_consistency_pass=true and branch_consistency_pass=true. All 27 full-vocabulary logit comparisons are bitwise equal, with no nonfinite values. All 14 logical R/S comparisons are equal.

- Full save/load/resave is byte-exact: 52,888,508 bytes, hash 7484f2b971c804f1. The pending source and restored destination share logical-state hash d7febeeb9c67bd40. Source decoding does not mutate the other context, and their three subsequent full-vocabulary logit vectors and logical states are identical.
- The second rollback returns exactly to the original logical R/S state; this is the operation that corrupted all 24 convolution rows in the original engine.
- Partial save/load/resave is byte-exact: 52,691,548 bytes, hash 0208289f24a694ad. All three partial-replay logit vectors match the first replay bitwise.
- Loading the original full checkpoint into a dirty context reproduces the original logical state and the same 52,888,508 checkpoint bytes. Its three replay logit vectors match both first and partial replay bitwise.
- After five individual appends using branch-specific tokens, rollback offsets 1, 3 and 5 all return R/S rows bitwise equal to the checkpoint captured at the matching earlier position. Each case then appends three tokens different from the discarded branch; all subsequent full-vocabulary logits remain bitwise equal to the restored reference.
- A separate 3-token then 2-token append case rolls back by 2. Its R/S state and all three divergent continuation logit vectors also match bitwise.

The checkpoint format is unchanged and stores the logical current state, not the full historical snapshot ring. Saving does not discard live history. Loading sets valid historical depth to zero, so the diagnostic correctly observes rollback_without_new_tokens_accepted=false immediately after restore. New decoding rebuilds valid history; the offset-5 case verifies return to the loaded state after five appends. Production n_rs_seq=0 uses the established graph path.

### Standalone RMS alias reproduction

runs/prefill-stream01/00-historyfixed2-rmsaliascheck/results.jsonl tests K4096 with 1, 2 and 8 rows, 30 repetitions per configuration. Every guarded alias run matches the safe generic reference bitwise, and every disjoint run preserves the optimized reference bitwise.

Without added shared memory, the unguarded 8-row kernel fails all 30 runs, with up to 20,992 differing float values and maximum absolute error 0.51401329. This is a natural launch of the existing kernel, not only a constrained demonstration. The occupancy-constrained 2-row launch also fails all 30 unguarded runs, with maximum error 5.05283642; the constrained 8-row launch fails all 30 with maximum error 4.82128549. One-row runs did not reproduce a race on these specific inputs. Generic and specialized reduction orders differed by at most 4.76837158e-7 on the standalone inputs, separately recorded from alias errors.

## Remaining normal-workload qualification

The parent is running the final binary's rs0 resident continuation and performance workloads separately. These rollback results establish state and continuation equivalence within the corrected engine; they do not assert bitwise cross-engine equivalence for all new matrix or attention execution paths. The prefill-logits helper now also accepts optional UBATCH through 8192, retains default 2048 behavior, ingests using actual context batch capacity and records actual batch/microbatch metadata.
