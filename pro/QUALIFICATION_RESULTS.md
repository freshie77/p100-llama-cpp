# Final native state, capacity and template qualification

Session `20261213T221426Z-state-capacity-final` completed an original-production run followed by a final PRO candidate run on the primary Tesla P100. Both produced all 18 expected measurement/event rows, completed normally, and restored the original primary with verified identity, protected-process continuity and the synthetic two-turn SSE check. This is functional qualification with one observation per variant. The repeated performance headline remains the earlier `67becc5` combined ABBA experiment.

The final candidate was rebuilt from engine commit `73d14323540f425d84cc4fecbc9673212c985a79`, including the metadata compatibility correction. Its exact build/native receipts are included. [Analysis JSON](results/completed/20261213T221426Z-state-capacity-final/qualification-summary.json), [recovery](results/completed/20261213T221426Z-state-capacity-final/recovery.json), [analyzer](analyze_qualification.py).

## Retained model and capacity

Both native servers retained the exact production model, 131072 total context, two 65536-token slots, 4096 batch / 2048 microbatch, F16 K/V caches, cognitive scheduling, zero recurrent context checkpoints and the original GPU vision projector. The candidate additionally used the selected 1000 ms background-prefill target and BF16-head specialization. The public fixture/source hashes are retained in the package.

| Actual capacity check | Original production | Final candidate | Meaning |
| --- | ---: | ---: | --- |
| Fresh tokens in near-capacity prompt | 64011 | 64011 | Actual native inference, not a reservation estimate |
| Forced output tokens | 32 | 32 | Full token-ID arrays and text are identical |
| Native prompt time, seconds | 91.438240 | 91.665388 | One observation each; no ingestion speedup claim |
| End-to-end time, seconds | 92.206015 | 92.429025 | Single functional run, not a repeated timing estimate |
| Prompt batches | 32 | 32 | Foreground microbatch policy retained |
| Oversized request | 65540 tokens rejected, HTTP 400 | Same | Exceeds the 65536-token slot limit |
| Inference immediately after rejection | Passed | Passed | Each returned the expected arithmetic answer |

The successful request uses 64011 prompt tokens and 32 generated tokens in one slot. It does not fill both slots simultaneously and does not test every possible sequence at the boundary. The oversized error was the expected context-size error, followed by successful inference in the same server process. These observations support retained configured capacity and graceful rejection for the tested requests.

## State and explicit pause/resume

Each variant saved a 41-token native state, generated a follow-up, replaced the slot with a distractor, restored the saved state, and replayed the identical follow-up request. The save/restore metadata records 54036440 bytes in each variant. The full replayed text equals the earlier continuation; the replay uses 41 cached and 32 fresh prompt tokens. Baseline save/restore took 35.629/19.823 ms and candidate save/restore 37.900/20.326 ms. These are single operation observations, not stable throughput estimates.

Each variant also acknowledged an explicit background pause, completed the foreground arithmetic request while paused, resumed background work, and finished the same background text as its unpaused reference. Pause acknowledgement was 462.325 ms for the original and 424.615 ms for the candidate. Background completion is slower under bounded scheduling: the paused request took 9.434 versus 14.699 seconds, and the unpaused reference 8.970 versus 12.028 seconds. Preserving the output and foreground priority does not remove that measured scheduling cost.

The opaque snapshot itself is excluded from published evidence. A successful native HTTP snapshot round trip does not establish every lower-level rollback, partial-state or fragmented-cache property. The earlier `20261213T221815Z-state-components` attempt failed original-baseline rollback before candidate execution and remains preserved. The final six-case comparison `20261213T222435Z-state-components-final` then reproduced the first pending-rollback full-checkpoint assertion failure in both library variants; save/load and fragmented restore passed in both. Later partial/dirty/multi-sequence rollback stages were not reached. This successful HTTP session does not remove that unresolved integration blocker. [Final component diagnosis](STATE_COMPONENT_RESULTS.md).

## Reversed slot roles

The fixed shared qualification source remains unchanged. A separately captured synthetic addon used the same shared 224-note compaction input and arithmetic foreground prompt, with background on slot 0 and foreground on slot 1. Both streams completed, the foreground returned `42`, and foreground completion occurred before background completion in both variants. The per-run `qualification-addons.py` snapshots preserve the exact addon source.

The single-run foreground TTFT observations were 1816.386 ms for the original and 312.321 ms for the candidate; background completion was 5.496 and 7.191 seconds respectively. These numbers are functional diagnostics and are excluded from the common cross-experiment timing ranking. The candidate background answer adds the semantically equivalent word `back`, producing 25 rather than 24 tokens. Ten of the eleven generated-output case pairs are exact text matches; all finish reasons, fresh prompt counts and cached prompt counts match. The sole generated-count difference is that compaction answer.

## Native template and tokenizer parity

The synthetic fixture includes an initial system message, a later system row, a prior reasoning span, a tool call, a tool result and the final user request. It does not contain a private Runtime foundation. Both append-tools modes were checked with object and string tool-call argument representations.

| Native comparison | Rendered bytes | Token count | Original versus candidate |
| --- | ---: | ---: | --- |
| Append tools, object arguments | 788 | 169 | Complete rendered bytes and token-ID arrays equal |
| Append tools, string arguments | 788 | 169 | Complete rendered bytes and token-ID arrays equal |
| No append tools, object arguments | 1936 | 439 | Complete rendered bytes and token-ID arrays equal |
| No append tools, string arguments | 1936 | 439 | Complete rendered bytes and token-ID arrays equal |

Both servers also passed the fixture's message ordering, system-row retention, tool-definition/call/result and reasoning-prefix checks. The native-template receipt has `cpu_reference=null`; these four comparisons establish parity between the actual original and candidate server render/tokenize endpoints, not an unperformed CPU-to-server reference comparison. The nested fixture, checker, rendered strings, token arrays and results are packaged only after validating the reviewed fixture hash `38df5e4c3591759ca681dad15368d9c9b7779072cfd99b05c56feadf6dcaa8cd`. [Complete comparison](results/completed/20261213T221426Z-state-capacity-final/native-template-comparison.json).

## Final native build identity and compatibility

The candidate's live `/props.inference_backend_revision` exactly matches the generated native manifest's `server_context_sha256`: `1b474faeb5810a7f5ee082b49bf802c7b4a94452357735c2095b8b7dfd9e4145`. The manifest SHA256 is `cc2c94c251f26cd9d7fc12abccac8d224a43bdb19a86b37e21050b46e65ded6f`. The original and final candidate advertise identical nine-key `inference_state_features` maps; the optional bounded-prefill setting remains a configuration field.

The manifest records the actual qualified engine, complete engine-tree identity, toolchain and all native bundle artifacts. It does not claim that every helper was freshly recompiled, and this session does not relabel the earlier `67becc5` performance timings. It also does not constitute deployment through the live Runtime broker or an actual auxiliary transfer: the configured-auxiliary metadata contract was checked, while the observed broker's auxiliary URL was empty. [Native identity receipt](results/completed/20261213T221426Z-state-capacity-final/results/00-candidate-qualify/native-build-identity.json), [manifest](results/completed/20261213T221426Z-state-capacity-final/results/candidate-native-build-manifest.json), [Runtime contract audit](RUNTIME_INTEGRATION_CONTRACT.md). A separately sealed [property-compatibility supplement](results/supplemental/20261213T221426Z-state-capacity-final-runtime-properties/runtime-property-compatibility.json) verifies the remaining static properties, generation defaults and both slot configurations, and explains the expected build, process-instance and generated media-marker differences. Its 40 input hashes link it to the original receipts without changing their sealed package.

## Resource observations

The workload-interval samples showed the same 12353 MiB primary VRAM peak in both variants. Peak process RSS was 1476.66 MiB for the original and 1475.75 MiB for the candidate; loading-inclusive high-water marks were approximately 6911 and 6909 MiB. Mean CPU usage was about one active core in each. Median graphics clock was 1328 MHz and memory clock 715 MHz; samples occasionally showed 1316 MHz graphics. These are 0.5-second samples across the qualification workload, including the long prompt, and may miss short peaks. No energy-efficiency claim follows from the average power readings. [Resource distributions](results/completed/20261213T221426Z-state-capacity-final/resources-summary.json).

## Reproduction of analysis

```bash
python3 pro/analyze_qualification.py ../sessions/20261213T221426Z-state-capacity-final/results \
  --output ../sessions/20261213T221426Z-state-capacity-final/qualification-summary.json
```

This command only reads the completed public results. Actual inference uses the corrected supervised launcher under the shared primary-GPU lock. Identical warmed production caches are not claimed to have been restored. The final independent host audit nevertheless verified original-service and protected-process restoration. Private replay preserved all three complete outputs, while manual contextual semantic review remains incomplete because automatic approval review blocked raw private-content disclosure. The shared component-level rollback failure remains unresolved. These limits are recorded in the final engineering report.
