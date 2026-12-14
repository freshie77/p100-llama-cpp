# Astra P100 prefill optimization: active checkpoint

## Objective and authorization

Continue the existing experiment/qwen35-9b-astra63-20261213 branch in this workspace. This phase prioritizes incremental prefill against large native resident histories as strongly as cold startup ingestion. Keep the exact Defiant Fable Q4_K_M weights, two independent65536-token contexts, FP16 KV, FP32 recurrent state, vision, native pause/resume, sister adoption, foreground priority and Runtime/broker interfaces. Do not merge or deploy. The user explicitly authorized isolated implementation, controlled primary-service interruptions, commit and push.

Workspace: /mnt/archive-disks/disk13/andrew-runtime-storage/engineering/qwen35-9b-astra63-20261213
Source: src. Remote: owner -> git@github.com:freshie77/p100-llama-cpp.git.
Original production: /mnt/archive-disks/disk13/andrew-runtime-storage/unified-p100-resident-e9fcc42/bin.
Original service: andrew-qwen35-9b-only.service, port8094, primary PCI04:00 UUID GPU-84d9e89a-352f-b30b-a38e-b82ba39c74ab.
Previous candidate: build-final/bin. Do not inspect the independent collaborator's implementation or results.

## Supervision and recovery

Only astra63/prefill_session.sh acquires hardware through shared /run/lock/andrew-qwen35-9b-p100-0400.lock. Never unlink the lock. Each lease uses a bounded12-minute systemd unit with independent ExecStopPost recovery, private port18963, original production snapshots and finally restoration. Completed leases verify original binary/config,42 then41 native conversation, entry snapshot counts/bytes, and unchanged secondary GPU clients. Current entry states have been0/81tokens; never impose historical snapshots over newer work.

Use absolute /usr/local/bin/andrew-workload with process_start. The guard occasionally fails its du check if another temporary directory disappears; record that setup failure and retry with a new run ID. Do not bypass it. Put clean artifact redirection inside the guard's child shell. Native timeout520s; server helper timeout560s. Split sessions well below12minutes.

## Current build and queue

Build07 succeeded: process9ed5516a11e54247b7ac50b5247bce06.
Immutable build-prefill-pipe01: manifest3ec911d4ca347ab31e3fbac2e0d69e430bc0914c002445db6a13544755125f1b.
Earlier immutable snapshots: nn01, safe01, pair01, stream01(build05), bulk01(build06). Do not overwrite snapshots or historical helper binaries.

Current supervised queue:
- prefill-tail01 /ec3d6c357458407ca6187d399cea9d39: unshaped4096 and2048 supplemental tails,2reps each.
- prefill-tail02 /0b9d2c176f194e82b7a8f9f74d4ac87e: shape1 andshape3 supplemental tails,2reps each.
- prefill-basestate02 /0755f21ff24d4f7a988bf3524865a62c: finalprod8Krep; prod/previous8Kchains, concurrency anddual32K.
- prefill-longcontrol01 /7782a41bb3ef483ab8221431f8a93648 completed/restored: original native two60K contexts and actual image baseline.
- prefill-lookahead01 /1d971cdaefcd4a25ac31f1e381fdc900 completed/restored: independent attention scheduling experiment.

prefill-basestate01 was cancelled while only waiting for flock; its unit was verified not-found and no service/GPU action occurred. It is replaced by basestate02. prodlongstate01 failed the storage guard before creating a run directory or acquiring hardware; retry later as prodlongstate02. Preserve setup-failure and queue-reordering receipts.

## Implemented and qualified paths

- Parallel GDN Q/K normalization and gate preparation, preserving sequential FP32 recurrent arithmetic.120 actual-shape cases passed bitwise; integrated contribution under1%, matching its small profile share.
- FFN intermediate/activation reuse; exact Q4/Q6 dequantization with transposition; model/SM60-specific dense GEMM dispatch; paired gate/up projections at measured shapes; exact129 and4096 dispatch additions.
- QK batching, score reuse with corrected max/sum shared scratch, four independent ordinary PV GEMMs on owned streams. Each PV already merges four query heads within one KV group; there are four groups per tile.
- Optional exact4096-query attention path. All tested isolated long/ragged/4096 shapes match original bitwise.
- Context-owned activation cache, RMS alias guard, and corrected recurrent/convolution history. Unchanged native rollback now passes, including27 full-logit and14 logical R/S comparisons, divergent branches and byte-exact full/partial/dirty checkpoints. Old failures remain recorded. See ROLLBACK_CHECKPOINT.md.
- Optional maintenance-only cap2048 is independent of larger foreground admissions.

Build07 adds optional server admission masks under ANDREW_GP100_PREFILL_SHAPE:
1 splits remaining2049..4095 into2048 plus remainder;3 additionally splits513/1025 into512/1024 plus1. Only solo foreground, ub4096, dual scheduler, empty batch, splittable non-media current chunks are affected. Full4096 batches remain unrestricted. These are deliberate geometry changes, still under qualification.
The separate prefill-logits-shaped helper reproduces declared schedules with actual decode_chunks records. Default helper behavior and historical executable are unchanged.

QK lookahead overlaps the next KV chunk's QK with current streamed PV without new buffers or changed accumulation order. Its12 isolated cases passed bitwise. It regressed q128 about1.5-2.9% and improved q512/1024 attention about1.5-3.2%. Leave it OFF in the selected preset unless later integrated evidence warrants it; it demonstrates diminishing returns, not a new large engine gain.

## Actual results

Original and previous cold matrices,3reps each, are complete. WeightedTPS at512/1024/2048/4096/8192/16384/32768/64000:
production661.308/675.223/914.789/912.348/897.384/863.643/800.132/698.930;
previous662.063/678.048/912.989/911.980/896.919/862.922/799.115/698.663.
Exact fresh counts, zero cache, identical output IDs/text. baseline_cold_3rep.json.

Strict incremental baselines are complete except one production8K repetition, queued above. Historical prod8K lacks recorded library fingerprints and remains supplementary rather than silently merged.

V5 ub4096 screens: cold8K979.634/978.431TPS, cold64K769.619TPS. Generation is context-dependent: approximately50short,43at60K.
60K fixed-depth fresh128/512/1024/2048:387.226/527.403/564.531/592.836TPS, vs production292.096/432.130/450.174/557.003. All requests and output IDs/text match.
Actual uninterrupted chain uses fresh128/513/1025/2049, not nominal128/512/1024/2048. At resident61759, actual2049 took3494.158ms underub2048 versus3795.558ms underub4096 (+8.626%). This is why admission shaping is being tested.
Both chain lineages retained all outputs:3712 introduced,3715 fresh including3 pending tokens,242621 cached tokens excluded from throughput, no restores or old-prefix ingestion.

V5 native irregular comparisons match production bitwise at the SAME geometry:24captures,5959680logits,24recurrent hashes and4full-state hashes at both ub2048 andub4096.
Changing geometry2048->4096 changes states/logits: largest recorded ragged maxAbs4.36393 and KL1.051e-5; all sampled argmax same. Production4096 controls match V4/V5 bitwise, isolating those differences to existing batch arithmetic. Do not claim cross-geometry bitwise or broad behavioral equivalence.
Behavioral tasks retain production10/12 with the same two arithmetic errors.

V5u4 completed concurrent foreground/background cases and native warm sister adoption with two60K histories. Actual image probe answered red while sister stayed resident. Maximum observed VRAM13657MiB, sampled every200ms. Final full-state pause/vision helper adds stronger byte-exact sister checks; it is implemented but not GPU-run yet.

Completed v4 profiles: cold8K dense union6954.166ms of8683.748ms native,16.300TFLOP/s. At60K+2048 dense1741.013ms, attention1310.789ms of3474.601ms. Use interval unions for concurrent kernels; summed durations exceed elapsed time. Legacy hardware counters fail under installed R580/CUDA12.9: no measured HBM bandwidth/dynamicoccupancy claim.

## Evidence and remaining work

Immutable controls archive: astra63/prefill_evidence/phase2-controls-v1; manifest4d4ebb706a8bfabba5c7024f5aa1b3f469d8916b0cf2854f5787d8dc1966121f.27 restored sessions,837 raw files verified,6.53MiB tracked; large states/logits/models remain external and hashed.14 failed native exits preserved. The original vision-helper empty-slot setup failure is preserved; corrected standalone vision now seeds128sister tokens and passed on production.

Finish tail-strategy selection, same-schedule native numerical controls, finalcold8lengths andincremental4x4 three-rep matrix, finalchains8K/60K, dual32K/60K, concurrent3, and explicit native pause/resume with full-state reference plus image check. Use prefill_pause_vision.py dualpausevision-60000 with frozen dual measurements followed by qualification-only controls. Keep those extra rows and supplemental tails out of standard throughput aggregates.

Then run final operation profiles, archive final raw evidence, write exact selected preset/reproduction/results, commit/push this branch, verify remote hash and original production restoration. No merge or deployment. Keep computational gains, cached reuse, and avoided request transport distinct; existing maintenance tail transport avoids about60ms/324kB at60K but eliminates zero already-cached ingestion tokens.
