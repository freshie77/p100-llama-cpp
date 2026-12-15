# Combined primary qualification — 2026-12-14
Engine 9c6f45a61aa63422bfe056b603702490f50e6c89 retains Astra c24b1d2 and Pro 73d1432 changes. Build and scheduler policy unit test pass. Both scheduler modes retained; no production deployment.
Evidence: ../../qwen35-9b-astra63-20261213/runs/combined-20261214-{a,b,c} (relative to qualification directory). Run b: matched arrivals 275/675/1075 ms; median TTFT Astra 2117 ms, combined static 2113 ms, adaptive 942 ms. Compaction 20.08 vs 26.43 s. Foreground IDs identical; adaptive background IDs differ, quality not yet qualified. HTTP rewind and restore append parity 2/2 each. Production restored with both snapshots, 42/41 smoke, secondary unchanged.
Run c launched: dualpausevision-60000. Pending completion and restoration. Next: compare deep incremental, behavioral compaction, native rollback, and scheduler aging interaction. Pro head dispatch precedes Astra head when both enabled; no additive speed claim. Existing aging branch is skipped when budget enabled; fix and requalify before deployment. Preserve original histories and immutable archives.

2026-12-14 follow-up qualification:
- Combined build 57 rebuilt after fixing an integration issue: adaptive prefill budget previously bypassed the existing aged-maintenance quantum because it was an else-if. The age quantum now applies independently and the stricter limit wins. Build succeeded; scheduler policy unit test passed.
- Three matched static vs adaptive concurrent runs after the fix: static median foreground TTFT 2113 ms / background 20.06 s; adaptive 877 ms / 26.39 s. Adaptive TTFT 58.5% lower, background 31.6% slower. Foreground outputs identical; foreground completed first in all runs.
- Two 60K incremental repetitions: 128/512/1024/2048 fresh append throughput 386.4/529.9/565.3/593.5 tokens/s median; cached 60K prefix excluded from throughput.
- Two 60K dual-context repetitions passed warm sister adoption: 60K cache reused, 512 fresh at 968-970 ms; follow-up 60,543 cached +129 fresh at 417-419 ms; primary remained resident, no state copy.
- Static deep 60K pause/resume + vision passed, including full 2,178,889,280-byte state bitwise parity and unchanged sister state after vision.
- Adaptive deep state is not bitwise identical (92,024,520/2,178,889,280 serialized bytes differ). Same outputs across pause/uninterrupted run; restored states yielded identical 128-token and 512-token continuations. Top-20 first-token probability sets overlap 20/20, same top-1, mean abs common logprob delta 0.0403, max 0.1412; top-1 logprob delta 0.000049.
- Production restored and verified after each run; current primary service and secondary 2B/ASR health verified. No production deployment.
See REPORT.md and run directories listed there.


2026-12-14 adaptive budget tuning:
- Swept actual adaptive slice targets 1000/1500/2000/2500 ms, three matched concurrent trials each, after the scheduler-aging fix. Updated the estimate scale from 800 to 1000 so the setting represents actual milliseconds, and expanded the validated target range to 3000 ms.
- Selected 2000 ms for the combined experimental variant: short-workload median foreground TTFT 1427 ms vs 2113 ms static; background 21.65 s vs 20.06 s. The 1000 ms target was 1057 ms / 22.79 s; 1500 ms 1115 ms / 22.84 s; 2500 ms 1713 ms / 21.05 s. All foreground output IDs matched.
- Ran three 512-token background maintenance-generation trials: static median foreground TTFT 2116 ms and background completion 29.69 s; adaptive 2000 ms 1432 ms and 31.18 s. Foreground IDs identical, background generation 49.87-49.88 t/s. Background text/token sequences vary with batch geometry, but all six summaries retained Cedar=Amber, Willow=Violet, 531 records, and original-report/correction facts.
- Exact helper scripts and full JSONL evidence retained in qualification/harness/, qualification/PREFILL_BUDGET_SWEEP.md, and runs combined-20261214-m / -n.
- Proposed experimental default: 2000 ms. No production deployment. Primary 9B and secondary 2B services restored and healthy after supervised runs.

Owner decision: use 1000 ms for integrated qualification, prioritizing foreground latency; revisit only if actual sister compaction backlog warrants it. Supersedes the 2000 ms experimental selection. Production unchanged pending integrated qualification.

Cutover attempts: broker manifest mismatch corrected with matching source hash and immutable release manifest; second and third attempts broker started successfully but Runtime DMP port not ready within probe deadline (60s). Automatic rollback invoked. Need verify original Runtime DMP readiness before retry; health port 8766 belongs to separate andrew.service, not DMP.
