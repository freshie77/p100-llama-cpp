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
