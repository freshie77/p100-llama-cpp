# PRO evidence packages

[index.json](index.json) inventories the selected sessions. Each session directory contains an `evidence-manifest.json` recording every copied/derived artifact's byte count, SHA256, original source hash and any transformation. A session's completion flag records execution of that session; it is not a general acceptance verdict. Configuration-control packages also record completed and failed subcases: the original-binary sweep completed its plan with 12 successful configurations and one explicit placement failure. Use the final [engineering report](../REPORT.md) and its explicit scope/limitations.

- `completed/` contains fully executed, recovered benchmark sessions.
- `partial/` contains interrupted attempts and unsuccessful qualification, explicitly separated from successful comparisons. The final component suite records `execution_complete=true` but `acceptance_passed=false`: all six processes ran, four passed and both rollback cases failed. Earlier baseline-only observations cannot establish a candidate improvement. The original queued-cancellation incident is explicitly marked `manual_after_supervision_failure`.
- `supervision/` has a separate [catalogue](supervision/index.json) for controlled SIGKILL and queued-cancellation proofs. These record `test_passed=true` and `performance_benchmark=false`, preserving their different purpose.
- `supplemental/` attaches reviewed posthoc analyses to a sealed session by its original manifest hash. The native property-compatibility receipt and final independent host audit are such supplements; original session packages remain unchanged. The audit binds the first captured production state to the final verified recovery without stopping services or issuing new inference.
- Actual opaque native snapshots, state binaries, private captured inputs and private generated content stay outside this repository.

The original fixed corpus file contains additional conversation/memory metadata that `common.py` does not consume. Packages include only `results/used-prompts.json`: the exact five `cases[*].prompt` strings in their original order, the full original file's SHA256, and the canonical consumed-list SHA256. Unused metadata is omitted. The history questions have no Runtime foundation in this shared native workload; generated answers are model outputs for numerical comparison, not verified facts about those histories. The original full corpus remains in the authorized host environment for exact host-side reproduction.

Host before/after receipts include executable/configuration/library fingerprints, selected environment and service state, GPU/protected-process identities and scalar slot counts. Host argv is fingerprinted. Synthetic recovery conversations retain expected fixture text, hashes, timings and pass/fail results; no arbitrary native output is copied. Snapshot receipts contain only slot counts, sizes, hashes and save timings. They do not mean the opaque cache was automatically restored.

Native template artifacts are included only for the reviewed synthetic fixture hash; no private Runtime foundation is part of that fixture. The native manifest, live identity receipt and captured reversed-role addon source are also allowlisted.

The collector requires terminal, verified production-service recovery and refuses unknown public workload modes/cases. It performs all package validation before writing, preserves existing evidence bytes, and refuses changed existing manifests. The private replay package contains exactly three approved public metadata artifacts: summary, recorded method/recovery settings, and the structural-review receipt. It proves three complete output-byte matches; manual contextual semantic review is explicitly incomplete after automatic privacy review rejected a raw-content read. All raw private logs, measurements, inputs, generated text and private review notes are excluded.

Generate any desired summaries before sealing a new session, then collect it:

```bash
python3 pro/analyze_resources.py ../sessions/SESSION/results \
  --output ../sessions/SESSION/resources-summary.json
python3 pro/collect_results.py SESSION
```

Use `--partial SESSION` for an intentionally incomplete attempt and `--dry-run` to validate without writing. If manual recovery followed a supervision defect, also pass `--manual-recovery SESSION`; verified final service state must not be mislabeled as automatic recovery. Package the corrected live supervisor proofs with `pro/collect_supervision.py`, which filters raw conversation text and publishes only selected service/process, lifecycle, hash and synthetic-fixture metadata. If analytical methods change, retain old results and publish a separately reviewed version instead of silently rewriting a sealed package. The private original session directories remain the authoritative raw records on rescue2.
