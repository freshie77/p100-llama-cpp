"""Reconcile recorded baseline incremental measurements by exact engine identity.

This is CPU-only artifact analysis. It never schedules inference. Missing
historical library hashes remain a distinct identity; they are not inferred
from the current contents of a production directory.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import prefill_results as results

ROOT = results.ROOT
PROTOCOL_SHA = "7de312ce568bddd78ed052bfa2cea21d5f9be868ae22adf2b5df10071dd079fd"
DEFAULT_BLOCKS = [
    "prefill-incremental01/00-prod-inc-8192",
    "prefill-screen01/00-previous-inc-8192",
    "prefill-nnscreen01/00-previous-inc-8192",
    "prefill-nnlarge01/00-previous-inc-60000",
    "prefill-finalbase02/02-prod-inc-16384",
    "prefill-finalbase02/03-prod-inc-32768",
    "prefill-final-gapinc02/00-prod-inc-8192",
    "prefill-final-gapinc02/01-previous-inc-16384",
    "prefill-final-gapinc02/02-prod-inc-60000",
    "prefill-final-gapinc02/03-previous-inc-32768",
    "prefill-final-gapinc02/04-previous-inc-60000",
]
DEPTHS = (8192, 16384, 32768, 60000)
DELTAS = (128, 512, 1024, 2048)
EXPECTED_CASES = [f"incremental-{depth}-{delta}" for depth in DEPTHS for delta in DELTAS]


def digest_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_args(args):
    args = list(args)
    position = args.index("--slot-save-path")
    args[position + 1] = "<per-block-state-directory>"
    return args


def reconcile(directories):
    aggregate = results.aggregate(directories, ["prod", "previous"])
    assert aggregate["strict_cache_accounting_all_valid"]
    assert not aggregate["skipped_blocks"], aggregate["skipped_blocks"]
    samples = collections.defaultdict(list)
    flags = collections.defaultdict(list)
    arguments = collections.defaultdict(list)
    restorations = {}
    for directory in results.discover(directories):
        block, records = results.load_block(directory)
        assert block["label"] in ("prod", "previous"), block["label"]
        assert block["completed_markers"] == ["incremental-complete"], (directory, block["completed_markers"])
        assert block["protocol_hashes"] == [PROTOCOL_SHA], (directory, block["protocol_hashes"])
        assert not block["engine"]["profiled"], directory
        assert not block["invalid_records"], block["invalid_records"]
        launch = results.read_json(directory / "launch.json")
        flags[block["engine_key"]].append(launch["flags"])
        arguments[block["engine_key"]].append(normalized_args(launch["args"]))
        run = directory.parent
        if str(run) not in restorations:
            restored = results.read_json(run / "restored.json")
            assert restored is not None, ("session restoration not yet recorded", run)
            assert restored["secondary_unchanged"] is True, run
            assert restored["state"]["ActiveState"] == "active" and restored["state"]["SubState"] == "running"
            assert restored["reply"].strip() == "42" and restored["followup"].strip() == "41", run
            restorations[str(run)] = {
                "path": str(run / "restored.json"),
                "sha256": digest_file(run / "restored.json"),
                "secondary_unchanged": True,
                "primary_active": True,
                "probe": restored["reply"],
                "continuity_probe": restored["followup"],
            }
        for row in records:
            assert row["case"] in EXPECTED_CASES, row["case"]
            _, depth, delta = row["case"].split("-")
            assert row["cached_tokens"] == int(depth) and row["fresh_tokens"] == int(delta)
            assert row["generation_tokens"] == 32
            samples[block["engine_key"]].append(dict(row, source_block=str(directory.relative_to(ROOT / "runs"))))
    matrix_rows = []
    for engine in aggregate["engines"]:
        key = engine["engine_key"]
        assert all(item == flags[key][0] for item in flags[key]), ("flags differ within identity", key)
        assert all(item == arguments[key][0] for item in arguments[key]), ("argv differs within identity", key)
        by_case = collections.defaultdict(list)
        for row in samples[key]:
            by_case[row["case"]].append(row)
        balanced = []
        coverage = []
        for case in EXPECTED_CASES:
            rows = sorted(by_case[case], key=lambda row: (row["start_ns"], row["source_block"], row["rep"]))
            chosen = rows[:3]
            assert len({row["request_sha256"] for row in rows}) <= 1, ("request corpus differs", key, case)
            coverage.append({
                "case": case,
                "available_repetitions": len(rows),
                "balanced_selected_repetitions": len(chosen),
                "three_repetitions_complete": len(rows) >= 3,
                "selected_provenance": [{"block": row["source_block"], "rep": row["rep"]} for row in chosen],
                "additional_retained_provenance": [{"block": row["source_block"], "rep": row["rep"]} for row in rows[3:]],
            })
            if chosen:
                balanced.append(dict(case=case, **results.summary(chosen)))
            matrix_rows.extend(dict(engine_key=key, label=engine["labels"][0], **row) for row in rows)
        engine.update(
            library_hashes_recorded=bool(engine["engine"]["libraries"]),
            validated_execution_flags=flags[key][0],
            validated_normalized_args=arguments[key][0],
            coverage=coverage,
            complete_three_repetition_matrix=all(row["three_repetitions_complete"] for row in coverage),
            balanced_three_per_case=balanced,
            individual_samples=samples[key],
        )
    parity = []
    for case in EXPECTED_CASES:
        rows = [row for row in matrix_rows if row["case"] == case]
        parity.append(dict(
            case=case,
            sample_count=len(rows),
            engine_keys=sorted({row["engine_key"] for row in rows}),
            request_sha256s=sorted({row["request_sha256"] for row in rows}),
            output_id_sha256s=sorted({row["ids_sha256"] for row in rows}),
            output_text_sha256s=sorted({row["content_sha256"] for row in rows}),
            request_identical=len({row["request_sha256"] for row in rows}) == 1,
            output_ids_identical=len({row["ids_sha256"] for row in rows}) == 1,
            output_text_identical=len({row["content_sha256"] for row in rows}) == 1,
        ))
    fully_recorded = [engine for engine in aggregate["engines"] if engine["library_hashes_recorded"]]
    aggregate.update(
        scope="Baseline foreground incremental prefill; native actual fresh counts only.",
        source_blocks=[str(path) for path in directories],
        reconciliation_script_sha256=digest_file(Path(__file__)),
        aggregation_script_sha256=digest_file(Path(results.__file__)),
        frozen_protocol_sha256=PROTOCOL_SHA,
        restoration_receipts=list(restorations.values()),
        token_parity_by_case=parity,
        all_token_outputs_identical=all(row["request_identical"] and row["output_ids_identical"]
                                        and row["output_text_identical"] for row in parity),
        fully_recorded_engine_matrices_complete=(
            len(fully_recorded) == 2
            and all(engine["complete_three_repetition_matrix"] for engine in fully_recorded)
        ),
        selection_rule="All available measurements are retained. The balanced subset takes the earliest three completed requests per exact engine/case, ordered by recorded monotonic start time, independent of speed or output. Additional repetitions remain in the all-available aggregates and provenance.",
        historical_identity_note="The earliest production8K capture has the same recorded binary SHA, variant and native configuration but lacks artifacts.json and historical library hashes. It remains a separate identity. Later ANDREW_LOGITS_BACKEND_DIR flags apply to the standalone native driver; no historical library fingerprint is invented.",
    )
    return aggregate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--additional-block", action="append", default=[], type=Path,
                        help="Additional completed baseline block; absolute or relative to project runs/.")
    args = parser.parse_args()
    paths = [ROOT / "runs" / name for name in DEFAULT_BLOCKS]
    paths.extend(path if path.is_absolute() else ROOT / "runs" / path for path in args.additional_block)
    assert len(paths) == len(set(paths)), "duplicate block selection"
    print(json.dumps(reconcile(paths), indent=2, sort_keys=True))
