"""Reconcile the required prefill matrix using explicitly selected engine hashes.

Only restored sessions and standard rows from the frozen protocol can supply
coverage. Qualification, supplemental tail sweeps, other workloads, malformed
data and missing cells remain explicit. This is read-only CPU artifact analysis.
"""
import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

import prefill_results as results
from prefill_resident_results import chain_checks

ROOT = results.ROOT
PROTOCOL_SHA = "7de312ce568bddd78ed052bfa2cea21d5f9be868ae22adf2b5df10071dd079fd"
FRESH = (512, 1024, 2048, 4096, 8192, 16384, 32768, 64000)
DEPTHS = (8192, 16384, 32768, 60000)
DELTAS = (128, 512, 1024, 2048)
DUAL_PHASES = ("dual-primary-incremental", "warm-sister-adoption", "warm-sister-followup")


def required_cells():
    cells = {}
    for n in FRESH:
        cells[f"cold/{n}"] = dict(family="cold", repetitions=3, fresh_tokens=n)
    for base in DEPTHS:
        for delta in DELTAS:
            cells[f"incremental/{base}/{delta}"] = dict(family="incremental", repetitions=3,
                resident_base=base, introduced_tokens=delta)
    for base in (8192, 60000):
        for delta in DELTAS:
            cells[f"chain/{base}/{delta}"] = dict(family="chain", repetitions=3,
                resident_base=base, introduced_tokens=delta)
    for base in (32768, 60000):
        for phase in DUAL_PHASES:
            cells[f"dual/{base}/{phase}"] = dict(family="dual", repetitions=3,
                resident_base=base, phase=phase)
    for phase, delay in enumerate((0, 250, 650)):
        for role in ("foreground", "background"):
            cells[f"concurrent/{phase}/{role}"] = dict(family="concurrent", repetitions=1,
                arrival_phase=phase, requested_delay_after_partial_progress_ms=delay, role=role)
    return cells


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(directory):
    launch = results.read_json(directory / "launch.json", {})
    if "native" in launch:
        return None, None, launch
    config = dict(results.read_json(directory / "ready.json", {}).get("config", {}))
    config.pop("slot_save_path", None)
    value = dict(binary_sha256=launch.get("binary_sha256"),
        libraries=results.read_json(directory / "artifacts.json", {}).get("libraries", {}),
        variant=launch.get("variant", {}), config=config,
        profiled=bool(launch.get("variant", {}).get("profile")))
    return results.digest(value), value, launch


def normalize_args(args):
    args = list(args)
    n = args.index("--slot-save-path")
    args[n + 1] = "<per-block-state-directory>"
    return args


def restoration(directory):
    path = directory.parent / "restored.json"
    if not path.exists():
        return None
    value = results.read_json(path)
    assert value["secondary_unchanged"] is True
    assert value["state"]["ActiveState"] == "active" and value["state"]["SubState"] == "running"
    assert value["reply"].strip() == "42" and value["followup"].strip() == "41"
    return dict(path=str(path), sha256=file_sha(path), verified_primary_restoration=True,
                secondary_unchanged=True)


def dual_checks(rows, timed, final):
    rep = final["rep"]
    group = [row for row in timed if row["rep"] == rep and row["case"] in DUAL_PHASES]
    by_case = {row["case"]: row for row in group}
    assert len(group) == 3 and set(by_case) == set(DUAL_PHASES)
    initial = {row["id"]: row for row in final["initial_slots"]}
    after = {row["id"]: row for row in final["after_adoption_slots"]}
    finished = {row["id"]: row for row in final["final_slots"]}
    base = initial[0]["n_prompt_tokens"]
    assert base in (32768, 60000) and initial[1]["n_prompt_tokens"] == base
    first, adopt, follow = (by_case[name] for name in DUAL_PHASES)
    assert first["slot"] == 0 and adopt["slot"] == follow["slot"] == 1
    assert first["fresh_tokens"] == 128 and first["cached_tokens"] == base
    assert adopt["fresh_tokens"] == 512 and adopt["cached_tokens"] == base
    assert follow["introduced_tokens"] == 128
    assert follow["input_tokens"] == adopt["input_tokens"] + len(adopt["ids"]) + 128
    assert follow["cached_tokens"] == adopt["tokens_cached_after"]
    assert after[0]["n_prompt_tokens"] == first["tokens_cached_after"]
    assert finished[0]["n_prompt_tokens"] == after[0]["n_prompt_tokens"]
    assert finished[1]["n_prompt_tokens"] == follow["tokens_cached_after"]
    assert final["primary_retained_during_sister"] is True and final["copy_performed"] is False
    assert final["adoption_cache_n"] == base and final["followup_cache_n"] == follow["cached_tokens"]
    return [(f"dual/{base}/{row['case']}", row) for row in group]


def eligible_rows(directory, rows, timed, errors):
    """Stateful rows count only with their corresponding completed proof group."""
    eligible = []
    consumed = set()
    for row in timed:
        case = row["case"]
        match = re.fullmatch(r"fresh-([0-9]+)", case)
        if match and int(match.group(1)) in FRESH:
            n = int(match.group(1))
            assert row["fresh_tokens"] == n and row["cached_tokens"] == 0
            eligible.append((f"cold/{n}", row)); consumed.add(id(row))
        match = re.fullmatch(r"incremental-([0-9]+)-([0-9]+)", case)
        if match:
            base, delta = map(int, match.groups())
            if base in DEPTHS and delta in DELTAS:
                assert row["fresh_tokens"] == delta and row["cached_tokens"] == base
                eligible.append((f"incremental/{base}/{delta}", row)); consumed.add(id(row))
    chain_rows = [row for row in timed if row["case"].startswith("chained-")]
    for rep in sorted({row["rep"] for row in chain_rows}):
        selected = [row for row in rows if row.get("rep") == rep
                    and row["case"].startswith("chained-") and results.record_scope(row) == "standard"]
        try:
            audit = chain_checks(directory, selected)
            assert len(audit) == 1 and audit[0]["initial_depth"] in (8192, 60000)
            base = audit[0]["initial_depth"]
            for row in chain_rows:
                if row["rep"] == rep:
                    eligible.append((f"chain/{base}/{row['introduced_tokens']}", row)); consumed.add(id(row))
        except (AssertionError, KeyError, TypeError, ValueError) as exc:
            errors.append(dict(directory=str(directory), scope="chain", rep=rep, error=str(exc)))
    dual_rows = [row for row in timed if row["case"] in DUAL_PHASES]
    for rep in sorted({row["rep"] for row in dual_rows}):
        try:
            summaries = [row for row in rows if row["case"] == "warm-adoption-summary" and row["rep"] == rep]
            assert len(summaries) == 1
            checked = dual_checks(rows, timed, summaries[0])
            eligible.extend(checked)
            consumed.update(id(row) for _, row in checked)
        except (AssertionError, KeyError, TypeError, ValueError) as exc:
            errors.append(dict(directory=str(directory), scope="dual", rep=rep, error=str(exc)))
    concurrency_rows = [row for row in timed
                        if row["case"] in ("active-compaction", "foreground-during-compaction")]
    for rep in sorted({row["rep"] for row in concurrency_rows}):
        try:
            group = [row for row in concurrency_rows if row["rep"] == rep]
            by_case = {row["case"]: row for row in group}
            summaries = [row for row in rows if row["case"] == "concurrent-summary" and row["rep"] == rep]
            assert len(group) == 2 and len(summaries) == 1
            final = summaries[0]
            fg, bg = by_case["foreground-during-compaction"], by_case["active-compaction"]
            assert fg["fresh_tokens"] == 512 and fg["cached_tokens"] == 8192
            assert bg["fresh_tokens"] == 16384 and bg["cached_tokens"] == 0 and bg["maintenance"] is True
            assert final["active_at_arrival"] is True and fg["start_ns"] < bg["first_ns"]
            observed = final["observed_prefill"]
            assert observed["cache"] < observed["processed"] < observed["total"]
            assert final["foreground_ttft_ms"] == fg["ttft_ms"]
            assert final["background_completion_ms"] == bg["total_ms"]
            for role, row in (("foreground", fg), ("background", bg)):
                eligible.append((f"concurrent/{rep % 3}/{role}", row)); consumed.add(id(row))
        except (AssertionError, KeyError, TypeError, ValueError) as exc:
            errors.append(dict(directory=str(directory), scope="concurrent", rep=rep, error=str(exc)))
    other = [row for row in timed if id(row) not in consumed]
    return eligible, other


def reconcile(paths, selections):
    requirements = required_cells()
    by_key = {key: role for role, key in selections.items()}
    assert len(by_key) == len(selections), "Each selected role must have a distinct engine identity."
    engines = {role: dict(role=role, engine_key=key, identity=None, blocks=[], cells=collections.defaultdict(list),
                          flags=None, args=None, qualifications=[], supplemental=[], other_workloads=[])
               for role, key in selections.items()}
    pending = []
    unselected = collections.Counter()
    selected_errors = []
    discovery_errors = []
    duplicates = []
    seen = set()
    for directory in results.discover(paths):
        try:
            key, value, launch = identity(directory)
        except Exception as exc:
            discovery_errors.append(dict(directory=str(directory), error=str(exc)))
            continue
        if key is None:
            unselected["native_driver_blocks"] += 1
            continue
        if key not in by_key:
            unselected[key] += 1
            continue
        role = by_key[key]
        engine = engines[role]
        try:
            receipt = restoration(directory)
            if receipt is None:
                pending.append(dict(directory=str(directory), role=role, reason="session_restoration_not_recorded"))
                continue
            assert not value["profiled"], "Profiled runs cannot populate the unprofiled final matrix."
            assert value["libraries"] and value["binary_sha256"], "Exact binary/library identity is incomplete."
            config = value["config"]
            assert config["parallel"] == 2 and config["context_per_slot"] == 65536
            assert config["cache_type_k"] == config["cache_type_v"] == "f16"
            assert config["vision_projector"] and config["vision_projector_on_gpu"] is True
            current_flags, current_args = launch["flags"], normalize_args(launch["args"])
            if engine["flags"] is None:
                engine.update(flags=current_flags, args=current_args, identity=value)
            assert engine["flags"] == current_flags and engine["args"] == current_args, "Execution flags/argv differ within selected identity."
            block, timed = results.load_block(directory)
            assert block["engine_key"] == key
            rows = results.server_rows(directory / "results.jsonl")
            for scope, failures in [
                ("standard", block["invalid_records"]),
                ("qualification", block["qualification"]["invalid_timed_records"]),
                ("supplemental", block["supplemental"]["invalid_timed_records"]),
            ]:
                selected_errors.extend(dict(directory=str(directory), scope=scope, **failure) for failure in failures)
            if block["qualification"]["records_read"]:
                engine["qualifications"].append(dict(directory=str(directory), evidence=block["qualification"]))
            if block["supplemental"]["records_read"]:
                engine["supplemental"].append(dict(directory=str(directory), evidence=block["supplemental"]))
            engine["blocks"].append(dict(directory=str(directory), results_sha256=block["results_sha256"],
                restoration=receipt, gpu=block["gpu"], behavior=block["behavior"],
                completed_markers=block["completed_markers"]))
            frozen = [row for row in rows if row["case"] == "prefill-metadata"]
            if not frozen:
                engine["other_workloads"].append(dict(directory=str(directory), reason="not_the_frozen_standard_protocol",
                                                      timed_cases=[row["case"] for row in timed]))
                continue
            assert len(frozen) == 1 and frozen[0]["protocol_sha256"] == PROTOCOL_SHA
            eligible, other = eligible_rows(directory, rows, timed, selected_errors)
            for _, row in eligible:
                results.check_record(row)
                assert row["generation_tokens"] == 32 and len(row["ids"]) == 32
                assert results.digest(row["ids"]) == row["ids_sha256"]
            if other:
                engine["other_workloads"].append(dict(directory=str(directory), reason="outside_required_cells_or_incomplete_stateful_group",
                                                      timed_cases=[row["case"] for row in other]))
            for cell, row in eligible:
                assert cell in requirements
                signature = (key, row["case"], row["rep"], row["start_ns"], row["end_ns"], row["request_sha256"])
                if signature in seen:
                    duplicates.append(dict(directory=str(directory), case=row["case"], rep=row["rep"], start_ns=row["start_ns"]))
                    continue
                seen.add(signature)
                engine["cells"][cell].append(dict(row, source_block=str(directory)))
        except (AssertionError, KeyError, TypeError, ValueError) as exc:
            selected_errors.append(dict(directory=str(directory), role=role, error=str(exc)))
    output = []
    for role, engine in engines.items():
        cells = []
        all_required = []
        families = collections.defaultdict(list)
        for key, requirement in requirements.items():
            rows = sorted(engine["cells"][key], key=lambda row: (row["start_ns"], row["source_block"], row["rep"]))
            wanted = requirement["repetitions"]
            selected = rows[:wanted]
            all_required.extend(selected)
            families[requirement["family"]].extend(selected)
            provenance = lambda row: {k: row.get(k) for k in (
                "source_block", "case", "rep", "start_ns", "end_ns", "request_sha256", "prompt_sha256",
                "fresh_tokens", "cached_tokens", "introduced_tokens", "pending_output_tokens",
                "native_prefill_ms", "native_prefill_tps", "ttft_ms", "prefill_wall_ms",
                "generation_tokens", "generation_tps", "ids_sha256", "content_sha256", "timings")}
            cells.append(dict(cell=key, requirement=requirement, available_repetitions=len(rows),
                selected_repetitions=len(selected), missing_repetitions=max(0, wanted-len(rows)),
                complete=len(rows) >= wanted, all_available=results.summary(rows),
                balanced_selected=results.summary(selected),
                selected_samples=[provenance(row) for row in selected],
                additional_retained_samples=[provenance(row) for row in rows[wanted:]]))
        output.append(dict(
            role=role, engine_key=engine["engine_key"], identity=engine["identity"],
            validated_execution_flags=engine["flags"], validated_normalized_args=engine["args"],
            required_cells=cells, required_cell_count=len(cells),
            complete_cell_count=sum(cell["complete"] for cell in cells),
            complete_required_coverage=all(cell["complete"] for cell in cells),
            missing_cells=[dict(cell=cell["cell"], missing_repetitions=cell["missing_repetitions"])
                           for cell in cells if not cell["complete"]],
            balanced_required_overall=results.summary(all_required),
            balanced_required_family_summaries={name: results.summary(rows) for name, rows in families.items()},
            source_blocks=engine["blocks"], qualifications=engine["qualifications"],
            supplemental=engine["supplemental"], other_workloads=engine["other_workloads"],
        ))
    comparisons = []
    roles = list(selections)
    for left_index, left_role in enumerate(roles):
        for right_role in roles[left_index+1:]:
            for cell in requirements:
                count = requirements[cell]["repetitions"]
                order = lambda row: (row["start_ns"], row["source_block"], row["rep"])
                aa = sorted(engines[left_role]["cells"][cell], key=order)[:count]
                bb = sorted(engines[right_role]["cells"][cell], key=order)[:count]
                if not aa or not bb:
                    continue
                shared = {row["request_sha256"] for row in aa} & {row["request_sha256"] for row in bb}
                la = [row for row in aa if row["request_sha256"] in shared]
                rb = [row for row in bb if row["request_sha256"] in shared]
                left_summary, right_summary = results.summary(la), results.summary(rb)
                comparisons.append(dict(
                    left_role=left_role, right_role=right_role, cell=cell,
                    matched_request_hashes=sorted(shared), matched_request_available=bool(shared),
                    unmatched_left_requests=len(aa)-len(la), unmatched_right_requests=len(bb)-len(rb),
                    left=left_summary, right=right_summary,
                    output_ids_equal=None if not shared else left_summary["output_id_sha256s"] == right_summary["output_id_sha256s"],
                    output_text_equal=None if not shared else left_summary["output_text_sha256s"] == right_summary["output_text_sha256s"],
                    median_native_time_change_percent=None if not shared else 100*(
                        right_summary["native_prefill_ms"]["median"]/left_summary["native_prefill_ms"]["median"]-1),
                ))
    return dict(
        schema="astra-required-prefill-matrix-v1", selected_engine_identities=selections,
        inputs=[str(path) for path in paths], protocol_sha256=PROTOCOL_SHA,
        script_sha256=file_sha(Path(__file__)), aggregation_script_sha256=file_sha(Path(results.__file__)),
        engines=output, comparisons=comparisons, pending_unrestored_blocks=pending,
        selected_record_errors=selected_errors, discovery_errors=discovery_errors,
        duplicate_samples_not_double_counted=duplicates, unselected_block_identity_counts=dict(unselected),
        complete_required_matrix=bool(output) and not selected_errors and all(x["complete_required_coverage"] for x in output),
        interpretation=[
            "Coverage uses explicit binary/library/variant/config identity hashes, with exact flags and normalized argv additionally verified within each selected identity.",
            "Each engine needs eight cold sizes, sixteen fixed-history increments, eight chain cases, six dual/adoption cases at three repetitions each, plus foreground/background at each of three concurrent arrival phases: 120 timed requests across44 required cells.",
            "Only restored sessions and unprofiled standard records from the frozen protocol populate required cells. Qualification and supplemental tails retain separate raw evidence and never enter required-engine rates.",
            "A stateful chain, dual/adoption or concurrent row requires its completed continuity/adoption/active-background proof group. Missing or failed groups are reported, not fabricated.",
            "All available valid samples are retained; balanced summaries take the earliest required count per cell independent of speed or output. Identical copied sample timestamps are not counted twice.",
            "Comparisons use common request hashes and explicitly count unmatched histories. Output parity, numerical equivalence and behavioral correctness remain distinct.",
            "This is performance-matrix coverage, not a declaration that every independent feature qualification passed. Qualification failures and historical behavior failures remain in their evidence sections.",
            "GPU telemetry is sampled and memory-controller busy percentage is not measured bandwidth. Whole-block peak VRAM may include separate qualification phases.",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--engine", action="append", required=True, metavar="ROLE=SHA256")
    args = parser.parse_args()
    choices = {}
    for item in args.engine:
        role, key = item.split("=", 1)
        if not re.fullmatch(r"[a-z0-9_]+", role) or not re.fullmatch(r"[0-9a-f]{64}", key):
            parser.error("--engine needs a plain role and an exact64-character lowercase identity hash")
        if role in choices:
            parser.error("duplicate engine role")
        choices[role] = key
    print(json.dumps(reconcile(args.paths or [ROOT / "runs"], choices), indent=2, sort_keys=True))
