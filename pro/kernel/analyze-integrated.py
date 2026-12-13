#!/usr/bin/env python3
"""Read-only pairing and timing audit of private server benchmark sessions."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

TOP_METRICS = ("ttft_ms", "total_ms")
NATIVE_METRICS = (
    "prompt_ms", "prompt_per_second", "prompt_n", "cache_n",
    "predicted_ms", "predicted_per_second", "predicted_per_token_ms", "predicted_n",
    "prompt_decode_host_ms", "prompt_sync_ms", "prompt_queue_ms",
    "prompt_checkpoint_ms", "prompt_sampler_ms", "prompt_decode_batches",
)
REQUIRED_CASES = {
    "core": {"short", "followup", "fixed0", "fixed1", "fixed2", "prefill", "warm", "compaction", "interrupt"},
    "interrupt": {"compaction", "interrupt"},
    "large": {"large", "long-decode"},
    "tune": {"tune"},
    "qualify": {"state-seed", "state-followup", "state-distractor", "state-replayed",
                "pause-background", "while-paused", "pause-reference", "after-capacity-rejection"},
}

def read_json(path):
    return json.loads(path.read_text())

def percentile(values, q):
    ordered = sorted(values)
    p = (len(ordered) - 1) * q
    lo, hi = math.floor(p), math.ceil(p)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (p - lo)

def distribution(values):
    numbers = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    if not numbers:
        return {"n": 0}
    return {
        "n": len(numbers), "min": min(numbers), "p05": percentile(numbers, .05),
        "median": statistics.median(numbers), "mean": statistics.mean(numbers),
        "p95": percentile(numbers, .95), "max": max(numbers), "values": numbers,
    }

def metric(row, name):
    return row.get(name) if name in TOP_METRICS else row.get("timings", {}).get(name)

def flag(environment, name):
    value = environment.get(name, "0")
    try:
        return float(value)
    except (ValueError, TypeError):
        return value

def normalized_command(command):
    # The state directory is private per process; all computation options must match.
    result = []
    i = 1
    while i < len(command):
        if command[i] == "--slot-save-path":
            i += 2
        else:
            result.append(command[i])
            i += 1
    return result

def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+", help="One or more session results directories")
    args = parser.parse_args()
    measurements = []
    seen = set()
    session_receipts = []
    errors = []
    for supplied in args.results:
        result_root = supplied.resolve()
        if not result_root.is_dir():
            raise ValueError("Results directory does not exist: " + str(result_root))
        receipt = result_root / "complete.json"
        top = read_json(receipt) if receipt.exists() else None
        session_receipts.append({"results": str(result_root), "complete": top})
        if not top or not top.get("ok"):
            errors.append({"results": str(result_root), "error": "Session completion receipt missing or unsuccessful"})
        run_dirs = {p.parent for p in result_root.glob("*/measurements.jsonl")}
        run_dirs.update(p.parent for p in result_root.glob("*/launch.json"))
        for run_dir in sorted(run_dirs):
            path = run_dir / "measurements.jsonl"
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            measurements.append((result_root, top, path))
    if not measurements:
        raise ValueError("No */measurements.jsonl files found")

    inventory = defaultdict(lambda: defaultdict(list))
    runs = []
    run_by_key = defaultdict(dict)
    full_groups = defaultdict(list)
    for result_root, top, path in measurements:
        run_dir = path.parent
        if not (run_dir / "launch.json").exists():
            errors.append({"run": str(run_dir), "error": "Launch manifest missing"})
            continue
        launch = read_json(run_dir / "launch.json")
        variant = launch["label"]
        if variant not in ("baseline", "candidate"):
            errors.append({"run": str(run_dir), "error": "Unexpected variant", "variant": variant})
        mode = launch["mode"]
        block = launch["block"]
        if not path.exists():
            errors.append({"run": str(run_dir), "error": "Measurements file missing"})
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
        timed = [row for row in rows if "ttft_ms" in row]
        receipt = read_json(run_dir / "complete.json") if (run_dir / "complete.json").exists() else None
        if not receipt or not receipt.get("ok"):
            errors.append({"run": str(run_dir), "error": "Run completion receipt missing or unsuccessful"})
        meta = next((row for row in rows if row.get("case") == "metadata"), None)
        props = read_json(run_dir / "props.json") if (run_dir / "props.json").exists() else {}
        info = {
            "run": str(run_dir), "results": str(result_root), "variant": variant, "block": block, "mode": mode,
            "binary": launch["command"][0], "binary_sha256": launch["binary_sha256"],
            "command": launch["command"],
            "mapped_libraries": read_json(run_dir / "mapped-libraries.json") if (run_dir / "mapped-libraries.json").exists() else None,
            "environment": launch["environment"], "complete": receipt,
            "measurement_sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None,
            "timed_row_count": len(timed),
            "metadata": meta,
            "auxiliary_rows": [row for row in rows if "ttft_ms" not in row and row.get("case") != "metadata"],
            "inference_state_configuration": props.get("inference_state_configuration"),
        }
        runs.append(info)
        run_key = (str(result_root), block, mode)
        if variant in run_by_key[run_key]:
            errors.append({"run_key": list(run_key), "error": "Duplicate variant run", "variant": variant})
        run_by_key[run_key][variant] = info
        row_keys = set()
        for row in timed:
            key = (str(result_root), mode, block, row["case"], row["rep"])
            inventory[key][variant].append((row, info))
            row_keys.add((row["case"], row["rep"]))
            full_groups[(str(result_root), mode, variant, row["case"])].append(row)
        expected_cases = REQUIRED_CASES.get(mode)
        if expected_cases:
            if mode in ("large", "qualify"):
                reps = range(1)
            elif top and "reps_per_block" in top:
                reps = range(top["reps_per_block"])
            else:
                reps = range(max((row["rep"] for row in timed), default=-1) + 1)
            for rep in reps:
                for case in expected_cases:
                    if (case, rep) not in row_keys:
                        errors.append({"run": str(run_dir), "case": case, "rep": rep,
                                       "error": "Expected timed case missing"})

        if mode == "qualify":
            required_receipts = {"qualification-config", "hybrid-state-roundtrip", "explicit-pause-resume",
                                 "capacity-rejection", "capacity-recovery", "qualification-complete"}
            receipts_present = {row.get("case") for row in info["auxiliary_rows"]}
            for name in sorted(required_receipts - receipts_present):
                errors.append({"run": str(run_dir), "case": name, "error": "Qualification receipt missing"})
            for row in info["auxiliary_rows"]:
                if "ok" in row and not row["ok"]:
                    errors.append({"run": str(run_dir), "case": row.get("case"), "error": "Qualification receipt unsuccessful"})

    for session in session_receipts:
        top = session["complete"] or {}
        modes = {key[2] for key in run_by_key if key[0] == session["results"]}
        for block in range(top.get("blocks", 0)):
            for mode in modes:
                run_by_key[(session["results"], block, mode)]

    run_comparisons = []
    for key, variants in sorted(run_by_key.items()):
        row = {"results": key[0], "block": key[1], "mode": key[2]}
        if set(variants) != {"baseline", "candidate"}:
            row["missing_variant"] = sorted({"baseline", "candidate"} - set(variants))
            errors.append({"run_key": list(key), "error": "Variant run missing", "variants": row["missing_variant"]})
            run_comparisons.append(row)
            continue
        a, b = variants["baseline"], variants["candidate"]
        ae, be = a["environment"], b["environment"]
        ignored = {"GGML_CUDA_GP100_BF16_HEAD"}
        env_differences = {
            name: {"baseline": ae.get(name), "candidate": be.get(name)}
            for name in sorted(set(ae) | set(be))
            if name not in ignored and ae.get(name) != be.get(name)
        }
        same_binary = a["binary"] == b["binary"] and a["binary_sha256"] == b["binary_sha256"]
        same_command = normalized_command(a["command"]) == normalized_command(b["command"])
        ac, bc = a["inference_state_configuration"], b["inference_state_configuration"]
        # Each independent run must have its own state-output directory. This
        # path is provenance, not a computation setting; retain its difference.
        configuration_differences = ({name: {"baseline": ac.get(name), "candidate": bc.get(name)}
            for name in sorted(set(ac) | set(bc)) if ac.get(name) != bc.get(name)}
            if ac is not None and bc is not None else None)
        same_config = (all(name == "slot_save_path" for name in configuration_differences)
                       if configuration_differences is not None else None)
        library_evidence = all(
            info["mapped_libraries"] and any("libggml-cuda.so" in path for path in info["mapped_libraries"])
            for info in (a, b))
        same_libraries = a["mapped_libraries"] == b["mapped_libraries"] if library_evidence else None
        slice_values = [flag(ae, "LLAMA_ARG_COGNITIVE_PREFILL_SLICE_MS"),
                        flag(be, "LLAMA_ARG_COGNITIVE_PREFILL_SLICE_MS")]
        bf16_values = [flag(ae, "GGML_CUDA_GP100_BF16_HEAD"),
                       flag(be, "GGML_CUDA_GP100_BF16_HEAD")]
        row.update(
            same_executable=same_binary,
            same_workload_command=same_command,
            same_inference_state_configuration=same_config,
            configuration_differences=configuration_differences,
            ignored_configuration_keys=["slot_save_path"],
            mapped_cuda_library_evidence_present=bool(library_evidence),
            same_mapped_libraries=same_libraries,
            bf16_flag_values=bf16_values,
            prefill_slice_ms_values=slice_values,
            non_bf16_environment_differences=env_differences,
            isolated_bf16_toggle_at_launcher=(same_binary and same_command and same_config is True and
                                               not env_differences and slice_values == [0, 0] and bf16_values == [0, 1]),
            isolated_bf16_toggle_with_library_evidence=(same_binary and same_command and same_config is True and
                                               same_libraries is True and not env_differences and
                                               slice_values == [0, 0] and bf16_values == [0, 1]),
        )
        for name in ("template", "corpus", "protocol"):
            av = (a["metadata"] or {}).get(name)
            bv = (b["metadata"] or {}).get(name)
            row["same_" + name] = av == bv if av is not None and bv is not None else None
        run_comparisons.append(row)

    pairs = []
    matched_groups = defaultdict(lambda: defaultdict(list))
    for key, variants in sorted(inventory.items()):
        output = {"results": key[0], "mode": key[1], "block": key[2], "case": key[3], "rep": key[4]}
        missing = sorted({"baseline", "candidate"} - set(variants))
        duplicates = {v: len(rows) for v, rows in variants.items() if len(rows) != 1}
        output.update(missing_variants=missing, duplicate_variant_rows=duplicates)
        if missing or duplicates:
            output["paired"] = False
            pairs.append(output)
            continue
        a, ai = variants["baseline"][0]
        b, bi = variants["candidate"][0]
        output.update(
            paired=True, baseline_run=ai["run"], candidate_run=bi["run"],
            same_request_hash=a.get("request") == b.get("request"),
            same_text=a.get("content") == b.get("content"),
            same_finish=a.get("finish") == b.get("finish"),
            same_predicted_count=metric(a, "predicted_n") == metric(b, "predicted_n"),
            same_prompt_count=metric(a, "prompt_n") == metric(b, "prompt_n"),
            same_cache_count=metric(a, "cache_n") == metric(b, "cache_n"),
            baseline_request_hash=a.get("request"), candidate_request_hash=b.get("request"),
            baseline_digest=a.get("digest"), candidate_digest=b.get("digest"),
            baseline_predicted_n=metric(a, "predicted_n"), candidate_predicted_n=metric(b, "predicted_n"),
            baseline_prompt_n=metric(a, "prompt_n"), candidate_prompt_n=metric(b, "prompt_n"),
            baseline_cache_n=metric(a, "cache_n"), candidate_cache_n=metric(b, "cache_n"),
        )
        aid, bid = a.get("ids") or [], b.get("ids") or []
        output["token_ids_status"] = ("not_reported" if not aid and not bid else
                                     "equal" if aid == bid else "different")
        output["baseline_token_id_count"] = len(aid)
        output["candidate_token_id_count"] = len(bid)
        required_fields = ("request", "content", "finish", "digest")
        output["missing_required_fields"] = {
            v: [f for f in required_fields if f not in r or r[f] is None] +
               [f for f in ("predicted_n", "prompt_n", "cache_n") if metric(r, f) is None]
            for v, r in (("baseline", a), ("candidate", b))
        }
        if key[3] in ("long-decode", "near-capacity"):
            for variant, token_ids in (("baseline", aid), ("candidate", bid)):
                if not token_ids:
                    output["missing_required_fields"][variant].append("token_ids")
        output["nonfinite_metrics"] = {
            v: [name for name in TOP_METRICS + NATIVE_METRICS
                if metric(r, name) is not None and not finite_number(metric(r, name))]
            for v, r in (("baseline", a), ("candidate", b))
        }
        complete = not any(output["missing_required_fields"].values())
        output["equivalent_output"] = (
            complete and output["same_request_hash"] and output["same_text"] and output["same_finish"]
            and output["same_predicted_count"] and output["token_ids_status"] != "different")
        output["timing_comparable"] = (
            output["equivalent_output"] and output["same_prompt_count"] and output["same_cache_count"]
            and not any(output["nonfinite_metrics"].values()))
        output["metrics"] = {
            name: {"baseline": metric(a, name), "candidate": metric(b, name)}
            for name in TOP_METRICS + NATIVE_METRICS
        }
        if output["timing_comparable"]:
            group = (key[0], key[1], key[3])
            for name in TOP_METRICS + NATIVE_METRICS:
                av, bv = metric(a, name), metric(b, name)
                if finite_number(av) and finite_number(bv):
                    matched_groups[group][name].append((av, bv))
        pairs.append(output)

    distributions = []
    for key, rows in sorted(full_groups.items()):
        distributions.append({
            "results": key[0], "mode": key[1], "variant": key[2], "case": key[3],
            "metrics": {name: distribution([metric(row, name) for row in rows])
                        for name in TOP_METRICS + NATIVE_METRICS},
        })
    comparisons = []
    for key, metrics in sorted(matched_groups.items()):
        data = {}
        for name, values in metrics.items():
            av, bv = [v[0] for v in values], [v[1] for v in values]
            am, bm = statistics.mean(av), statistics.mean(bv)
            data[name] = {
                "baseline": distribution(av), "candidate": distribution(bv),
                "paired_candidate_minus_baseline": distribution([b - a for a, b in values]),
                "mean_candidate_change_pct": 100 * (bm / am - 1) if am != 0 else None,
            }
        comparisons.append({"results": key[0], "mode": key[1], "case": key[2], "metrics": data})

    result = {
        "schema": "pro.kernel-integrated-audit.v1",
        "session_receipts": session_receipts,
        "run_inventory": runs,
        "run_comparisons": run_comparisons,
        "errors": errors,
        "pair_inventory": pairs,
        "counts": {
            "inventory_keys": len(pairs),
            "paired": sum(bool(row.get("paired")) for row in pairs),
            "missing_or_duplicate": sum(not row.get("paired", False) for row in pairs),
            "request_hash_differences": sum(row.get("paired", False) and not row["same_request_hash"] for row in pairs),
            "output_differences": sum(row.get("paired", False) and not row["equivalent_output"] for row in pairs),
            "text_differences": sum(row.get("paired", False) and not row["same_text"] for row in pairs),
            "token_id_differences": sum(row.get("token_ids_status") == "different" for row in pairs),
            "finish_differences": sum(row.get("paired", False) and not row["same_finish"] for row in pairs),
            "predicted_count_differences": sum(row.get("paired", False) and not row["same_predicted_count"] for row in pairs),
            "prompt_count_differences": sum(row.get("paired", False) and not row["same_prompt_count"] for row in pairs),
            "cache_count_differences": sum(row.get("paired", False) and not row["same_cache_count"] for row in pairs),
            "timing_comparable": sum(bool(row.get("timing_comparable")) for row in pairs),
        },
        "all_recorded_distributions": distributions,
        "matched_input_output_cache_comparisons": comparisons,
        "notes": [
            "Pairs are inventoried by session/mode/block/case/repetition BEFORE comparing request hashes.",
            "Unmatched requests, missing variants and output differences remain visible and are not silently dropped.",
            "Lower is better for latency; higher is better for throughput. Count fields have no performance direction.",
            "Descriptive distributions from repeated shared workloads do not imply independent observations.",
            "Launcher comparison checks executable path/hash, workload command, state configuration and environment.",
            "Only the per-run --slot-save-path value is ignored when comparing commands.",
            "Mapped-library equality requires recorded libggml-cuda.so evidence for both arms.",
            "Same executable and library hashes must remain immutable throughout the session.",
            "Different executable comparisons qualify the whole candidate bundle; they alone do not isolate the BF16 flag.",
            "Same text/token IDs support deterministic output preservation; they do not establish autobiographical factual accuracy.",
            "Native SSE completion validity is enforced by the frozen common.py caller before each row is emitted.",
        ],
    }
    print(json.dumps(result, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
