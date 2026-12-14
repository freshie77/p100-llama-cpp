"""Aggregate native prefill results without crediting cached tokens as processed work."""
import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = (ROOT / "runs/prefill-screen01", ROOT / "runs/prefill-incremental01/00-prod-inc-8192")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def stats(values):
    values = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not values:
        return None
    return dict(n=len(values), min=min(values), median=statistics.median(values),
                mean=statistics.fmean(values), max=max(values))


def discover(paths):
    found = set()
    for path in paths:
        if path.is_file() and path.name == "results.jsonl":
            found.add(path.parent)
        elif (path / "results.jsonl").exists():
            found.add(path)
        else:
            found.update(file.parent for file in path.rglob("results.jsonl"))
    return sorted(found)


def gpu_summary(directory, records):
    path = directory / "gpu.csv"
    if not path.exists():
        return None
    with path.open() as source:
        rows = [{key.strip(): value.strip() for key, value in row.items()}
                for row in csv.DictReader(source)]
    metrics = {
        "gpu_busy_percent": "utilization.gpu [%]",
        "memory_controller_busy_percent": "utilization.memory [%]",
        "vram_mib": "memory.used [MiB]",
        "sm_clock_mhz": "clocks.current.sm [MHz]",
        "memory_clock_mhz": "clocks.current.memory [MHz]",
        "power_w": "power.draw [W]",
        "temperature_c": "temperature.gpu",
    }
    def summarize(selected):
        result = {}
        for name, field in metrics.items():
            values = []
            for row in selected:
                try:
                    values.append(float(row[field]))
                except (KeyError, ValueError):
                    pass
            result[name] = stats(values)
        return result
    result = dict(whole_block=summarize(rows), samples=len(rows),
                  note="memory-controller busy percentage is not measured memory bandwidth")
    if rows and (directory / "host.tsv").exists() and records:
        first_host = (directory / "host.tsv").read_text().splitlines()[0].split()
        initial_monotonic = int(first_host[0])
        fmt = "%Y/%m/%d %H:%M:%S.%f"
        initial_wall = dt.datetime.strptime(rows[0]["timestamp"], fmt)
        intervals = [(row["start_ns"], row["end_ns"]) for row in records]
        active = []
        for row in rows:
            try:
                elapsed = (dt.datetime.strptime(row["timestamp"], fmt) - initial_wall).total_seconds()
                approximate_ns = initial_monotonic + elapsed * 1e9
                if any(start <= approximate_ns <= end for start, end in intervals):
                    active.append(row)
            except (KeyError, ValueError):
                pass
        result.update(measured_request_samples_approx=len(active),
                      measured_requests_approx=summarize(active),
                      alignment="First GPU sample aligned to first host monotonic sample; approximate at200ms sampling resolution, not a hardware timestamp correlation.")
    return result


def record_scope(row):
    """Qualification flags apply to individual rows, not their whole block.

    A pause/vision block may first run the unchanged standard dual workload.
    Its later marked control requests must not contaminate those measurements.
    """
    for field in ("qualification_only", "throughput_claim", "supplemental_protocol"):
        if field in row and type(row[field]) is not bool:
            raise ValueError(f"{row.get('case')}: {field} must be boolean")
    if row.get("qualification_only") is True or row.get("throughput_claim") is False:
        return "qualification"
    if (row.get("supplemental_protocol") is True
            or row.get("case", "").startswith(("tail-sweep-", "tails-"))
            or row.get("protocol") == "astra-prefill-tail-sweep-v1"):
        return "supplemental"
    return "standard"


def scoped_evidence(rows, timed, errors, scope):
    selected = [row for row in rows if record_scope(row) == scope]
    outcomes = [row for row in selected if type(row.get("passed")) is bool]
    result = dict(
        scope=scope, raw_records=selected, records_read=len(selected),
        timed_fresh_records=timed, timed_fresh_record_count=len(timed),
        invalid_timed_records=errors,
        included_in_standard_throughput=False,
        explicit_outcomes=[dict(case=row["case"], passed=row["passed"],
                                rep=row.get("rep")) for row in outcomes],
        any_explicit_failure=any(row["passed"] is False for row in outcomes),
    )
    if scope == "supplemental":
        result["supplemental_timed_summary"] = summary(timed)
    return result


def check_record(row):
    native = row["timings"]
    fresh, cached = row["fresh_tokens"], row["cached_tokens"]
    assert fresh == native["prompt_n"], "fresh count differs from native prompt_n"
    assert cached == native["cache_n"], "cached count differs from native cache_n"
    assert fresh == row["expected_fresh"], "fresh count differs from declared expected work"
    assert cached == row["expected_cached"], "old context was not reused as declared"
    assert fresh + cached == row["input_tokens"], "input token accounting does not close"
    assert row.get("cache_correct") is True, "workload marked cache accounting invalid"
    assert not row.get("truncated"), "request was truncated"
    assert row["native_prefill_ms"] == native["prompt_ms"] and native["prompt_ms"] > 0
    computed = 1000 * fresh / native["prompt_ms"]
    assert math.isclose(computed, row["native_prefill_tps"], rel_tol=1e-10, abs_tol=1e-8)
    if row.get("pending_output_tokens") is not None:
        introduced = row.get("introduced_tokens")
        if introduced is None and record_scope(row) == "supplemental" and row["case"].startswith("tail-sweep-"):
            introduced = row["appended_tokens"]
            assert row["pending_output_tokens"] == 0, "restored tail sweep must have no pending output"
        assert type(introduced) is int and introduced >= 0, "missing introduced-token accounting"
        assert fresh == introduced + row["pending_output_tokens"]


def summary(records):
    if not records:
        return dict(n=0)
    prompt_ms = sum(row["native_prefill_ms"] for row in records)
    fresh = sum(row["fresh_tokens"] for row in records)
    gen_eval = sum(max(0, row["timings"].get("predicted_n", 0) - 1) for row in records)
    gen_ms = sum(row["timings"].get("predicted_ms", 0) for row in records)
    return dict(
        n=len(records), fresh_tokens=fresh, cached_tokens=sum(row["cached_tokens"] for row in records),
        summed_native_prefill_ms=prompt_ms, weighted_fresh_tps=1000 * fresh / prompt_ms,
        native_prefill_ms=stats(row["native_prefill_ms"] for row in records),
        native_prefill_tps=stats(row["native_prefill_tps"] for row in records),
        ttft_ms=stats(row.get("ttft_ms") for row in records),
        prefill_wall_ms=stats(row.get("prefill_wall_ms") for row in records),
        total_ms=stats(row.get("total_ms") for row in records),
        generation_tps=stats(row.get("generation_tps") for row in records),
        weighted_generation_tps=None if gen_ms <= 0 else 1000 * gen_eval / gen_ms,
        generation_evaluated_tokens=gen_eval,
        background_completion_ms=stats(row.get("total_ms") for row in records if row.get("maintenance")),
        request_sha256s=sorted({row["request_sha256"] for row in records}),
        output_id_sha256s=sorted({row.get("ids_sha256") for row in records if row.get("ids_sha256")}),
        output_text_sha256s=sorted({row.get("content_sha256") for row in records if row.get("content_sha256")}),
        behavior=behavior_outcomes(records),
    )


def server_rows(path):
    """Parse server JSONL strictly; native stdout is excluded by launch metadata."""
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: malformed server benchmark JSON: {exc}") from exc
        if not isinstance(row, dict) or not isinstance(row.get("case"), str):
            raise ValueError(f"{path}:{number}: server benchmark row must be an object with a string case")
        rows.append(row)
    return rows


def behavior_outcomes(rows, verify_reported_summary=False):
    checks = []
    reported = []
    fields = ("case", "behavior_case", "rep", "phase", "request_sha256", "prompt_sha256",
              "passed", "expected", "parsed_answer", "scoring_error", "scoring_rule",
              "stop_type", "truncated", "generation_tokens", "ids_sha256", "content_sha256")
    for row in rows:
        if not row.get("case", "").startswith("behavior-") or "passed" not in row:
            continue
        if row["case"] == "behavior-summary":
            if type(row["passed"]) is not int or type(row.get("checks")) is not int:
                raise ValueError("behavior-summary passed/checks must be integer counts, not booleans")
            if type(row.get("all_passed")) is not bool or not isinstance(row.get("failed"), list):
                raise ValueError("behavior-summary has invalid all_passed/failed fields")
            reported.append(row)
        else:
            if type(row["passed"]) is not bool:
                raise ValueError(f"{row['case']}: per-task behavior passed must be boolean")
            check = {key: row[key] for key in fields if key in row}
            if row["passed"] is False and "content" in row:
                check["content"] = row["content"]
            checks.append(check)
    passed = sum(row["passed"] is True for row in checks)
    failures = [row for row in checks if row["passed"] is False]
    if verify_reported_summary and (checks or reported):
        if len(reported) != 1:
            raise ValueError("behavior block must have exactly one final behavior-summary")
        report = reported[0]
        expected_failed = [{"case": row["case"], "passed": False, "rep": row["rep"]} for row in failures]
        if (report["checks"] != len(checks) or report["passed"] != passed
                or report["all_passed"] != (passed == len(checks))
                or report["failed"] != expected_failed):
            raise ValueError("reported behavior summary disagrees with exact per-task outcomes")
    return dict(check_count=len(checks), passed_count=passed, failed_count=len(failures),
                all_passed=None if not checks else not failures,
                checks=checks, failed_checks=failures, reported_summaries=reported,
                summary_consistency_verified=bool(verify_reported_summary and reported))


def load_block(directory):
    path = directory / "results.jsonl"
    launch = read_json(directory / "launch.json", {})
    if not isinstance(launch, dict):
        raise ValueError(f"{directory / 'launch.json'}: launch metadata must be an object")
    if "native" in launch:
        # Native drivers deliberately write ordinary stdout, including "captured
        # ...", to this filename. Do not parse or relabel it as server JSONL.
        return dict(
            directory=str(directory), run=directory.parent.name, skipped=True,
            reason="native_driver_stdout_not_server_benchmark_jsonl",
            native_command=launch["native"], native_exit=read_json(directory / "exit.json"),
            binary_sha256=launch.get("binary_sha256"), variant=launch.get("variant", {}),
            libraries=read_json(directory / "artifacts.json", {}).get("libraries", {}),
            results_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            results_bytes=path.stat().st_size,
        ), []
    rows = server_rows(path)
    # Validate every scope flag, including metadata and non-timed failure rows.
    for row in rows:
        record_scope(row)
    records = [row for row in rows if "fresh_tokens" in row and "start_ns" in row and "timings" in row]
    behavior = behavior_outcomes(rows, verify_reported_summary=True)
    valid_by_scope = {scope: [] for scope in ("standard", "supplemental", "qualification")}
    errors_by_scope = {scope: [] for scope in valid_by_scope}
    for row in records:
        scope = record_scope(row)
        try:
            check_record(row)
            valid_by_scope[scope].append(row)
        except (AssertionError, KeyError, TypeError, ZeroDivisionError) as exc:
            errors_by_scope[scope].append(dict(case=row.get("case"), rep=row.get("rep"), error=str(exc)))
    valid = valid_by_scope["standard"]
    errors = errors_by_scope["standard"]
    ready = read_json(directory / "ready.json", {})
    artifacts = read_json(directory / "artifacts.json", {})
    label = directory.name.split("-", 2)[1] if directory.name[:2].isdigit() else directory.name
    variant = launch.get("variant", {})
    config = dict(ready.get("config", {}))
    config.pop("slot_save_path", None)
    identity = dict(binary_sha256=launch.get("binary_sha256"), libraries=artifacts.get("libraries", {}),
                    variant=variant, config=config, profiled=bool(variant.get("profile")))
    engine_key = digest(identity)
    grouped = collections.defaultdict(list)
    for row in valid:
        key = (row["case"], row["request_sha256"])
        grouped[key].append(row)
    metadata = [row for row in rows if row.get("case") in ("prefill-metadata", "behavior-metadata")]
    result = dict(
        directory=str(directory), run=directory.parent.name, label=label, engine_key=engine_key,
        engine=identity, records_read=len(records), valid_records=len(valid), invalid_records=errors,
        standard_records_read=sum(record_scope(row) == "standard" for row in records),
        qualification=scoped_evidence(rows, valid_by_scope["qualification"],
                                      errors_by_scope["qualification"], "qualification"),
        supplemental=scoped_evidence(rows, valid_by_scope["supplemental"],
                                     errors_by_scope["supplemental"], "supplemental"),
        results_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        protocol_hashes=sorted({row["protocol_sha256"] for row in metadata}),
        gpu=gpu_summary(directory, valid), overall=summary(valid), behavior=behavior,
        cases=[dict(case=case, request_sha256=request_hash, **summary(items))
               for (case, request_hash), items in sorted(grouped.items())],
        concurrent_summaries=[row for row in rows if row.get("case") == "concurrent-summary"],
        completed_markers=[row["case"] for row in rows
                           if row["case"].endswith("-complete") or row["case"] == "behavior-summary"],
    )
    return result, valid


def aggregate(paths, baselines):
    blocks = []
    skipped_blocks = []
    engines = {}
    for directory in discover(paths):
        loaded = load_block(directory)
        block, records = loaded
        if block.get("skipped"):
            skipped_blocks.append(block)
            continue
        blocks.append(block)
        key = block["engine_key"]
        if key not in engines:
            engines[key] = dict(engine_key=key, engine=block["engine"], labels=set(), blocks=[], records=[])
        engines[key]["labels"].add(block["label"])
        engines[key]["blocks"].append(block["directory"])
        engines[key]["records"].extend(records)
    comparisons = []
    for target in engines.values():
        for baseline_label in baselines:
            for base in engines.values():
                if baseline_label not in base["labels"] or base["engine_key"] == target["engine_key"]:
                    continue
                if base["engine"]["profiled"] != target["engine"]["profiled"]:
                    continue
                base_by = collections.defaultdict(list)
                target_by = collections.defaultdict(list)
                for row in base["records"]:
                    base_by[(row["case"], row["request_sha256"])].append(row)
                for row in target["records"]:
                    target_by[(row["case"], row["request_sha256"])].append(row)
                common = sorted(base_by.keys() & target_by.keys())
                if not common:
                    continue
                pairs = []
                matched_base = []
                matched_target = []
                for case, request_hash in common:
                    aa = base_by[(case, request_hash)]
                    bb = target_by[(case, request_hash)]
                    sa, sb = summary(aa), summary(bb)
                    matched_base.extend(aa)
                    matched_target.extend(bb)
                    pairs.append(dict(
                        case=case, request_sha256=request_hash, baseline=sa, target=sb,
                        median_prefill_time_change_percent=100 * (sb["native_prefill_ms"]["median"] / sa["native_prefill_ms"]["median"] - 1),
                        median_ttft_change_percent=None if not sa["ttft_ms"] or not sb["ttft_ms"]
                        else 100 * (sb["ttft_ms"]["median"] / sa["ttft_ms"]["median"] - 1),
                        output_token_hash_sets_equal=sa["output_id_sha256s"] == sb["output_id_sha256s"],
                        output_text_hash_sets_equal=sa["output_text_sha256s"] == sb["output_text_sha256s"],
                    ))
                sa, sb = summary(matched_base), summary(matched_target)
                comparisons.append(dict(
                    baseline_label=baseline_label, baseline_engine_key=base["engine_key"],
                    baseline_labels=sorted(base["labels"]), target_engine_key=target["engine_key"],
                    target_labels=sorted(target["labels"]), cases=pairs,
                    matched_baseline=sa, matched_target=sb,
                    weighted_fresh_throughput_change_percent=100 * (sb["weighted_fresh_tps"] / sa["weighted_fresh_tps"] - 1),
                    matched_output_token_sets_all_equal=all(row["output_token_hash_sets_equal"] for row in pairs),
                    note="Descriptive same-request comparison. Sample counts, order, sessions, thermal conditions and independence are not assumed equal.",
                ))
    combined = []
    for engine in engines.values():
        grouped = collections.defaultdict(list)
        for row in engine["records"]:
            grouped[(row["case"], row["request_sha256"])].append(row)
        combined.append(dict(engine_key=engine["engine_key"], engine=engine["engine"],
                             labels=sorted(engine["labels"]), blocks=engine["blocks"],
                             overall=summary(engine["records"]),
                             cases=[dict(case=case, request_sha256=request_hash, **summary(items))
                                    for (case, request_hash), items in sorted(grouped.items())]))
    return dict(blocks=blocks, skipped_blocks=skipped_blocks, engines=combined, comparisons=comparisons,
                strict_cache_accounting_all_valid=all(
                    not block["invalid_records"]
                    and not block["qualification"]["invalid_timed_records"]
                    and not block["supplemental"]["invalid_timed_records"] for block in blocks),
                standard_throughput_excludes_qualification_and_supplemental=True,
                qualification_blocks=[dict(directory=block["directory"], engine_key=block["engine_key"],
                                           records=block["qualification"]["records_read"],
                                           any_explicit_failure=block["qualification"]["any_explicit_failure"])
                                      for block in blocks if block["qualification"]["records_read"]],
                supplemental_blocks=[dict(directory=block["directory"], engine_key=block["engine_key"],
                                          summary=block["supplemental"]["supplemental_timed_summary"])
                                     for block in blocks if block["supplemental"]["records_read"]],
                notes=[
                    "Per-row qualification_only=true or throughput_claim=false excludes a record from every standard throughput summary, engine aggregate and comparison; all raw qualification records and timings remain in the block qualification section.",
                    "Supplemental tail-sweep records retain separate raw data and labeled supplemental summaries. They never enter the required standard matrix or standard selected-engine rates.",
                    "Scope is per row: an unchanged standard dual/adoption phase can count even when later pause/resume or vision checks in the same block are qualification-only.",
                    "Only timed fresh-token requests enter performance aggregates; resident seeding and snapshot I/O are excluded.",
                    "Weighted prefill throughput is total actual fresh tokens divided by total native prompt time.",
                    "Generation weighted rate uses native predicted_n minus one per response, matching the native generation timer convention.",
                    "Profiled and unprofiled engines are never compared automatically.",
                    "GPU memory-controller utilization is not achieved bandwidth; request-window sample alignment is approximate.",
                    "Repeated same-request output parity is distinct from correctness or broad behavioral equivalence.",
                    "Native-driver blocks are identified by launch.json.native before reading result lines; they are described in skipped_blocks with exit status and hashes, and never enter server throughput aggregates.",
                    "Every server result line must parse as a JSON object with a string case; malformed server data remains an error.",
                    "Behavior task passed fields must be booleans; behavior-summary passed is an integer count verified against the exact task rows. Failed baseline and candidate checks remain failures regardless of token-output parity.",
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--baseline", action="append", default=None)
    args = parser.parse_args()
    result = aggregate(args.paths or DEFAULTS, args.baseline or ["prod", "previous"])
    print(json.dumps(result, sort_keys=True, indent=2))
    if not result["strict_cache_accounting_all_valid"]:
        raise SystemExit(1)
