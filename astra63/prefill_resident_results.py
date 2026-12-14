"""CPU-only aggregation with explicit resident-chain and pending-output checks."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import prefill_results as results


def chain_checks(directory, rows):
    timed = [row for row in rows if row["case"].startswith("chained-")
             and "start_ns" in row and "timings" in row]
    summaries = [row for row in rows if row["case"] == "chained-summary"]
    if not timed and not summaries:
        return []
    grouped = collections.defaultdict(list)
    for row in timed:
        grouped[row["rep"]].append(row)
    assert len(summaries) == len(grouped), ("missing or repeated chain summary", directory)
    assert len({row["rep"] for row in summaries}) == len(summaries)
    checked = []
    for final in summaries:
        sequence = sorted(grouped[final["rep"]], key=lambda row: row["turn"])
        assert [row["turn"] for row in sequence] == [0, 1, 2, 3]
        assert [row["introduced_tokens"] for row in sequence] == [128, 512, 1024, 2048]
        assert len(final["turns"]) == 4
        assert final["old_prefix_reingested"] is False
        assert final["restores_between_turns"] == 0 and final["all_output_tokens_preserved"] is True
        retained = full_history = final["initial_depth"]
        total_introduced = total_fresh = total_cached = total_generated = 0
        evidence = []
        for row, turn_summary in zip(sequence, final["turns"]):
            results.check_record(row)
            assert row["restores_between_turns"] == 0
            assert row["cached_tokens"] == retained
            assert row["pending_output_tokens"] == full_history - retained
            assert row["pending_output_tokens"] in (0, 1)
            assert row["fresh_tokens"] == row["introduced_tokens"] + row["pending_output_tokens"]
            assert row["input_tokens"] == full_history + row["introduced_tokens"]
            assert len(row["ids"]) == row["generation_tokens"]
            assert results.digest(row["ids"]) == row["ids_sha256"]
            assert turn_summary["fresh"] == row["fresh_tokens"]
            assert turn_summary["reused"] == retained
            assert turn_summary["pending_output"] == row["pending_output_tokens"]
            assert turn_summary["introduced"] == row["introduced_tokens"]
            full_history = row["input_tokens"] + len(row["ids"])
            retained = turn_summary["retained_after"]
            assert turn_summary["full_history_tokens"] == full_history
            assert full_history - retained in (0, 1)
            total_introduced += row["introduced_tokens"]
            total_fresh += row["fresh_tokens"]
            total_cached += row["cached_tokens"]
            total_generated += len(row["ids"])
            evidence.append({
                key: row[key] for key in [
                    "case", "turn", "introduced_tokens", "pending_output_tokens",
                    "fresh_tokens", "cached_tokens", "input_tokens", "generation_tokens",
                    "native_prefill_ms", "native_prefill_tps", "ttft_ms",
                    "prefill_wall_ms", "generation_tps", "request_sha256",
                    "prompt_sha256", "ids_sha256", "content_sha256"
                ]
            })
        assert final["introduced_tokens"] == total_introduced
        assert final["fresh_tokens"] == total_fresh
        assert final["cached_tokens"] == total_cached
        assert final["final_depth"] == retained and final["full_history_tokens"] == full_history
        assert full_history == final["initial_depth"] + total_introduced + total_generated
        checked.append(dict(
            directory=str(directory), rep=final["rep"], initial_depth=final["initial_depth"],
            introduced_tokens=total_introduced, actual_fresh_tokens=total_fresh,
            pending_generated_tokens_processed=total_fresh-total_introduced,
            cached_tokens_reused=total_cached, all_output_tokens_preserved=True,
            no_old_prefix_reingestion=True, restores_between_turns=0,
            final_depth=retained, final_full_history_tokens=full_history,
            all_count_and_lineage_checks_passed=True, turns=evidence,
        ))
    return checked


def aggregate(paths, baselines):
    report = results.aggregate(paths, baselines)
    assert report["strict_cache_accounting_all_valid"], "invalid native/cache records"
    all_rows = []
    chains = []
    for directory in results.discover(paths):
        block, timed = results.load_block(directory)
        if block.get("skipped"):
            continue
        rows = results.server_rows(directory / "results.jsonl")
        chains.extend(chain_checks(directory, rows))
        for row in timed:
            all_rows.append(dict(row, source_block=str(directory),
                                 engine_key=block["engine_key"], label=block["label"]))
    per_case = []
    for case in sorted({row["case"] for row in all_rows}):
        matching = [row for row in all_rows if row["case"] == case]
        groups = collections.defaultdict(list)
        for row in matching:
            groups[row["engine_key"]].append(row)
        request_hashes = sorted({row["request_sha256"] for row in matching})
        per_case.append(dict(
            case=case, request_hashes=request_hashes,
            all_requests_identical=len(request_hashes) == 1,
            all_output_ids_identical=len({row["ids_sha256"] for row in matching}) == 1,
            all_output_text_identical=len({row["content_sha256"] for row in matching}) == 1,
            engines=[
                dict(engine_key=key, labels=sorted({row["label"] for row in members}),
                     actual_fresh_counts=sorted({row["fresh_tokens"] for row in members}),
                     introduced_counts=sorted({row["introduced_tokens"] for row in members
                                               if "introduced_tokens" in row}),
                     pending_generated_counts=sorted({row["pending_output_tokens"] for row in members
                                                      if "pending_output_tokens" in row}),
                     cached_counts=sorted({row["cached_tokens"] for row in members}),
                     **results.summary(members))
                for key, members in sorted(groups.items())
            ],
        ))
    report.update(
        chain_lineage_checks=chains, request_and_output_comparison_by_case=per_case,
        source_blocks=[str(path) for path in paths],
        resident_analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        aggregation_script_sha256=hashlib.sha256(Path(results.__file__).read_bytes()).hexdigest(),
        interpretation="Fresh rates use actual native prompt_n, including a previously generated pending token when it still needs evaluation. Introduced user-context tokens and pending generated tokens are reported separately. Every generated ID is preserved in the uninterrupted chain. Cross-engine output parity is interpretable as a matched-request comparison only where request hashes agree; divergent histories are not silently dropped.",
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--baseline", action="append", default=None)
    args = parser.parse_args()
    print(json.dumps(aggregate(args.paths, args.baseline or ["prod", "previous", "prefillv4"]),
                     indent=2, sort_keys=True))
