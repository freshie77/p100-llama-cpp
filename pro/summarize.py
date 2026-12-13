#!/usr/bin/env python3
"""Summarize recorded measurements without inventing missing observations."""
import argparse
import collections
import json
import math
from pathlib import Path
import statistics

def quantile(values, probability):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * probability
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)

def distribution(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not values:
        return {"n": 0}
    return {"n": len(values), "min": min(values), "median": statistics.median(values),
            "p95": quantile(values, .95), "max": max(values),
            "mean": statistics.mean(values), "values": values}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    rows = []
    failures = []
    for measurement in sorted(args.results.glob("*/measurements.jsonl")):
        run = measurement.parent
        launch = json.loads((run / "launch.json").read_text())
        for line in measurement.read_text().splitlines():
            row = json.loads(line)
            row["variant"] = launch["label"]
            row["block"] = launch["block"]
            row["run"] = run.name
            rows.append(row)
        if not (run / "complete.json").exists():
            failures.append(run.name)
    groups = collections.defaultdict(list)
    for row in rows:
        if "ttft_ms" in row:
            groups[(row["variant"], row["case"])].append(row)
    summary = {}
    for (variant, case), items in sorted(groups.items()):
        data = {"ttft_ms": distribution([r["ttft_ms"] for r in items]),
                "total_ms": distribution([r["total_ms"] for r in items])}
        for name in ["prompt_per_second", "predicted_per_second", "prompt_ms", "predicted_ms",
                     "prompt_n", "predicted_n", "cache_n"]:
            data[name] = distribution([r.get("timings", {}).get(name) for r in items])
        summary.setdefault(variant, {})[case] = data
    comparison = {}
    for case, baseline in summary.get("baseline", {}).items():
        candidate = summary.get("candidate", {}).get(case)
        if candidate:
            comparison[case] = {}
            for metric in ["ttft_ms", "total_ms", "predicted_per_second", "prompt_per_second"]:
                a, b = baseline[metric].get("median"), candidate[metric].get("median")
                comparison[case][metric] = {"baseline_median": a, "candidate_median": b,
                    "candidate_change_percent": None if not a or b is None else (b / a - 1) * 100}
    exact = collections.defaultdict(dict)
    for row in rows:
        if "ttft_ms" in row:
            exact[(row["block"], row["case"], row["rep"], row["request"])][row["variant"]] = row
    matches = []
    for key, pair in sorted(exact.items()):
        if "baseline" in pair and "candidate" in pair:
            a, b = pair["baseline"], pair["candidate"]
            matches.append({"block": key[0], "case": key[1], "rep": key[2], "request": key[3],
                            "same_text": a["content"] == b["content"], "baseline_digest": a["digest"],
                            "candidate_digest": b["digest"], "same_finish": a["finish"] == b["finish"]})
    result = {"schema": "pro.benchmark-summary.v1", "input": str(args.results),
              "incomplete_runs": failures, "distributions": summary, "comparisons": comparison,
              "matched_request_text_checks": matches,
              "overlap": [r for r in rows if r["case"] == "overlap"],
              "notes": ["Cold server startup is in startup.json, separate from per-request TTFT.",
                        "Same text is a numerical/output check, not proof of autobiographical factual accuracy.",
                        "The shared native corpus does not inject Andrew's Runtime memory foundation.",
                        "p95 is an interpolated sample statistic; small sample counts limit generalization."]}
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end="")

if __name__ == "__main__":
    main()
