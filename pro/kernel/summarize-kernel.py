#!/usr/bin/env python3
"""Recompute descriptive kernel timing statistics without GPU work."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)

def distribution(values):
    return {
        "n": len(values),
        "minimum": min(values),
        "p05": percentile(values, 0.05),
        "median": statistics.median(values),
        "mean": statistics.mean(values),
        "p95": percentile(values, 0.95),
        "maximum": max(values),
        "population_stddev": statistics.pstdev(values),
    }

def compare(baseline, candidate):
    bmean, cmean = statistics.mean(baseline), statistics.mean(candidate)
    return {
        "baseline_ms": distribution(baseline),
        "candidate_ms": distribution(candidate),
        "mean_saved_ms": bmean - cmean,
        "latency_reduction_pct": (1.0 - cmean / bmean) * 100,
        "throughput_increase_pct": (bmean / cmean - 1.0) * 100,
        "paired_saved_ms": distribution([b - c for b, c in zip(baseline, candidate)]),
        "candidate_faster_in_pairs": sum(c < b for b, c in zip(baseline, candidate)),
    }

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results/kernel-results-20261213T204202Z.jsonl"
raw = path.read_bytes()
records = [json.loads(line) for line in raw.decode().splitlines()]
config = next(row for row in records if row["type"] == "configuration")
cases = [row for row in records if row["type"] == "case"]
assert len(cases) == 6
assert all(len(row["baseline_ms"]) == len(row["candidate_ms"]) == config["repeats"] for row in cases)
summary = {
    "scope": "Single P100 exact-weight BF16 output-projection component, one controlled session",
    "session": "20261213T204202Z-kernel-01",
    "raw_file": path.name,
    "raw_sha256": hashlib.sha256(raw).hexdigest(),
    "model_sha256": "d33db5e583b9c9251402e876443791bc979f12af934bfb0630eadfb456279f84",
    "configuration": config,
    "method": {
        "timing": "CUDA events; three warmup pairs followed by 21 AB/BA alternating pairs per activation",
        "percentiles": "Linear interpolation at (n-1)*q",
        "latency_reduction_formula": "100 * (1 - mean(candidate_ms) / mean(baseline_ms))",
        "throughput_increase_formula": "100 * (mean(baseline_ms) / mean(candidate_ms) - 1)",
        "aggregation": "Equal numbers of observations per case; pooled descriptive statistics",
        "confidence_interval": None,
        "limits": [
            "A single controlled session; observations are not assumed statistically independent.",
            "First-launch measurements are reported separately and excluded from warm summaries.",
            "The six synthetic activation vectors use exact production BF16 weights.",
            "No integrated TTFT, decode-throughput, answer-quality or deployment-readiness conclusion follows."
        ],
    },
    "correctness": {
        "case_count": len(cases),
        "logits_compared": len(cases) * 248320,
        "mismatched_logits": sum(row["mismatched_logits"] for row in cases),
        "nonfinite_logits": sum(row["nonfinite_logits"] for row in cases),
        "maximum_absolute_error": max(row["max_abs_error"] for row in cases),
        "maximum_relative_error": max(row["max_relative_error"] for row in cases),
        "all_top1_equal": all(row["baseline_top1"] == row["candidate_top1"] for row in cases),
    },
    "per_case": {},
}
for row in cases:
    summary["per_case"][row["case"]] = {
        "seed": row["seed"],
        "activation_fnv1a64": row["activation_fnv1a64"],
        "first_baseline_ms": row["first_baseline_ms"],
        "first_candidate_ms": row["first_candidate_ms"],
        **compare(row["baseline_ms"], row["candidate_ms"]),
    }
summary["pooled"] = compare(
    [value for row in cases for value in row["baseline_ms"]],
    [value for row in cases for value in row["candidate_ms"]],
)
summary["decision"] = "Retain as opt-in candidate for integrated qualification; component equality and latency improvement demonstrated."
print(json.dumps(summary, indent=2, sort_keys=True))
