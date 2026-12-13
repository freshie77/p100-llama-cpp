#!/usr/bin/env python3
"""Compare complete synthetic native template/tokenizer artifacts, read-only."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import template_checks as checks

def compare(reference, candidate):
    reference, candidate = Path(reference), Path(candidate)
    a = json.loads((reference / "result.json").read_text())
    b = json.loads((candidate / "result.json").read_text())
    result = {
        "reference": str(reference),
        "candidate": str(candidate),
        "complete_qualified_inputs": bool(a.get("complete") and a.get("ok") and b.get("complete") and b.get("ok")),
        "template_fingerprint_equal": a["template_sha256"] == b["template_sha256"],
        "fixture_fingerprint_equal": a["fixture_sha256"] == b["fixture_sha256"],
        "cases": {},
    }
    for mode in ("append-true", "append-false"):
        for form in ("object", "string"):
            name = mode + "-" + form
            prompt_a = (reference / (name + ".txt")).read_bytes()
            prompt_b = (candidate / (name + ".txt")).read_bytes()
            ids_a = json.loads((reference / (name + "-ids.json")).read_text())
            ids_b = json.loads((candidate / (name + "-ids.json")).read_text())
            result["cases"][name] = {
                "full_rendered_bytes_equal": prompt_a == prompt_b,
                "full_token_id_arrays_equal": ids_a == ids_b,
                "reference_prompt_sha256": checks.sha_bytes(prompt_a),
                "candidate_prompt_sha256": checks.sha_bytes(prompt_b),
                "reference_token_count": len(ids_a),
                "candidate_token_count": len(ids_b),
            }
    result["ok"] = (result["complete_qualified_inputs"] and result["template_fingerprint_equal"]
        and result["fixture_fingerprint_equal"]
        and all(case["full_rendered_bytes_equal"] and case["full_token_id_arrays_equal"] for case in result["cases"].values()))
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(args.reference, args.candidate)
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end="")
    if not result["ok"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
