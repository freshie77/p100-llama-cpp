#!/usr/bin/env python3
"""Count exact-model dense products and combine them with isolated GEMM evidence."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "measurements/manifest.json"
DEFAULT_SWEEP = HERE.parent.parent / "runs/prefill-compute03"
ROLE_RECURRENT = (
    "attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "ssm_out",
    "ffn_up", "ffn_gate", "ffn_down",
)
ROLE_ATTENTION = (
    "attn_q", "attn_k", "attn_v", "attn_output",
    "ffn_up", "ffn_gate", "ffn_down",
)
HARDWARE_SOURCE = "https://developer.nvidia.com/blog/inside-pascal/"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def model_budget(manifest):
    kv = manifest["gguf"]["kv"]
    tensors = manifest["gguf"]["tensors"]
    assert kv["general.architecture"] == "qwen35"
    assert kv["qwen35.block_count"] == 32
    blocks = []
    shapes = Counter()
    categories = Counter()
    for layer in range(kv["qwen35.block_count"]):
        recurrent = f"blk.{layer}.ssm_out.weight" in tensors
        roles = ROLE_RECURRENT if recurrent else ROLE_ATTENTION
        products = []
        for role in roles:
            name = f"blk.{layer}.{role}.weight"
            dims, quant, _ = tensors[name]
            assert len(dims) == 2
            k, m = dims
            products.append({
                "tensor": name, "output_m": m, "reduction_k": k,
                "fresh_query_n": "N", "gemm_count": 1, "ggml_type": quant,
                "macs_per_fresh_token": m * k,
                "flops_per_fresh_token": 2 * m * k,
            })
            shapes[(m, k)] += 1
            categories["ffn" if role.startswith("ffn_") else
                       "recurrent_projections" if recurrent else
                       "attention_projections"] += 2 * m * k
        blocks.append({
            "layer": layer, "type": "gated_delta_net" if recurrent else "full_attention",
            "gemm_count": len(products),
            "flops_per_fresh_token": sum(x["flops_per_fresh_token"] for x in products),
            "products": products,
        })
    all_2d_block_weights = {
        name for name, info in tensors.items()
        if name.startswith("blk.") and name.endswith(".weight")
        and len(info[0]) == 2 and not name.endswith("ssm_conv1d.weight")
    }
    counted = {x["tensor"] for block in blocks for x in block["products"]}
    assert counted == all_2d_block_weights, (counted - all_2d_block_weights, all_2d_block_weights - counted)
    output_shape = tensors["output.weight"][0]
    full_attention_blocks = sum(x["type"] == "full_attention" for x in blocks)
    query_heads = kv["qwen35.attention.head_count"]
    key_dim = kv["qwen35.attention.key_length"]
    value_dim = kv["qwen35.attention.value_length"]
    attention_per_pair = 2 * full_attention_blocks * query_heads * (key_dim + value_dim)
    return {
        "blocks": blocks,
        "shape_counts": [
            {"output_m": m, "reduction_k": k, "gemm_count": count,
             "flops_per_fresh_token": count * 2 * m * k}
            for (m, k), count in sorted(shapes.items())
        ],
        "category_flops_per_fresh_token": dict(categories),
        "gemm_count_per_microbatch": sum(shapes.values()),
        "projection_macs_per_fresh_token": sum(categories.values()) // 2,
        "projection_flops_per_fresh_token": sum(categories.values()),
        "last_query_output_projection": {
            "shape_k_m": output_shape,
            "flops_per_output_query": 2 * math.prod(output_shape),
            "note": "One final prompt query normally requests logits; not charged to every fresh token.",
        },
        "attention_flops_per_query_key_pair_all_layers": attention_per_pair,
        "excluded": [
            "Input embedding is a row gather, not a vocabulary-wide matrix multiplication.",
            "Convolution, GDN recurrence, normalization, activation, RoPE, softmax, copies, dequantization, scheduling and allocation are excluded.",
            "Vision projector is not executed on these text-only prompts.",
            "Attention dynamic QK/PV products are modeled separately with full causal coverage.",
            "No speculative MTP block is executed by the main Qwen3.5 forward graph.",
        ],
    }, shapes

def classical_bounds(budget, peak, lengths, depths, deltas):
    base_flops = budget["projection_flops_per_fresh_token"]
    pair_flops = budget["attention_flops_per_query_key_pair_all_layers"]
    head_flops = budget["last_query_output_projection"]["flops_per_output_query"]
    def row(history, fresh):
        pairs = history * fresh + fresh * (fresh + 1) // 2
        attention = pairs * pair_flops
        total = base_flops * fresh + attention + head_flops
        return {
            "resident_tokens": history, "fresh_tokens": fresh,
            "causal_query_key_pairs": pairs,
            "projection_flops": base_flops * fresh,
            "useful_attention_flops": attention,
            "one_output_query_flops": head_flops,
            "ideal_arithmetic_ms": total / peak * 1000,
            "ideal_fresh_tokens_per_second": fresh * peak / total,
        }
    return {
        "projection_only_tokens_per_second": peak / base_flops,
        "uncached": [row(0, n) for n in lengths],
        "incremental": [row(h, n) for h in depths for n in deltas],
        "qualifications": [
            "Conditional lower wall-time / upper throughput bounds for conventional dense products at the specified clock, with one FMA counted as two arithmetic operations.",
            "Not an absolute bound on all possible algorithms: an algebraic reformulation could change the operation count.",
            "Assumes every counted product sustains packed FP16 peak; recurrent state and other FP32 work are not charged.",
            "Useful causal attention excludes masked future-key work; real tiled implementations can execute more products.",
            "Ignores memory traffic, launches, synchronization, normalization, nonlinear operations and dequantization.",
            "Resident cached tokens are never counted as fresh tokens, but their K/V attention work is included.",
        ],
    }

def read_sweep(path):
    files = [path] if path.is_file() else sorted(path.rglob("*.jsonl")) if path.exists() else []
    rows = []
    for file in files:
        for lineno, line in enumerate(file.read_text().splitlines(), 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if all(x in row for x in ("m", "n", "k", "candidate_ms", "baseline_ms")) and row.get("status") == 0:
                row = dict(row)
                row["source"] = str(file)
                row["line"] = lineno
                rows.append(row)
    return rows, files

def empirical_budget(path, shapes, budget, peak):
    rows, files = read_sweep(path)
    by_shape = defaultdict(list)
    for row in rows:
        if (row["m"], row["k"]) in shapes and row.get("nonfinite", 0) == 0:
            by_shape[(row["n"], row["m"], row["k"])].append(row)
    batches = []
    projection_flops = budget["projection_flops_per_fresh_token"]
    for n in sorted({key[0] for key in by_shape}):
        shape_rows = []
        sums = Counter()
        covered_flops = 0
        for (m, k), count in sorted(shapes.items()):
            samples = by_shape.get((n, m, k), [])
            if not samples:
                continue
            flops = 2 * m * k
            covered_flops += flops * count
            baseline = statistics.median(x["baseline_ms"] for x in samples)
            def total_ms(x):
                return x["candidate_ms"] + (x["transpose_ms"] if x["layout"] == 1 else 0)
            same = [x for x in samples if x.get("different_from_default") == 0]
            best_same = min(same, key=total_ms) if same else None
            best_finite = min(samples, key=total_ms)
            def selection(x):
                if x is None:
                    return None
                return {
                    "layout": x["layout"], "algo": x["algo"],
                    "gemm_only_ms": x["candidate_ms"],
                    "transpose_ms_charged": x["transpose_ms"] if x["layout"] == 1 else 0,
                    "total_ms": total_ms(x), "different_from_default": x.get("different_from_default"),
                    "nrmse_fp32": x.get("nrmse_fp32"),
                    "source": x["source"], "line": x["line"],
                }
            sums["baseline_ms"] += count * baseline
            sums["same_output_ms"] += count * (total_ms(best_same) if best_same else baseline)
            sums["fastest_finite_unqualified_ms"] += count * total_ms(best_finite)
            shape_rows.append({
                "output_m": m, "reduction_k": k, "count_per_forward": count,
                "successful_sweep_rows": len(samples), "baseline_median_ms": baseline,
                "baseline_tflops": 2 * m * k * n / (baseline * 1e9),
                "fastest_same_output": selection(best_same),
                "fastest_finite_unqualified": selection(best_finite),
            })
        missing_flops = projection_flops - covered_flops
        ideal_unmeasured_ms = missing_flops * n / peak * 1000
        scenarios = {}
        for name, measured_ms in sums.items():
            projected_ms = measured_ms + ideal_unmeasured_ms
            scenarios[name] = {
                "measured_shapes_weighted_ms": measured_ms,
                "unmeasured_shapes_ideal_ms": ideal_unmeasured_ms,
                "projection_time_ms_with_ideal_unmeasured_shapes": projected_ms,
                "projection_only_tokens_per_second": n * 1000 / projected_ms,
            }
        batches.append({
            "fresh_query_n": n,
            "measured_fraction_of_projection_flops": covered_flops / projection_flops,
            "shape_rows": shape_rows, "scenarios": scenarios,
        })
    return {
        "path": str(path), "exists": path.exists(),
        "files": [str(x) for x in files], "successful_rows": len(rows), "batches": batches,
        "qualifications": [
            "Weighted isolated GEMM measurements are an empirical compute-only projection, not measured end-to-end prefill.",
            "Unmeasured shapes are optimistically charged at ideal packed FP16 peak.",
            "NN candidates are charged their measured transpose cost per call; no unimplemented fusion benefit is credited.",
            "Fastest finite candidates are explicitly unqualified: finite output and FP32-reference error alone do not establish model-level correctness.",
            "Same-output selection means bitwise same only on the sweep input, not on all model activations.",
            "All scenarios exclude dynamic attention, recurrent state, dequantization and host/runtime overhead.",
        ],
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--sweep", type=Path, default=DEFAULT_SWEEP)
    parser.add_argument("--clock-mhz", type=float, default=1328)
    parser.add_argument("--sms", type=int, default=56)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    budget, shapes = model_budget(manifest)
    peak = args.sms * 64 * 2 * 2 * args.clock_mhz * 1e6
    source = HERE.parent / "llama.cpp/src/models/qwen35.cpp"
    context_source = HERE.parent / "llama.cpp/src/llama-context.cpp"
    result = {
        "method": "exact tensor geometry, main Qwen3.5 graph, conventional dense MAC count",
        "model_sha256": manifest["model_sha256"],
        "manifest": {"path": str(args.manifest), "sha256": sha(args.manifest)},
        "graph_source": {"path": str(source), "sha256": sha(source)},
        "default_unmasked_last_layer": "cparams.embeddings_nextn_masked = false;" in context_source.read_text(),
        "hardware_bound_inputs": {
            "sms": args.sms, "clock_mhz": args.clock_mhz, "fp32_cores_per_sm": 64,
            "packed_fp16_lanes_per_fp32_core": 2, "flops_per_fma": 2,
            "ideal_fp16_tflops": peak / 1e12, "architecture_reference": HARDWARE_SOURCE,
            "clock_note": "1328MHz is the experiment's observed clock, not the PCIe card's advertised base clock.",
        },
        "model": budget,
        "classical_arithmetic_bounds": classical_bounds(
            budget, peak, [512, 1024, 2048, 4096, 8192, 16384, 32768, 64000],
            [8192, 16384, 32768, 60000], [128, 512, 1024, 2048]),
        "empirical_gemm_projection": empirical_budget(args.sweep, shapes, budget, peak),
    }
    print(json.dumps(result, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
