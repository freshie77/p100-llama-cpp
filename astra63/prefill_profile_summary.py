"""Reproduce prefill operation attribution from native timings and nvprof GPU traces."""
import argparse
import bisect
import collections
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COMPUTE_BUDGET = Path(__file__).resolve().parent / "prefill_measurements/compute_budget.json"
DEFAULTS = (
    ROOT / "runs/prefill-profile02/00-profile-profile8192",
    ROOT / "runs/prefill-incremental01/01-profile-inc-60000",
)
N_VOCAB = 248320
TIME_US = {"ns": 0.001, "us": 1.0, "ms": 1000.0, "s": 1000000.0}
SIZE_BYTES = {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3,
              "KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3}


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load_trace(path):
    with path.open(newline="") as source:
        for line in source:
            if line.startswith('"Start","Duration",'):
                header = next(csv.reader([line]))
                break
        else:
            raise ValueError("nvprof Start/Duration header is missing")
        reader = csv.DictReader(source, fieldnames=header)
        units = next(reader)
        time_factor = TIME_US[units["Start"]]
        duration_factor = TIME_US[units["Duration"]]
        size_factor = SIZE_BYTES[units["Size"]]
        events = []
        for row in reader:
            if not row.get("Start") or not row.get("Duration"):
                continue
            start = float(row["Start"]) * time_factor
            duration = float(row["Duration"]) * duration_factor
            event = dict(start_us=start, duration_us=duration, end_us=start + duration,
                         name=row["Name"], stream=row["Stream"],
                         registers=None if not row["Registers Per Thread"] else int(row["Registers Per Thread"]),
                         block=[int(row.get("Block " + axis) or 0) for axis in "XYZ"],
                         grid=[int(row.get("Grid " + axis) or 0) for axis in "XYZ"],
                         static_smem_value=None if not row["Static SMem"] else float(row["Static SMem"]),
                         dynamic_smem_value=None if not row["Dynamic SMem"] else float(row["Dynamic SMem"]),
                         transfer_bytes_rounded=None if not row["Size"] else float(row["Size"]) * size_factor,
                         correlation=row.get("Correlation_ID"))
            events.append(event)
    events.sort(key=lambda row: row["start_us"])
    return units, events


def logits_groups(events):
    # nvprof prints transfer sizes rounded to six decimal places in its chosen unit.
    copies = [row for row in events
              if row["name"] == "[CUDA memcpy DtoH]"
              and row["transfer_bytes_rounded"] is not None
              and abs(row["transfer_bytes_rounded"] - N_VOCAB * 4) < 1024]
    groups = []
    for row in copies:
        if not groups or row["start_us"] - groups[-1][-1]["start_us"] > 100000:
            groups.append([])
        groups[-1].append(row)
    return groups


def selected_events(events, start, end):
    return [row for row in events if row["start_us"] >= start and row["end_us"] <= end + 0.001]


def interval_union_us(events, start, end):
    ranges = sorted((max(start, row["start_us"]), min(end, row["end_us"]))
                    for row in events if row["end_us"] > start and row["start_us"] < end)
    total = 0.0
    previous_end = start
    for left, right in ranges:
        if right > previous_end:
            total += right - max(left, previous_end)
            previous_end = right
    return total


def overlap_diagnostics(tagged_events, start, end):
    """Elapsed activity and observed interval concurrency, not SM occupancy.

    Events are half-open intervals. The sweep rounds relative boundaries to one
    picosecond only to avoid floating-point pseudo-overlaps at touching edges.
    Duration sums and interval unions retain the original trace timestamps.
    """
    if end < start:
        raise ValueError("reversed profiling interval")
    by_category = collections.defaultdict(list)
    by_stream = collections.defaultdict(list)
    boundaries = collections.defaultdict(list)
    duration_sum_us = 0.0
    for row, category in tagged_events:
        left, right = max(start, row["start_us"]), min(end, row["end_us"])
        if right <= left:
            continue
        stream = str(row.get("stream", "unknown"))
        is_kernel = not row["name"].startswith("[CUDA ")
        by_category[category].append(row)
        by_stream[stream].append(row)
        duration_sum_us += right - left
        boundaries[round(left - start, 6)].append((1, category, stream, is_kernel))
        boundaries[round(right - start, 6)].append((-1, category, stream, is_kernel))

    active_categories = collections.Counter()
    active_streams = collections.Counter()
    category_streams = collections.defaultdict(collections.Counter)
    event_hist = collections.Counter()
    kernel_hist = collections.Counter()
    stream_hist = collections.Counter()
    category_hist = collections.defaultdict(collections.Counter)
    category_exclusive_us = collections.Counter()
    category_shared_us = collections.Counter()
    category_peak_streams = collections.Counter()
    active_events = active_kernels = 0
    previous = 0.0
    cross_category_overlap_us = 0.0
    peak_categories = 0

    for instant in sorted(boundaries):
        duration = instant - previous
        if duration > 0 and active_events:
            event_hist[active_events] += duration
            kernel_hist[active_kernels] += duration
            stream_hist[len(active_streams)] += duration
            category_count = len(active_categories)
            peak_categories = max(peak_categories, category_count)
            if category_count > 1:
                cross_category_overlap_us += duration
            for category, count in active_categories.items():
                category_hist[category][count] += duration
                target = category_shared_us if category_count > 1 else category_exclusive_us
                target[category] += duration
                category_peak_streams[category] = max(
                    category_peak_streams[category], len(category_streams[category]))
        for direction, category, stream, is_kernel in boundaries[instant]:
            active_events += direction
            active_kernels += direction * is_kernel
            for counter, key in ((active_categories, category), (active_streams, stream),
                                 (category_streams[category], stream)):
                counter[key] += direction
                if counter[key] == 0:
                    del counter[key]
        previous = instant
    if active_events or active_kernels or active_categories or active_streams:
        raise AssertionError("unbalanced activity interval sweep")

    def milliseconds(histogram):
        return {str(count): value / 1000 for count, value in sorted(histogram.items())}

    all_rows = [row for rows in by_category.values() for row in rows]
    active_us = interval_union_us(all_rows, start, end)
    category_unions_us = {category: interval_union_us(rows, start, end)
                          for category, rows in by_category.items()}
    categories = {}
    for category, rows in by_category.items():
        union_us = category_unions_us[category]
        summed_us = sum(min(end, row["end_us"]) - max(start, row["start_us"]) for row in rows)
        histogram = category_hist[category]
        categories[category] = dict(
            duration_sum_ms=summed_us / 1000,
            interval_union_ms=union_us / 1000,
            sum_minus_union_ms=max(0.0, summed_us - union_us) / 1000,
            overlapped_active_ms=sum(value for count, value in histogram.items() if count > 1) / 1000,
            exclusive_of_other_categories_ms=category_exclusive_us[category] / 1000,
            shared_with_other_categories_ms=category_shared_us[category] / 1000,
            mean_simultaneous_events_when_active=None if not union_us else summed_us / union_us,
            max_simultaneous_events=max(histogram, default=0),
            max_simultaneous_streams=category_peak_streams[category],
            active_time_by_event_count_ms=milliseconds(histogram),
        )
    overlap_us = sum(value for count, value in event_hist.items() if count > 1)
    attention_rows = [row for category, rows in by_category.items()
                      if category.startswith("attention_") for row in rows]
    flash_rows = [row for row in all_rows if "flash_attn_" in row["name"]]
    return dict(
        flash_attention_kernel_interval_union_ms=interval_union_us(flash_rows, start, end) / 1000,
        flash_attention_kernel_duration_sum_ms=sum(row["duration_us"] for row in flash_rows) / 1000,
        attention_with_flash_interval_union_ms=interval_union_us(attention_rows + flash_rows, start, end) / 1000,
        category_interval_union_ms={category: value / 1000 for category, value in category_unions_us.items()},
        attention_interval_union_ms=interval_union_us(attention_rows, start, end) / 1000,
        category_concurrency=categories,
        cuda_concurrency=dict(
            interval_union_ms=active_us / 1000,
            duration_sum_ms=duration_sum_us / 1000,
            sum_minus_union_ms=max(0.0, duration_sum_us - active_us) / 1000,
            overlapped_active_ms=overlap_us / 1000,
            fraction_of_active_time_with_overlap=None if not active_us else overlap_us / active_us,
            mean_simultaneous_events_when_active=None if not active_us else duration_sum_us / active_us,
            max_simultaneous_events=max(event_hist, default=0),
            max_simultaneous_kernel_events=max(kernel_hist, default=0),
            max_simultaneous_streams=max(stream_hist, default=0),
            max_simultaneous_categories=peak_categories,
            cross_category_overlapped_active_ms=cross_category_overlap_us / 1000,
            sum_category_interval_unions_ms=sum(category_unions_us.values()) / 1000,
            category_union_sum_minus_overall_union_ms=max(
                0.0, sum(category_unions_us.values()) - active_us) / 1000,
            active_time_by_event_count_ms=milliseconds(event_hist),
            active_time_by_kernel_count_ms=milliseconds(kernel_hist),
            active_time_by_stream_count_ms=milliseconds(stream_hist),
            diagnostic_boundary_rounding_us=0.000001,
        ),
        stream_activity=[
            dict(stream=stream, event_count=len(rows),
                 duration_sum_ms=sum(min(end, row["end_us"]) - max(start, row["start_us"])
                                     for row in rows) / 1000,
                 interval_union_ms=interval_union_us(rows, start, end) / 1000)
            for stream, rows in sorted(by_stream.items())
        ],
    )


def check_overlap_diagnostics():
    def event(start, end, stream, name="kernel"):
        return dict(start_us=start, end_us=end, duration_us=end-start, stream=str(stream), name=name)

    tagged = [
        (event(0, 10, 1), "projection_gemm"),
        (event(5, 15, 2), "projection_gemm"),
        (event(8, 12, 3), "attention_pv_gemm"),
        (event(15, 20, 4, "[CUDA memcpy DtoH]"), "host_transfers"),
    ]
    result = overlap_diagnostics(tagged, 0, 20)
    overall = result["cuda_concurrency"]
    expected = dict(interval_union_ms=0.020, duration_sum_ms=0.029,
                    sum_minus_union_ms=0.009, overlapped_active_ms=0.007,
                    cross_category_overlapped_active_ms=0.004,
                    category_union_sum_minus_overall_union_ms=0.004)
    for key, value in expected.items():
        assert math.isclose(overall[key], value, abs_tol=1e-12), (key, overall[key], value)
    assert overall["max_simultaneous_events"] == 3
    assert overall["max_simultaneous_kernel_events"] == 3
    assert overall["max_simultaneous_streams"] == 3
    assert overall["active_time_by_event_count_ms"] == {"1": 0.013, "2": 0.005, "3": 0.002}
    projection = result["category_concurrency"]["projection_gemm"]
    assert math.isclose(projection["interval_union_ms"], 0.015)
    assert math.isclose(projection["overlapped_active_ms"], 0.005)
    assert math.isclose(projection["exclusive_of_other_categories_ms"], 0.011)
    assert math.isclose(result["attention_interval_union_ms"], 0.004)
    clipped = overlap_diagnostics(tagged, 6, 16)["cuda_concurrency"]
    assert math.isclose(clipped["interval_union_ms"], 0.010)
    assert math.isclose(clipped["duration_sum_ms"], 0.018)
    four_pv = overlap_diagnostics([(event(0, 10, stream), "attention_pv_gemm")
                                   for stream in range(4)], 0, 10)
    assert math.isclose(four_pv["attention_interval_union_ms"], 0.010)
    assert math.isclose(four_pv["cuda_concurrency"]["duration_sum_ms"], 0.040)
    assert four_pv["cuda_concurrency"]["max_simultaneous_streams"] == 4
    assert four_pv["cuda_concurrency"]["cross_category_overlapped_active_ms"] == 0
    touching = overlap_diagnostics([(event(0, 5, 1), "a"), (event(5, 10, 2), "b")], 0, 10)
    assert touching["cuda_concurrency"]["max_simultaneous_events"] == 1
    assert touching["cuda_concurrency"]["overlapped_active_ms"] == 0
    empty = overlap_diagnostics([], 0, 10)["cuda_concurrency"]
    assert empty["interval_union_ms"] == 0 and empty["max_simultaneous_events"] == 0
    return dict(status="pass", cases=["overlap_within_and_between_categories",
                                    "three_streams", "four_pv_streams", "clipped_window",
                                    "touching_edges", "empty"])


def gemm(name):
    return "gemm" in name.lower() and "fattn_gemm" not in name


def classify(events, start=None, end=None):
    start = min((row["start_us"] for row in events), default=0.0) if start is None else start
    end = max((row["end_us"] for row in events), default=start) if end is None else end
    tagged_events = []
    totals = collections.Counter()
    counts = collections.Counter()
    kernel_totals = collections.Counter()
    kernel_counts = collections.Counter()
    kernel_registers = collections.defaultdict(set)
    kernel_blocks = collections.defaultdict(set)
    shape_totals = collections.Counter()
    shape_counts = collections.Counter()
    transfer_bytes = collections.Counter()
    groups = []
    active = None
    warnings = []
    for row in events:
        name = row["name"]
        if "fattn_gemm_q_to_f16" in name:
            if active is not None:
                raise AssertionError("nested attention spans")
            active = dict(start_us=row["start_us"], end_us=None, kernels=0, duration_us=0.0)
        if active is not None:
            if gemm(name):
                # Pascal cuBLAS names expose TN QK and NN PV contractions.
                if name.endswith("_tn"):
                    category = "attention_qk_gemm"
                elif name.endswith("_nn"):
                    category = "attention_pv_gemm"
                else:
                    category = "attention_other_gemm"
            elif "softmax" in name:
                category = "attention_softmax"
            elif "accum_O" in name:
                category = "attention_accumulation"
            else:
                category = "attention_other"
            active["kernels"] += 1
            active["duration_us"] += row["duration_us"]
        elif "fattn_gemm_mask" in name:
            category = "attention_mask"
        elif gemm(name):
            category = "projection_gemm"
        elif "dequant" in name:
            category = "weight_dequantization"
        elif "gated_delta_net" in name or "gp100_gdn_" in name:
            category = "gated_delta_net"
        elif "convert_unary" in name:
            category = "activation_conversions"
        elif "memcpy" in name:
            category = "host_transfers" if ("HtoD" in name or "DtoH" in name) else "device_transfers"
        elif "mul_mat_vec" in name:
            category = "output_projection"
        elif "rms_norm" in name or "l2_norm" in name:
            category = "normalization"
        elif "ssm_conv" in name:
            category = "convolution"
        elif "unary" in name or "bin_bcast" in name or "softplus" in name:
            category = "activation_elementwise"
        else:
            category = "other"
        tagged_events.append((row, category))
        totals[category] += row["duration_us"] / 1000
        counts[category] += 1
        key = (category, name)
        kernel_totals[key] += row["duration_us"] / 1000
        kernel_counts[key] += 1
        if row["registers"] is not None:
            kernel_registers[key].add(row["registers"])
            kernel_blocks[key].add(tuple(row["block"]))
        shape = (category, name, tuple(row["grid"]), tuple(row["block"]), row["registers"],
                 row["static_smem_value"], row["dynamic_smem_value"])
        shape_totals[shape] += row["duration_us"] / 1000
        shape_counts[shape] += 1
        if row["transfer_bytes_rounded"] is not None and "memcpy" in name:
            transfer_bytes[name] += row["transfer_bytes_rounded"]
        if "fattn_gemm_finalize" in name:
            if active is None:
                raise AssertionError("attention finalize has no matching start")
            active["end_us"] = row["end_us"]
            groups.append(active)
            active = None
    if active is not None:
        raise AssertionError("prefill boundary cuts an attention span")
    if counts["gated_delta_net"] and counts["gated_delta_net"] % 24:
        warnings.append("GDN count is not a multiple of24; inspect phase boundaries or changed dispatch")
    overlap = overlap_diagnostics(tagged_events, start, end)
    return dict(
        **overlap,
        category_ms=dict(totals), category_counts=dict(counts),
        attention_groups=groups, attention_ms=sum(v for k, v in totals.items() if k.startswith("attention_")),
        kernels=[dict(category=key[0], name=key[1], count=kernel_counts[key], duration_ms=duration,
                      registers_per_thread=sorted(kernel_registers[key]), blocks=sorted(kernel_blocks[key]))
                 for key, duration in kernel_totals.most_common()],
        shapes=[dict(category=key[0], name=key[1], grid=key[2], block=key[3], registers_per_thread=key[4],
                     static_smem=key[5], dynamic_smem=key[6], count=shape_counts[key], duration_ms=duration)
                for key, duration in shape_totals.most_common()],
        memcpy_bytes_rounded=dict(transfer_bytes), warnings=warnings,
    )


def dense_efficiency(events, start, end, request, ready, launch, budget, budget_path):
    """Count exact-model projection FLOPs against observed projection unions."""
    model = budget["model"]
    blocks = model["blocks"]
    if not budget.get("default_unmasked_last_layer"):
        raise ValueError("dense efficiency requires the budget's verified unmasked final-layer graph")
    if [block["layer"] for block in blocks] != list(range(32)):
        raise ValueError("dense efficiency expects the exact 32-block production model")
    for block in blocks:
        actual = sum(2 * product["output_m"] * product["reduction_k"] for product in block["products"])
        if actual != block["flops_per_fresh_token"] or len(block["products"]) != block["gemm_count"]:
            raise ValueError("compute budget tensor geometry does not close")
    unit_flops = sum(block["flops_per_fresh_token"] for block in blocks)
    if unit_flops != model["projection_flops_per_fresh_token"]:
        raise ValueError("compute budget total does not close")

    projection = []
    attention_active = False
    for row in events:
        if "fattn_gemm_q_to_f16" in row["name"]:
            attention_active = True
        if gemm(row["name"]) and not attention_active:
            projection.append(row)
        if "fattn_gemm_finalize" in row["name"]:
            attention_active = False
    fresh = request["fresh_tokens"]
    dense_flops = fresh * unit_flops
    union_ms = interval_union_us(projection, start, end) / 1000
    peak = budget["hardware_bound_inputs"]["ideal_fp16_tflops"]

    def metrics(rows, flops):
        elapsed_ms = interval_union_us(rows, start, end) / 1000
        effective = None if not elapsed_ms else flops / (elapsed_ms * 1e9)
        return dict(dense_flops=flops, kernel_count=len(rows),
                    kernel_duration_sum_ms=sum(row["duration_us"] for row in rows) / 1000,
                    kernel_interval_union_ms=elapsed_ms, effective_dense_tflops=effective,
                    percent_of_reference_fp16_peak=None if effective is None else 100 * effective / peak)

    result = dict(
        compute_budget_path=str(budget_path), compute_budget_sha256=sha(budget_path),
        model_sha256=budget["model_sha256"], actual_fresh_queries=fresh,
        dense_flops_per_fresh_query=unit_flops,
        reference_fp16_peak_tflops=peak,
        reference_clock_mhz=budget["hardware_bound_inputs"]["clock_mhz"],
        overall=metrics(projection, dense_flops),
        per_layer_attribution_available=False,
        interpretation="Conventional exact-model dense projection FLOPs (one FMA counts as two) divided by projection-kernel interval union. This is effective arithmetic throughput, not a hardware FLOP counter or SM occupancy. Cached tokens add no projection FLOPs. Dynamic attention, GDN recurrence, output-vocabulary projection and all non-GEMM overhead are excluded. Category/layer unions must not be added across overlapping intervals.",
    )
    if not projection or not union_ms:
        result["per_layer_unavailable_reason"] = "No projection GEMM intervals in this window."
        return result

    ubatch = ready.get("config", {}).get("microbatch")
    if not isinstance(ubatch, int) or ubatch <= 0:
        result["per_layer_unavailable_reason"] = "Missing positive native microbatch size."
        return result
    chunks = [min(ubatch, fresh - offset) for offset in range(0, fresh, ubatch)]
    decode_batches = request.get("timings", {}).get("prompt_decode_batches")
    if decode_batches is not None and decode_batches != len(chunks):
        result["per_layer_unavailable_reason"] = "Native decode-batch count differs from full microbatch slicing; do not guess layer assignment."
        return result
    environment = dict(launch.get("flags", {}))
    environment.update(launch.get("variant", {}).get("env", {}))
    pair_enabled = str(environment.get("ANDREW_GP100_FFN_PAIR", "0")) == "1"
    expected = [(batch, queries, block) for batch, queries in enumerate(chunks) for block in blocks]
    group_index = product_index = paired_events = 0
    nonpaired_multiplane_events = 0
    pair_budget = len(chunks) * model["gemm_count_per_microbatch"] - len(projection)
    groups = [dict(rows=[], logical_products=0) for _ in expected]
    family_rows = collections.defaultdict(list)
    family_flops = collections.Counter()
    failure = None
    for row in projection:
        if group_index >= len(expected):
            failure = "Extra projection events after the expected graph."
            break
        batch, queries, block = expected[group_index]
        products = block["products"]
        count = 1
        grid_z = row["grid"][2]
        pending = products[product_index:product_index + 2]
        roles = {p["tensor"].split(".")[-2] for p in pending}
        if (grid_z == 2 and pair_enabled and paired_events < pair_budget
                and queries in (128, 512, 1024) and len(pending) == 2
                and roles == {"ffn_up", "ffn_gate"}
                and all(p["ggml_type"] == 12 for p in pending)):
            count = 2
            paired_events += 1
        elif grid_z != 1:
            # Grid-Z is also used by ordinary split/tiling GEMMs: the original
            # tiny alpha/beta projections have Z=8. It is not a FLOP multiplier.
            nonpaired_multiplane_events += 1
        selected = products[product_index:product_index + count]
        if len(selected) != count:
            failure = "Projection event crosses a model-layer boundary."
            break
        families = {"ffn" if p["tensor"].split(".")[-2].startswith("ffn_")
                    else "recurrent_projections" if block["type"] == "gated_delta_net"
                    else "attention_projections" for p in selected}
        if len(families) != 1:
            failure = "Batched projection spans operation categories."
            break
        family = next(iter(families))
        family_rows[family].append(row)
        family_flops[family] += queries * sum(p["flops_per_fresh_token"] for p in selected)
        groups[group_index]["rows"].append(row)
        groups[group_index]["logical_products"] += count
        product_index += count
        if product_index == len(products):
            group_index += 1
            product_index = 0
    if failure is None and (group_index != len(expected) or product_index):
        failure = "Missing projection events relative to the exact-model graph."

    # Independent layer markers prevent a plausible event count from silently
    # assigning products to the wrong layer. Four GQA spans in the original path
    # and one all-head span in the batched path are both supported.
    gdn_starts = sorted(row["start_us"] for row in events
                        if "gated_delta_net" in row["name"] or "gp100_gdn_prepared_scan" in row["name"])
    attention_starts = sorted(row["start_us"] for row in events if "fattn_gemm_q_to_f16" in row["name"])
    flash_starts = sorted(row["start_us"] for row in events
                          if "flash_attn_tile<" in row["name"] or "flash_attn_vec" in row["name"])
    if failure is None:
        for (batch, queries, block), group in zip(expected, groups):
            left = min(row["start_us"] for row in group["rows"])
            right = max(row["end_us"] for row in group["rows"])
            gdn = bisect.bisect_left(gdn_starts, right) - bisect.bisect_left(gdn_starts, left)
            attention = bisect.bisect_left(attention_starts, right) - bisect.bisect_left(attention_starts, left)
            flash = bisect.bisect_left(flash_starts, right) - bisect.bisect_left(flash_starts, left)
            correct = ((gdn == 1 and attention == 0 and flash == 0) if block["type"] == "gated_delta_net"
                       else (gdn == 0 and ((attention in (1, 4) and flash == 0)
                                           or (attention == 0 and flash == 1))))
            if not correct:
                failure = f"Layer markers disagree at batch {batch}, layer {block['layer']}: GDN={gdn}, attention={attention}, flash={flash}."
                break
    result.update(microbatch_query_counts=chunks, observed_projection_kernels=len(projection),
                  observed_paired_ffn_kernels=paired_events,
                  nonpaired_multiplane_grid_kernels=nonpaired_multiplane_events,
                  expected_logical_matrix_products=len(chunks) * model["gemm_count_per_microbatch"])
    if failure is not None:
        result["per_layer_unavailable_reason"] = failure
        return result
    if sum(family_flops.values()) != dense_flops:
        raise AssertionError("mapped dense arithmetic does not equal the exact-model budget")

    layer_rows = collections.defaultdict(list)
    layer_type_rows = collections.defaultdict(list)
    layer_type_flops = collections.Counter()
    for (batch, queries, block), group in zip(expected, groups):
        layer_rows[block["layer"]].extend(group["rows"])
        layer_type_rows[block["type"]].extend(group["rows"])
        layer_type_flops[block["type"]] += queries * block["flops_per_fresh_token"]
    result.update(
        per_layer_attribution_available=True,
        per_layer_mapping="Chronological model graph and exact tensor-product counts, with grid-Z=2 recognized only for enabled measured FFN gate/up pairs; each layer independently checked against GDN/full-attention markers.",
        layers=[dict(layer=block["layer"], type=block["type"],
                     logical_matrix_products=block["gemm_count"] * len(chunks),
                     **metrics(layer_rows[block["layer"]], block["flops_per_fresh_token"] * fresh))
                for block in blocks],
        layer_types={name: metrics(rows, layer_type_flops[name]) for name, rows in layer_type_rows.items()},
        dense_operation_categories={name: metrics(rows, family_flops[name]) for name, rows in family_rows.items()},
    )
    return result


def summarize(directory, compute_budget_path=None):
    trace = directory / "kernels.csv"
    results = directory / "results.jsonl"
    compute_budget_path = DEFAULT_COMPUTE_BUDGET if compute_budget_path is None else compute_budget_path
    budget = json.loads(compute_budget_path.read_text())
    ready = json.loads((directory / "ready.json").read_text())
    launch = json.loads((directory / "launch.json").read_text())
    units, events = load_trace(trace)
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    requests = [row for row in rows if "start_ns" in row and "native_prefill_ms" in row]
    if not requests:
        raise AssertionError("no timed prefill requests")
    groups = logits_groups(events)
    generation_counts = {row["generation_tokens"] for row in requests}
    matched = [group for group in groups if len(group) in generation_counts]
    if len(matched) != len(requests):
        raise AssertionError(("ambiguous output-transfer groups", len(matched), len(requests),
                              [len(group) for group in groups]))
    offsets = []
    for request, group in zip(requests, matched):
        assert len(group) == request["generation_tokens"]
        # The client first generated-token timestamp avoids delays from empty text tokens.
        if request.get("first_token_ms") is not None:
            client_output_us = request["start_ns"] / 1000 + request["first_token_ms"] * 1000
        else:
            client_output_us = request["first_ns"] / 1000
        offsets.append(client_output_us - group[0]["end_us"])
    offset_median = statistics.median(offsets)
    spread_ms = (max(offsets) - min(offsets)) / 1000
    summaries = []
    for request, group, offset in zip(requests, matched, offsets):
        end = group[0]["end_us"]
        start = end - request["native_prefill_ms"] * 1000
        chosen = selected_events(events, start, end)
        if not chosen:
            raise AssertionError("empty prefill trace window")
        breakdown = classify(chosen, start, end)
        efficiency = dense_efficiency(chosen, start, end, request, ready, launch, budget, compute_budget_path)
        total_ms = sum(row["duration_us"] for row in chosen) / 1000
        union_ms = interval_union_us(chosen, start, end) / 1000
        early = selected_events(events, start - 1000, end)
        late = selected_events(events, start + 1000, end)
        sensitivity = dict(
            start_minus_1ms_adds_events=len(early) - len(chosen),
            start_minus_1ms_added_duration_ms=(sum(x["duration_us"] for x in early) / 1000) - total_ms,
            start_plus_1ms_removes_events=len(chosen) - len(late),
            start_plus_1ms_removed_duration_ms=total_ms - sum(x["duration_us"] for x in late) / 1000,
        )
        summaries.append(dict(
            case=request["case"], rep=request["rep"], fresh_tokens=request["fresh_tokens"],
            cached_tokens=request["cached_tokens"], cache_correct=request["cache_correct"],
            native_prefill_ms=request["native_prefill_ms"], native_prefill_tps=request["native_prefill_tps"],
            ttft_ms=request["ttft_ms"], generation_tps=request["generation_tps"],
            request_to_prefill_complete_ms=request.get("request_to_prefill_complete_ms"),
            end_to_end_prefill_extra_ms=None if request.get("request_to_prefill_complete_ms") is None
            else request["request_to_prefill_complete_ms"] - request["native_prefill_ms"],
            profiler_window_start_us=start, profiler_window_end_us=end,
            first_cuda_start_us=chosen[0]["start_us"],
            prefill_start_to_first_cuda_ms=(chosen[0]["start_us"] - start) / 1000,
            output_copies_in_response=len(group),
            anchor_copy_correlation=group[0]["correlation"],
            anchor_offset_from_median_ms=(offset - offset_median) / 1000,
            boundary_sensitivity=sensitivity,
            event_count=len(chosen), cuda_duration_sum_ms=total_ms, cuda_interval_union_ms=union_ms,
            wall_minus_cuda_sum_ms=request["native_prefill_ms"] - total_ms,
            wall_without_traced_cuda_ms=request["native_prefill_ms"] - union_ms,
            dense_efficiency=efficiency,
            **breakdown,
        ))
    return dict(
        directory=str(directory), trace_sha256=sha(trace), results_sha256=sha(results),
        analysis_script_sha256=sha(Path(__file__)),
        nvprof_units=units, event_count=len(events),
        output_transfer_groups=[dict(count=len(group), first_us=group[0]["start_us"],
                                     last_us=group[-1]["end_us"]) for group in groups],
        client_to_profiler_offset_median_us=offset_median,
        first_output_anchor_offset_spread_ms=spread_ms,
        cross_request_anchor_consistency_within_1ms=None if len(offsets) == 1 else spread_ms <= 1.0,
        summaries=summaries,
        method={
            "end": "End of first993280-byte FP32 output-logit DtoH transfer in each generation group.",
            "start": "End minus the corresponding native prompt_ms; generation and state restore are excluded.",
            "group_selection": "Logit transfers separated by at most100ms are grouped; exact generation counts must match unambiguously.",
            "attention": "q_to_f16 through finalize spans, plus mask kernels; cuBLAS calls inside those spans count as attention.",
            "alignment": "Cross-request client-minus-first-output-copy offsets test relative clock alignment; SSE delivery has an unknown fixed delay. Start-boundary sensitivity is explicitly tested at plus/minus1ms.",
            "limits": "Profiling overhead is included. Summed durations are not exclusive wall time; interval union and gaps are also reported. Register counts are launch metadata, not achieved occupancy. No bandwidth counter or quality conclusion is inferred.",
            "transfer_units": "nvprof KB/MB/GB size columns are interpreted as binary units; printed sizes are rounded.",
            "concurrent_duration": "Existing category_ms, attention_ms, kernel/shape duration_ms and cuda_duration_sum_ms remain sums of recorded event durations. Concurrent PV streams may make those sums exceed elapsed GPU activity and even native wall time.",
            "dense_efficiency": "Exact model tensor geometry from compute_budget.json determines dense FLOPs for actual fresh queries; measured projection-kernel interval unions determine elapsed time. Per-layer attribution requires matching model graph product counts and independent GDN/attention markers, otherwise it is explicitly unavailable. Reference peak percentages use the budget clock and do not measure hardware utilization.",
            "gdn_scope": "Original gated_delta_net kernels and optimized gp100_gdn_prepare/prepared_scan kernels share the recurrent category. Only the prepared scan, not its separate preparation kernel, is an independent layer marker.",
            "flash_attention_scope": "Existing category and attention fields retain their original attribution. Short-context flash_attn kernels were historically classified as other; flash_attention_kernel_* reports them explicitly and attention_with_flash_interval_union_ms includes them without changing the recorded baseline categories.",
            "interval_attribution": "category_interval_union_ms and attention_interval_union_ms count each elapsed instant once within that category or attention set. Different categories can overlap, so their unions are not additive. Category exclusive_of_other_categories_ms values plus cuda_concurrency.cross_category_overlapped_active_ms form an additive accounting of overall GPU-active time; the shared interval is counted only once and is not assigned arbitrarily to one category.",
            "overlap_diagnostics": "overlapped_active_ms is elapsed time with two or more trace events. sum_minus_union_ms is excess summed duration, which counts higher concurrency multiple times. Event/stream concurrency describes the recorded timeline, not achieved SM occupancy, utilization, causality, or a guaranteed speedup. Copies and kernels are included in overall activity; max_simultaneous_kernel_events separately excludes CUDA transfer/memset records. Relative sweep boundaries are rounded to one picosecond to suppress floating-point pseudo-overlaps; original sums and unions are unchanged.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="*", type=Path)
    parser.add_argument("--self-test", action="store_true", help="check synthetic overlap accounting without reading traces")
    parser.add_argument("--compute-budget", type=Path, default=DEFAULT_COMPUTE_BUDGET)
    args = parser.parse_args()
    if args.self_test:
        if args.directories:
            parser.error("--self-test does not accept profile directories")
        output = {"self_test": check_overlap_diagnostics()}
    else:
        output = {"profiles": [summarize(path, args.compute_budget) for path in (args.directories or DEFAULTS)]}
    print(json.dumps(output, sort_keys=True, indent=2))
