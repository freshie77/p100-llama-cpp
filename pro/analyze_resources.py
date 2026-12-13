#!/usr/bin/env python3
"""Summarize observed process/GPU resources within each measured workload interval."""
import argparse
import json
import os
from pathlib import Path
import statistics
from summarize import distribution

def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def proc_ticks(stat):
    rest = stat[stat.rfind(')') + 2:].split()
    return int(rest[11]) + int(rest[12])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = {}
    tick_hz = os.sysconf('SC_CLK_TCK')
    for path in sorted(args.results.glob('*/resources.jsonl')):
        run = path.parent
        samples = read_rows(path)
        measurement = run / 'measurements.jsonl'
        requests = [r for r in read_rows(measurement) if 'start_ns' in r and 'end_ns' in r] if measurement.exists() else []
        if not requests:
            output[run.name] = {'scope': 'No completed timed requests; no workload resource summary.'}
            continue
        start = min(r['start_ns'] for r in requests)
        end = max(r['end_ns'] for r in requests)
        fields = {name: [] for name in ['gpu_util_percent', 'memory_util_percent', 'vram_mib', 'graphics_mhz', 'memory_mhz', 'power_watts', 'temperature_c', 'process_rss_mib', 'process_hwm_mib', 'cpu_cores']}
        previous = None
        for row in samples:
            now = row['monotonic_ns']
            if not start <= now <= end:
                continue
            if 'gpu_csv' in row:
                values = [x.strip() for x in row['gpu_csv'].split(',')]
                for index, name in enumerate(['gpu_util_percent', 'memory_util_percent', 'vram_mib', 'graphics_mhz', 'memory_mhz', 'power_watts', 'temperature_c'], 1):
                    try:
                        fields[name].append(float(values[index]))
                    except (ValueError, IndexError):
                        pass
            for line in row.get('status', []):
                parts = line.split()
                if parts[0] in ('VmRSS:', 'VmHWM:'):
                    fields['process_rss_mib' if parts[0] == 'VmRSS:' else 'process_hwm_mib'].append(int(parts[1]) / 1024)
            if 'stat' in row:
                current = (now, proc_ticks(row['stat']))
                if previous and now > previous[0]:
                    fields['cpu_cores'].append((current[1] - previous[1]) / tick_hz / ((now - previous[0]) / 1e9))
                previous = current
        launch = json.loads((run / 'launch.json').read_text())
        output[run.name] = {'label': launch['label'], 'block': launch['block'], 'mode': launch['mode'],
            'scope': 'Sampled resources between first request submission and final completed request, excluding model loading and post-run hashing.',
            'workload_duration_seconds': (end - start) / 1e9,
            'statistics': {key: distribution(values) for key, values in fields.items()}}
    result = {'runs': output, 'sample_interval_seconds': 0.5,
              'notes': ['CPU cores measures process user+system ticks per elapsed second; 1.0 equals one fully occupied CPU core.',
                        'Sampling can miss brief peaks; GPU memory-controller utilization is not a measured byte bandwidth.',
                        'VmHWM includes earlier loading even though samples are drawn from the workload interval.',
                        'Other protected services remain active; these figures describe only the measured primary server/GPU.']}
    encoded = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end='')

if __name__ == '__main__':
    main()
