#!/usr/bin/env python3
"""Read-only analysis of original-binary configuration controls."""
import argparse
import collections
import json
from pathlib import Path
import statistics
from summarize import distribution

METRICS = ['ttft_ms', 'total_ms', 'prompt_per_second', 'predicted_per_second',
           'prompt_ms', 'predicted_ms', 'prompt_n', 'predicted_n', 'cache_n', 'prompt_decode_batches']


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def metric(row, name):
    return row.get(name) if name in ('ttft_ms', 'total_ms') else row.get('timings', {}).get(name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('results', type=Path)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    controls = json.loads((a.results / 'control-results.json').read_text())
    entries = []
    for control in controls:
        mode = control.get('mode', 'tune')
        run = a.results / ('%02d-baseline-%s' % (control['index'], mode))
        measurement = run / 'measurements.jsonl'
        observations = [r for r in rows(measurement) if 'ttft_ms' in r] if measurement.exists() else []
        by_case = collections.defaultdict(list)
        for row in observations:
            by_case[row['case']].append(row)
        summaries = {case: {name: distribution([metric(row, name) for row in case_rows])
                           for name in METRICS} for case, case_rows in by_case.items()}
        entries.append({**control, 'run': run.name, 'observations': observations, 'distributions': summaries})
    reference_names = {'tune': ['production-default', 'production-default-repeat'],
                       'large': ['attention-large-default']}
    reference = {}
    for mode, names in reference_names.items():
        reference[mode] = [r for entry in entries if entry['control'] in names for r in entry['observations']]
    for entry in entries:
        mode = entry.get('mode', 'tune')
        comparisons = []
        for row in entry['observations']:
            candidates = [r for r in reference[mode] if r['case'] == row['case'] and r['rep'] == row['rep']]
            matching = [r for r in candidates if r['request'] == row['request']]
            record = {'case': row['case'], 'rep': row['rep'], 'reference_samples': len(candidates),
                'matching_request_samples': len(matching), 'request_sha256': row['request']}
            if matching:
                record['same_text_all_references'] = all(r['content'] == row['content'] for r in matching)
                record['same_finish_all_references'] = all(r['finish'] == row['finish'] for r in matching)
                record['same_token_ids_all_references'] = all(r.get('ids', []) == row.get('ids', []) for r in matching)
                record['token_ids_nonempty'] = bool(row.get('ids'))
                record['same_counts_all_references'] = all(all(metric(r, k) == metric(row, k)
                    for k in ('prompt_n', 'predicted_n', 'cache_n')) for r in matching)
                record['timing_comparable'] = record['same_text_all_references'] and record['same_finish_all_references'] and record['same_counts_all_references']
                record['metrics'] = {}
                for key in METRICS[:4]:
                    value = metric(row, key)
                    ref = statistics.median(metric(r, key) for r in matching)
                    record['metrics'][key] = {'reference_median': ref, 'observed': value,
                                              'change_percent': (value / ref - 1) * 100 if ref else None}
            comparisons.append(record)
        entry['matched_reference_checks'] = comparisons
        # Raw observations remain in the sealed measurement files. Keep this
        # analysis compact and avoid repeating generated text unnecessarily.
        entry.pop('observations')
    reference_summary = {}
    for mode, observations in reference.items():
        by_case = collections.defaultdict(list)
        for row in observations:
            by_case[row['case']].append(row)
        reference_summary[mode] = {case: {name: distribution([metric(row, name) for row in case_rows])
                                         for name in METRICS} for case, case_rows in by_case.items()}
    result = {'schema': 'pro.configuration-controls.v1',
        'source': str(a.results), 'controls': entries, 'reference_names': reference_names,
        'reference_distributions': reference_summary,
        'total_controls': len(entries), 'completed_controls': sum(bool(e['completed']) for e in entries),
        'failed_controls': [e['control'] for e in entries if not e['completed']],
        'notes': ['All controls use the original production executable; they are not candidate implementations.',
                  'Tune controls have two observations; pooled before/after tune defaults have four.',
                  'Each attention large case has one observation. Small differences are not reliable estimates.',
                  'FA-off also lowers ubatch to128 to bound scratch demand; its cost is not attributable to FA alone.',
                  'Q8 attention cache changes precision and is not a proposed exact-value optimization.',
                  'A complete control session can contain an explicitly recorded failed configuration.',
                  'Empty OAI token-ID lists are not evidence of token-ID equivalence.']}
    data = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if a.output:
        a.output.write_text(data)
    else:
        print(data, end='')


if __name__ == '__main__':
    main()
