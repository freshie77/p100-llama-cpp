#!/usr/bin/env python3
"""Summarize completed public native qualification without inference or GPU work."""
import argparse
import hashlib
import json
from pathlib import Path

def sha(data):
    return hashlib.sha256(data).hexdigest()

def read(path):
    return json.loads(path.read_text())

def select(data, keys):
    return {key: data[key] for key in keys if key in data}

def observation(row):
    timing = row.get('timings', {})
    return {
        'output_sha256': sha(row['content'].encode()),
        'output_characters': len(row['content']),
        'finish': row.get('finish'),
        'prompt_tokens_fresh': timing.get('prompt_n'),
        'prompt_tokens_cached': timing.get('cache_n'),
        'generated_tokens': timing.get('predicted_n'),
        'token_id_count': len(row.get('ids', [])),
        'ttft_ms': row.get('ttft_ms'), 'total_ms': row.get('total_ms'),
        'native_prompt_ms': timing.get('prompt_ms'),
        'native_decode_tokens_per_second': timing.get('predicted_per_second'),
        'prompt_batches': timing.get('prompt_decode_batches'),
    }

def analyze(results):
    runs = {}
    all_rows = {}
    provenance = {}
    for directory in sorted(results.iterdir()):
        if not directory.is_dir() or not (directory / 'launch.json').is_file():
            continue
        launch = read(directory / 'launch.json')
        if launch.get('mode') != 'qualify':
            continue
        label = launch['label']
        if label in runs:
            raise ValueError('This summary expects one qualification run per variant')
        rows = [json.loads(line) for line in (directory / 'measurements.jsonl').read_text().splitlines()]
        by_case = {row['case']: row for row in rows}
        if len(rows) != len(by_case):
            raise ValueError('Repeated qualification case needs an expanded analysis')
        if any(row.get('ok') is False for row in rows):
            raise ValueError('Qualification has a failed assertion')
        if not by_case.get('qualification-complete', {}).get('ok'):
            raise ValueError('Qualification is incomplete')
        all_rows[label] = by_case
        saved = by_case['hybrid-state-roundtrip']
        pause = by_case['explicit-pause-resume']
        rejection = by_case['capacity-rejection']
        error = json.loads(rejection['body'])['error']
        reverse = by_case['reverse-slot-priority']
        foreground, background = by_case['reverse-foreground'], by_case['reverse-compaction']
        runs[label] = {
            'directory': directory.name,
            'row_count': len(rows),
            'checks_with_ok': {case: row['ok'] for case, row in by_case.items() if 'ok' in row},
            'configuration': by_case['qualification-config']['config'],
            'state_roundtrip': {
                'passed': bool(saved['ok']),
                'request_hash_equal': saved['first_request'] == saved['replay_request'],
                'full_followup_text_equal': by_case['state-followup']['content'] == by_case['state-replayed']['content'],
                'save': saved['save'], 'restore': saved['restore'],
                'restored_followup': observation(by_case['state-replayed']),
            },
            'pause_resume': {
                **select(pause, {'ok', 'foreground_finished_during_pause', 'pause_ack_ms'}),
                'full_background_text_equal': by_case['pause-background']['content'] == by_case['pause-reference']['content'],
                'paused_background': observation(by_case['pause-background']),
                'reference_background': observation(by_case['pause-reference']),
            },
            'oversized_request': {
                'ok': rejection['ok'], 'status': rejection['status'],
                'error': select(error, {'type', 'n_prompt_tokens', 'n_ctx'}),
                'subsequent_inference_ok': by_case['capacity-recovery']['ok'],
            },
            'near_capacity': observation(by_case['near-capacity']),
            'reversed_slot_roles': {
                **select(reverse, {'ok', 'background_slot', 'foreground_slot', 'same_shared_inputs', 'purpose'}),
                'foreground_returned_42': foreground['content'].strip() == '42',
                'foreground_arrived_before_background_first_token': foreground['start_ns'] < background['first_ns'],
                'foreground_completed_before_background': foreground['end_ns'] < background['end_ns'],
                'foreground': observation(foreground), 'background': observation(background),
            },
            'native_features': read(directory / 'props.json').get('inference_state_features'),
        }
        identity = directory / 'native-build-identity.json'
        if identity.is_file():
            runs[label]['native_build_identity'] = read(identity)
        for name in ('launch.json', 'measurements.jsonl', 'props.json',
                     'qualification-addons.py', 'template-check/result.json',
                     'template-check/fixture.json', 'template-check/native-template-checker.py'):
            p = directory / name
            if p.is_file():
                provenance[str(p.relative_to(results))] = sha(p.read_bytes())
    if set(runs) != {'baseline', 'candidate'}:
        raise ValueError('Expected both completed original-production and candidate runs')

    pairs = {}
    for case, reference in all_rows['baseline'].items():
        if 'content' not in reference:
            continue
        candidate = all_rows['candidate'][case]
        a, b = observation(reference), observation(candidate)
        ids_a, ids_b = reference.get('ids', []), candidate.get('ids', [])
        pairs[case] = {
            'baseline': a, 'candidate': b,
            'exact_text_equal': reference['content'] == candidate['content'],
            'finish_equal': a['finish'] == b['finish'],
            'fresh_prompt_count_equal': a['prompt_tokens_fresh'] == b['prompt_tokens_fresh'],
            'cached_prompt_count_equal': a['prompt_tokens_cached'] == b['prompt_tokens_cached'],
            'generated_count_equal': a['generated_tokens'] == b['generated_tokens'],
            'token_ids_equal': ids_a == ids_b if ids_a or ids_b else None,
            'token_id_equality_scope': 'Actual nonempty arrays compared' if ids_a or ids_b else 'No token-ID evidence from empty OAI arrays',
        }
    template = {}
    for append in ('true', 'false'):
        for form in ('object', 'string'):
            name = 'append-' + append + '-' + form
            dirs = [results / runs[label]['directory'] / 'template-check' for label in ('baseline', 'candidate')]
            prompts = [(d / (name + '.txt')).read_bytes() for d in dirs]
            ids = [read(d / (name + '-ids.json')) for d in dirs]
            template[name] = {
                'full_rendered_bytes_equal': prompts[0] == prompts[1],
                'full_token_id_arrays_equal': ids[0] == ids[1],
                'rendered_bytes': [len(p) for p in prompts],
                'prompt_sha256': [sha(p) for p in prompts],
                'ids_file_sha256': [sha((d / (name + '-ids.json')).read_bytes()) for d in dirs],
            }
    return {
        'schema': 'pro.public-native-qualification.v1',
        'scope': 'One original-production run and one final candidate run; functional qualification, not a repeated performance ranking.',
        'source_sha256': provenance,
        'runs': runs, 'paired_outputs': pairs,
        'exact_text_pairs': sum(row['exact_text_equal'] for row in pairs.values()),
        'total_output_pairs': len(pairs),
        'native_feature_maps_equal': runs['baseline']['native_features'] == runs['candidate']['native_features'],
        'native_template_comparison': template,
        'limitations': [
            'One observation per variant; order is baseline then candidate, not ABBA.',
            '64,011 prompt tokens plus 32 generated tokens exercises one near-capacity slot, not two simultaneously full slots.',
            'Private opaque state files are excluded; save/restore metadata and observed continuation are retained.',
            'Successful HTTP save/restore does not establish every lower-level rollback or fragmented-state behavior.',
            'The reversed-role addon is excluded from the shared cross-experiment timing ranking.',
        ],
    }

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    summary = analyze(args.results)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    print(json.dumps({
        'output': str(args.output),
        'exact_text_pairs': summary['exact_text_pairs'],
        'total_output_pairs': summary['total_output_pairs'],
        'native_feature_maps_equal': summary['native_feature_maps_equal'],
        'template_cases_equal': sum(v['full_rendered_bytes_equal'] and v['full_token_id_arrays_equal']
                                    for v in summary['native_template_comparison'].values()),
    }, indent=2))

if __name__ == '__main__':
    main()
