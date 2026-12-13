#!/usr/bin/env python3
"""Package selected, recovered PRO sessions through an explicit artifact whitelist.

No GPU/process/service action is performed. Opaque snapshots, state files,
private replay inputs, and private replay generated text never enter this tree.
Existing packaged evidence is immutable: a different source digest is an error.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

SRC = Path(__file__).resolve().parents[1]
BASE = SRC.parent
SESSIONS = BASE / 'sessions'
DESTINATION = SRC / 'pro/results'
PUBLIC_MODES = {'core', 'large', 'interrupt', 'tune', 'qualify'}
PUBLIC_CASES = {'metadata', 'short', 'followup', 'fixed0', 'fixed1', 'fixed2',
    'prefill', 'warm', 'interrupt', 'compaction', 'overlap', 'large', 'long-decode',
    'tune', 'qualification-config', 'state-seed', 'state-followup',
    'state-distractor', 'state-replayed', 'hybrid-state-roundtrip',
    'pause-background', 'while-paused', 'pause-reference', 'explicit-pause-resume',
    'capacity-rejection', 'after-capacity-rejection', 'capacity-recovery',
    'near-capacity', 'qualification-complete', 'reverse-foreground',
    'reverse-compaction', 'reverse-slot-priority'}
ROOT_FILES = {'benchmark.log', 'summary.json', 'pairwise.json', 'resources-summary.json',
              'configuration-summary.json', 'qualification-summary.json', 'native-template-comparison.json',
              'INCIDENT.md', 'incident-journal.txt'}
RESULT_FILES = {'common.py', 'qualification-v1.py', 'benchmark-harness.py',
    'session-guard.py', 'scheduler-controls-harness.py', 'config-controls-harness.py',
    'component-tests.py', 'protocol-manifest.json',
    'qualification-manifest.json', 'candidate-build-manifest.json',
    'candidate-native-build-manifest.json', 'qualification-addons.py', 'complete.json',
    'kernel-launch.json', 'kernel-results.jsonl', 'kernel-stderr.log',
    'resources.jsonl', 'control-plan.json', 'control-results.json', 'summary.json'}
RUN_FILES = {'launch.json', 'mapped-libraries.json', 'measurements.jsonl',
    'resources.jsonl', 'props.json', 'slots-before.json', 'slots-after.json',
    'startup.json', 'complete.json', 'server.log', 'ldd.txt', 'test.log',
    'process-receipt.json', 'result.json', 'template-check.json',
    'template-native.json', 'template-token-ids.json', 'native-build-identity.json',
    'qualification-addons.py'}
TEMPLATE_FILES = {'fixture.json', 'native-template-checker.py', 'result.json'} | {
    'append-' + append + '-' + form + suffix
    for append in ('true', 'false') for form in ('object', 'string')
    for suffix in ('.txt', '-ids.json')}
TEMPLATE_FIXTURE_SHA256 = '38df5e4c3591759ca681dad15368d9c9b7779072cfd99b05c56feadf6dcaa8cd'
HOST_ENV = {'CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH', 'GGML_CUDA_ALLREDUCE',
    'LLAMA_ARG_CACHE_IDLE_SLOTS', 'LLAMA_ARG_CACHE_RAM',
    'LLAMA_ARG_COGNITIVE_SCHEDULER', 'LLAMA_ARG_COGNITIVE_PREFILL_SLICE_MS',
    'LLAMA_ARG_CTX_CHECKPOINTS', 'LLAMA_ARG_IMAGE_MAX_TOKENS',
    'LLAMA_ARG_IMAGE_MIN_TOKENS', 'LLAMA_ARG_MMPROJ', 'LLAMA_ARG_MMPROJ_OFFLOAD'}
REPLAY_ROOT_KEYS = {'execution_complete', 'semantic_acceptance', 'purpose',
    'input_sha256', 'provenance_sha256', 'observations', 'comparisons'}
REPLAY_OBSERVATION_KEYS = {'case', 'label', 'block', 'input_ordered_messages_sha256',
    'input_message_count', 'historical_prompt_tokens', 'replay_prompt_tokens',
    'completion_tokens', 'generated_characters', 'output_sha256',
    'common_output_digest', 'request_sha256', 'finish_reason', 'output_limit',
    'valid_json', 'json_type'}
REPLAY_COMPARISON_KEYS = {'case', 'baseline_samples', 'candidate_samples',
    'baseline_output_hashes', 'candidate_output_hashes', 'all_outputs_identical',
    'baseline_valid_json', 'candidate_valid_json',
    'baseline_ended_at_output_limit', 'candidate_ended_at_output_limit',
    'semantic_review_required'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(obj):
    return (json.dumps(obj, indent=2, sort_keys=True) + '\n').encode()


def read_json(path):
    return json.loads(path.read_text())


def checked_read(path, session):
    if path.is_symlink() or not path.resolve().is_relative_to(session.resolve()):
        raise ValueError('Refusing a symlink or path outside the selected session')
    if path.stat().st_size > 20 * 1024 * 1024:
        raise ValueError('Artifact exceeds the 20 MiB metadata/log limit: ' + str(path))
    return path.read_bytes()


def select_host_metadata(data):
    result = {key: data[key] for key in ('config_sha256', 'exe_sha256',
        'gpu_clients', 'mapped_engine_libraries_sha256', 'process',
        'protected_processes') if key in data}
    result['environment'] = {key: value for key, value in data.get('environment', {}).items() if key in HOST_ENV}
    result['service'] = {key: value for key, value in data.get('service', {}).items()
        if key in {'ActiveState', 'SubState', 'MainPID', 'User', 'FragmentPath', 'DropInPaths', 'WorkingDirectory'}}
    result['slots'] = [{key: value for key, value in slot.items()
        if key in {'id', 'id_task', 'n_ctx', 'n_prompt_tokens', 'n_prompt_tokens_cache',
            'n_prompt_tokens_processed', 'is_processing', 'external_paused',
            'inference_paused', 'scheduler_paused'}} for slot in data.get('slots', [])]
    # Actual benchmark commands are copied separately from launch.json. Host
    # argv is fingerprinted rather than republishing potentially new flags.
    result['command_sha256'] = sha(encoded(data.get('command', [])))
    return result


def functional_receipt(data):
    result = {key: data[key] for key in ('passed', 'scope', 'slot', 'cache_policy') if key in data}
    expected = {'first': 'copper lantern', 'second': 'copper lantern 42'}
    for name in ('first', 'second'):
        if name not in data:
            continue
        row = data[name]
        result[name] = {key: row[key] for key in ('finish_reason', 'sse_done', 'timings', 'total_ms', 'ttft_ms') if key in row}
        content = row.get('content', '')
        result[name].update(content_sha256=sha(content.encode()), content_characters=len(content),
            expected_fixture_text=expected[name], matched_expected_fixture=content.strip() == expected[name])
    return result


def public_replay_summary(data):
    if set(data) - REPLAY_ROOT_KEYS:
        raise ValueError('Unreviewed fields in private replay public summary')
    for row in data.get('observations', []):
        if set(row) - REPLAY_OBSERVATION_KEYS:
            raise ValueError('Unreviewed fields in private replay observation')
    for row in data.get('comparisons', []):
        if set(row) - REPLAY_COMPARISON_KEYS:
            raise ValueError('Unreviewed fields in private replay comparison')
    # No message arrays, token-ID arrays, prompt text or generated text are in
    # these explicitly permitted metadata fields.
    return data


def package(name, allow_partial=False, dry_run=False, manual_recovery=False):
    if not re.fullmatch(r'\d{8}T\d{6}Z-[a-z0-9-]+', name):
        raise ValueError('Expected a PRO session directory name')
    session = SESSIONS / name
    state = read_json(session / 'state.json')
    if state.get('needs_recovery') or not state.get('service_restored') or not state.get('recovery_verified'):
        raise ValueError('Session must be terminal with service recovery verified: ' + name)
    results = session / 'results'
    complete = state.get('benchmark_exit') == 0 and (results / 'complete.json').is_file()
    if not complete and not allow_partial:
        raise ValueError('Incomplete session requires --partial: ' + name)
    private = (results / 'private-replay-inputs.json').exists() or (results / 'replay-manifest.json').exists()
    launches = list(results.glob('*/launch.json'))
    modes = {read_json(path).get('mode') for path in launches}
    if not private and not (results / 'kernel-launch.json').exists() and not (results / 'component-tests.py').exists():
        if not launches or modes - PUBLIC_MODES:
            raise ValueError('Unknown public workload; review its corpus before extending the whitelist')
    target = DESTINATION / ('partial' if not complete else 'completed') / name
    artifacts = {}
    pending = {}
    excluded = []

    def add(relative, data, source=None, transformation=None):
        path = target / relative
        if path.exists() and path.read_bytes() != data:
            raise ValueError('Previously packaged evidence differs: ' + str(path))
        pending[str(relative)] = data
        entry = {'bytes': len(data), 'sha256': sha(data)}
        if source is not None:
            source_data = checked_read(source, session)
            entry.update(source=str(source.relative_to(session)), source_sha256=sha(source_data))
        if transformation:
            entry['transformation'] = transformation
        artifacts[str(relative)] = entry

    if private:
        public = results / 'public-summary.json'
        add(Path('public-summary.json'), encoded(public_replay_summary(read_json(public))), public,
            'Explicit metadata field validation; no payload fields allowed')
        raw_method = read_json(results / 'replay-manifest.json')
        allowed = {'purpose', 'excluded_from_cross_experiment_ranking', 'input_sha256',
            'provenance_sha256', 'runner_sha256', 'shared_sse_protocol_sha256',
            'ordinary_common_corpus_sha256', 'historical_http_envelope_available',
            'method', 'blocks', 'candidate_slice_ms', 'candidate_bf16_head', 'comparison_order'}
        method = {key: value for key, value in raw_method.items() if key in allowed}
        envelope = raw_method.get('effective_envelope', {})
        numeric_or_bool = {'cache_prompt', 'cognitive_maintenance', 'id_slot',
            'max_tokens', 'seed', 'stream', 'temperature'}
        if set(envelope) - numeric_or_bool - {'chat_template_kwargs', 'stream_options'}:
            raise ValueError('Unreviewed replay envelope field')
        if any(not isinstance(value, (int, float, bool)) for key, value in envelope.items()
               if key in numeric_or_bool):
            raise ValueError('Replay method fields must not contain text payload')
        for key, keys in [('chat_template_kwargs', {'andrew_append_tools', 'enable_thinking'}),
                          ('stream_options', {'include_usage'})]:
            nested = envelope.get(key, {})
            if set(nested) - keys or any(not isinstance(value, bool) for value in nested.values()):
                raise ValueError('Unreviewed nested replay method field')
        method['effective_envelope'] = envelope
        method['recovery_metadata'] = {
            key: state.get(key) for key in ('benchmark_exit', 'needs_recovery',
                'service_restored', 'recovery_verified', 'recovered_at_unix')}
        method['recovery_source_sha256'] = sha(checked_read(session / 'state.json', session))
        review = results / 'public-structural-review.json'
        if review.is_file():
            raw_review = checked_read(review, session)
            if sha(raw_review) != '5077342b444dcb064d2d14df2cc4b3d7d3c59b4cc28f0df5706673fd97e93bec':
                raise ValueError('Private structural-review receipt has not been approved for publication')
            reviewed = json.loads(raw_review)
            if (reviewed.get('schema') != 'andrew.private-replay-structural-review.v1'
                    or reviewed.get('raw_private_payloads_in_receipt') is not False
                    or reviewed.get('session') != name):
                raise ValueError('Unexpected structural-review receipt scope')
            add(Path('public-structural-review.json'), raw_review, review,
                'Exact explicitly approved metadata-only structural review; no private payloads')
        add(Path('private-replay-method.json'), encoded(method), results / 'replay-manifest.json',
            'Method/hash metadata only; request envelopes and payloads excluded')
        excluded.append('All private input files, generated content, raw measurements, server logs and state material')
    else:
        corpus = results / 'fixed-conversation-v1.json'
        if corpus.is_file():
            raw_corpus = checked_read(corpus, session)
            prompts = [case['prompt'] for case in json.loads(raw_corpus)['cases']]
            if not all(isinstance(prompt, str) for prompt in prompts):
                raise ValueError('Unexpected prompt representation')
            used = {'schema': 'pro.used-native-prompts.v1', 'source_file_sha256': sha(raw_corpus),
                'consumed_field': 'cases[*].prompt', 'prompts': prompts,
                'common_prompt_list_sha256': sha(json.dumps(prompts, sort_keys=True, ensure_ascii=False).encode()),
                'omitted': 'All conversation_state, memory_expectation, participant and other source-container metadata.',
                'scope': 'Exact strings consumed by the shared native benchmark. Historical questions receive no Runtime memory foundation; generated responses are not factual claims about those histories.'}
            add(Path('results/used-prompts.json'), encoded(used), corpus,
                'Only exact consumed prompt strings and source/list hashes; unused metadata omitted')
        for source in sorted(session.iterdir()):
            if source.is_file() and source.name in ROOT_FILES:
                add(Path(source.name), checked_read(source, session), source)
        for source in sorted(results.iterdir()):
            if source.is_file() and source.name in RESULT_FILES:
                add(Path('results') / source.name, checked_read(source, session), source)
        for run in sorted(results.iterdir()):
            if not run.is_dir() or run.is_symlink() or not (run / 'launch.json').is_file():
                continue
            measurement = run / 'measurements.jsonl'
            if measurement.exists():
                for line in measurement.read_text().splitlines():
                    row = json.loads(line)
                    if row.get('case') not in PUBLIC_CASES:
                        raise ValueError('Unreviewed measurement case: ' + str(row.get('case')))
            for source in sorted(run.iterdir()):
                if source.is_file() and source.name in RUN_FILES:
                    add(Path('results') / run.name / source.name, checked_read(source, session), source)
            template = run / 'template-check'
            if template.is_dir():
                # Only the reviewed synthetic copper-lantern/addition fixture is
                # allowed; a private foundation or newly introduced fixture fails.
                fixture = template / 'fixture.json'
                if sha(checked_read(fixture, session)) != TEMPLATE_FIXTURE_SHA256:
                    raise ValueError('Unreviewed native-template fixture')
                for source in sorted(template.iterdir()):
                    if source.is_file() and source.name in TEMPLATE_FILES:
                        add(Path('results') / run.name / 'template-check' / source.name,
                            checked_read(source, session), source)
        for name2 in ('before.json', 'after.json'):
            source = session / name2
            if source.exists():
                add(Path('host-' + name2), encoded(select_host_metadata(read_json(source))), source,
                    'Host identity/configuration/resources only; argv fingerprinted and slot fields restricted')
        source = session / 'recovery.json'
        add(Path('recovery.json'), checked_read(source, session), source)
        source = session / 'functional-check.json'
        add(Path('functional-check.json'), encoded(functional_receipt(read_json(source))), source,
            'Synthetic expected fixture plus hashes/counts; generated content replaced by fingerprint')
        snapshots = []
        for snapshot in state.get('snapshots', []):
            receipt = snapshot.get('native_receipt', {})
            snapshots.append({**{key: snapshot[key] for key in ('slot', 'bytes', 'sha256', 'source_removed_after_verified_copy') if key in snapshot},
                'n_saved': receipt.get('n_saved'), 'n_written': receipt.get('n_written'),
                'save_timings': receipt.get('timings')})
        receipt = {key: state.get(key) for key in ('benchmark_exit', 'needs_recovery', 'service_restored',
            'recovery_verified', 'cache_restoration', 'started_at_unix', 'stop_requested_at_unix',
            'recovered_at_unix', 'recovery_errors')}
        receipt['snapshots_metadata_only'] = snapshots
        if manual_recovery:
            receipt['recovery_mode'] = 'manual_after_supervision_failure'
        add(Path('session-receipt.json'), encoded(receipt), session / 'state.json',
            'Terminal/recovery metadata and opaque snapshot fingerprints only')
        excluded.append('Opaque snapshots, all state binaries, unlisted files, symlinks and bytecode')

    manifest = {'schema': 'pro.shareable-evidence.v1', 'session': name,
        'benchmark_complete': complete, 'benchmark_exit': state.get('benchmark_exit'),
        'service_recovery_verified': state.get('recovery_verified'),
        'evidence_scope': 'private-replay metadata only' if private else 'public/synthetic controlled workload',
        'files': artifacts, 'exclusions': excluded,
        'note': 'A completed benchmark or verified recovery is not a general acceptance verdict.'}
    if manual_recovery:
        manifest['recovery_mode'] = 'manual_after_supervision_failure'
    controls_path = results / 'control-results.json'
    if not private and controls_path.is_file():
        controls = read_json(controls_path)
        manifest['control_outcomes'] = {'total': len(controls),
            'completed': sum(bool(row.get('completed')) for row in controls),
            'failed': [row['control'] for row in controls if not row.get('completed')]}
    component_summary = results / 'summary.json'
    if not private and (results / 'component-tests.py').is_file() and component_summary.is_file():
        components = read_json(component_summary)
        outcomes = components.get('results', [])
        manifest['component_outcomes'] = {
            'execution_complete': components.get('complete') is True,
            'acceptance_passed': components.get('ok') is True,
            'total': len(outcomes),
            'passed': sum(row.get('ok') is True for row in outcomes),
            'failed': [row['variant'] + ':' + row['case']
                       for row in outcomes if row.get('ok') is not True],
            'all_full_model_offload_observed': bool(outcomes) and all(
                row.get('full_model_offload_observed') is True for row in outcomes),
        }
    if not dry_run:
        manifest_path = target / 'evidence-manifest.json'
        if manifest_path.exists() and manifest_path.read_bytes() != encoded(manifest):
            raise ValueError('Existing evidence manifest differs; use a new package version')
        # Validate the entire package before creating any files. This prevents
        # a failed extension from adding unmanifested files to prior evidence.
        for relative, data in pending.items():
            path = target / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(data)
        manifest_path.write_bytes(encoded(manifest))
    entry = {'session': name, 'path': str(target.relative_to(DESTINATION)),
        'benchmark_complete': complete, 'service_recovery_verified': True,
        'evidence_scope': manifest['evidence_scope'], 'files': len(artifacts),
        'bytes': sum(item['bytes'] for item in artifacts.values()),
        'manifest_sha256': sha(encoded(manifest))}
    if manual_recovery:
        entry['recovery_mode'] = 'manual_after_supervision_failure'
    if 'control_outcomes' in manifest:
        entry['control_outcomes'] = manifest['control_outcomes']
    if 'component_outcomes' in manifest:
        entry['component_outcomes'] = manifest['component_outcomes']
    return entry



def compatibility_supplement(name, dry_run=False):
    """Attach the explicitly reviewed posthoc receipt without changing a seal."""
    if not re.fullmatch(r'\d{8}T\d{6}Z-[a-z0-9-]+', name):
        raise ValueError('Expected a PRO session name')
    session = SESSIONS / name
    state = read_json(session / 'state.json')
    if state.get('needs_recovery') or not state.get('recovery_verified') or not state.get('service_restored'):
        raise ValueError('Supplement requires terminal verified recovery')
    parent = DESTINATION / 'completed' / name / 'evidence-manifest.json'
    parent_data = parent.read_bytes()
    if not json.loads(parent_data).get('benchmark_complete'):
        raise ValueError('Expected a completed, already sealed parent package')
    source = session / 'runtime-property-compatibility.json'
    data = checked_read(source, session)
    # This exact metadata-only receipt has been reviewed. New versions need a
    # separate privacy review and destination, not a silent old-package update.
    expected = 'e675b14d190ae3c49c9908f012e3c6cf9717a15f16fc4b50018e308c7b2399b7'
    if sha(data) != expected:
        raise ValueError('Runtime-property supplement is not the reviewed receipt')
    obj = json.loads(data)
    if obj.get('kind') != 'posthoc-recorded-native-runtime-property-compatibility' or not obj.get('ok'):
        raise ValueError('Unexpected runtime-property receipt kind or outcome')
    suffix = name + '-runtime-properties'
    target = DESTINATION / 'supplemental' / suffix
    manifest = {
        'schema': 'pro.evidence-supplement.v1', 'session': name,
        'parent_package': 'completed/' + name,
        'parent_manifest_sha256': sha(parent_data),
        'evidence_scope': 'Posthoc native property/source/qualification metadata only',
        'service_recovery_verified': True,
        'files': {'runtime-property-compatibility.json': {
            'bytes': len(data), 'sha256': sha(data),
            'source': source.name, 'source_sha256': sha(data),
            'transformation': 'Exact reviewed metadata receipt; no private conversation or opaque state',
        }},
        'note': 'The already sealed parent evidence is unchanged.',
    }
    pending = {'runtime-property-compatibility.json': data,
               'evidence-manifest.json': encoded(manifest)}
    for relative, payload in pending.items():
        existing = target / relative
        if existing.exists() and existing.read_bytes() != payload:
            raise ValueError('Previously sealed supplement differs')
    if not dry_run:
        target.mkdir(parents=True, exist_ok=True)
        for relative, payload in pending.items():
            existing = target / relative
            if not existing.exists():
                existing.write_bytes(payload)
    return {
        'session': name, 'path': str(target.relative_to(DESTINATION)),
        'files': 1, 'bytes': len(data), 'manifest_sha256': sha(encoded(manifest)),
        'parent_manifest_sha256': sha(parent_data),
        'evidence_scope': manifest['evidence_scope'],
    }



def final_host_audit_supplement(dry_run=False):
    source = BASE / 'final-host-audit-20261213.json'
    data = checked_read(source, BASE)
    if sha(data) != '84055801cb7ed638e290340bbbab0e0be8d1fe0f4f6b22b53b449975115075e2':
        raise ValueError('Final host audit differs from the explicitly reviewed metadata receipt')
    audit = json.loads(data)
    if (audit.get('ok') is not True or not all(audit.get('same_as_initial', {}).values())
            or audit.get('active_experiment_units') != []
            or audit.get('unverified_sessions') != []
            or audit.get('protected_process_errors') != []
            or audit.get('file_validation_errors') != []
            or audit.get('last_recovery_errors') != []
            or audit.get('last_recovery_verified') is not True):
        raise ValueError('Final restoration audit does not pass')
    parents = []
    for category, key in [('completed', 'initial_session'), ('partial', 'last_session')]:
        name = Path(audit[key]).name
        manifest_path = DESTINATION / category / name / 'evidence-manifest.json'
        raw_manifest = manifest_path.read_bytes()
        if not json.loads(raw_manifest).get('service_recovery_verified'):
            raise ValueError('Audit references an unverified package')
        parents.append({'path': category + '/' + name, 'manifest_sha256': sha(raw_manifest)})
    suffix = 'final-host-audit-20261213'
    target = DESTINATION / 'supplemental' / suffix
    manifest = {
        'schema': 'pro.evidence-supplement.v1',
        'supplement_id': suffix, 'parent_packages': parents,
        'evidence_scope': 'Final read-only production identity/protected-process/recovery audit',
        'service_recovery_verified': True,
        'files': {source.name: {
            'bytes': len(data), 'sha256': sha(data),
            'source': source.name, 'source_sha256': sha(data),
            'transformation': 'Exact reviewed status/fingerprint receipt; no conversation or opaque state',
        }},
        'note': 'Captured under the shared lock without stopping services or issuing new inference.',
    }
    pending = {source.name: data, 'evidence-manifest.json': encoded(manifest)}
    for relative, payload in pending.items():
        existing = target / relative
        if existing.exists() and existing.read_bytes() != payload:
            raise ValueError('Previously sealed final audit differs')
    if not dry_run:
        target.mkdir(parents=True, exist_ok=True)
        for relative, payload in pending.items():
            existing = target / relative
            if not existing.exists():
                existing.write_bytes(payload)
    return {
        'session': Path(audit['last_session']).name, 'supplement_id': suffix,
        'path': str(target.relative_to(DESTINATION)),
        'files': 1, 'bytes': len(data), 'manifest_sha256': sha(encoded(manifest)),
        'evidence_scope': manifest['evidence_scope'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sessions', nargs='*')
    parser.add_argument('--partial', nargs='*', default=[])
    parser.add_argument('--manual-recovery', nargs='*', default=[],
                        help='Selected sessions requiring manual recovery after a supervision failure')
    parser.add_argument('--final-host-audit', action='store_true',
                        help='Package the reviewed final restoration audit')
    parser.add_argument('--compatibility-supplement',
                        help='Attach the reviewed property receipt to an already sealed session')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not args.sessions and not args.partial and not args.compatibility_supplement and not args.final_host_audit:
        parser.error('Select a session or reviewed compatibility supplement')
    if len(set(args.sessions + args.partial)) != len(args.sessions + args.partial):
        parser.error('Duplicate session names')
    if not set(args.manual_recovery).issubset(set(args.sessions + args.partial)):
        parser.error('--manual-recovery must name a selected session')
    rows = [package(name, False, args.dry_run, name in args.manual_recovery) for name in args.sessions]
    rows += [package(name, True, args.dry_run, name in args.manual_recovery) for name in args.partial]
    supplements = [compatibility_supplement(args.compatibility_supplement, args.dry_run)] if args.compatibility_supplement else []
    if args.final_host_audit:
        supplements.append(final_host_audit_supplement(args.dry_run))
    if not args.dry_run:
        index_path = DESTINATION / 'index.json'
        index = read_json(index_path) if index_path.exists() else {'schema': 'pro.evidence-index.v1', 'sessions': {}}
        for row in rows:
            index['sessions'][row['session']] = row
        for row in supplements:
            key = row.get('supplement_id', row['session'] + '-runtime-properties')
            index.setdefault('supplements', {})[key] = row
        index_path.write_bytes(encoded(index))
    print(json.dumps({'dry_run': args.dry_run, 'packages': rows, 'supplements': supplements}, indent=2))


if __name__ == '__main__':
    main()
