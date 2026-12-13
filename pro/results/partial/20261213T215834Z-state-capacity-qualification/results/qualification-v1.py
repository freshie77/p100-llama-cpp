"""Shared state and priority qualification; use only a private benchmark port."""
import concurrent.futures as cf
import json
import threading
import time
import urllib.error

def run(port, common, near_capacity=False):
    props = common.post(port, 'props')
    cfg = props['inference_state_configuration']
    assert cfg['context_per_slot'] == 65536 and cfg['parallel'] == 2, cfg
    common.emit(case='qualification-config', config=cfg)
    history = [common.user('For this conversation, the Cedar project code is amber. What code did I assign?')]
    seed = common.chat(port, 'state-seed', history, 32, 0, cache=False)
    assert 'amber' in seed['content'].lower(), seed['content']
    history += [dict(role='assistant', content=seed['content']),
                common.user('What was the Cedar project code, and what is 17 plus 25?')]
    saved = common.post(port, 'slots/0?action=save', {'filename': 'qualification-state.bin'})
    first = common.chat(port, 'state-followup', history, 48, 0)
    common.chat(port, 'state-distractor', [common.user('The Willow code is violet. Repeat the Willow code.')],
                24, 0, cache=False)
    restored = common.post(port, 'slots/0?action=restore', {'filename': 'qualification-state.bin'})
    second = common.chat(port, 'state-replayed', history, 48, 0)
    assert first['content'] == second['content'], (first['content'], second['content'])
    assert 'amber' in second['content'].lower() and '42' in second['content'], second['content']
    common.emit(case='hybrid-state-roundtrip', ok=True, save=saved, restore=restored,
                same_text=True, first_request=first['request'], replay_request=second['request'])

    event = threading.Event()
    background = [common.user(common.notes(384, 713))]
    with cf.ThreadPoolExecutor(2) as pool:
        future = pool.submit(common.chat, port, 'pause-background', background, 32, 0, 1, True, False, event)
        assert event.wait(3)
        time.sleep(.35)
        began = time.monotonic_ns()
        paused = common.post(port, 'v1/chat/completions/control', {'action': 'pause_slot', 'id_slot': 1})
        pause_ms = (time.monotonic_ns() - began) / 1e6
        try:
            assert paused.get('success'), paused
            a = common.post(port, 'slots')[1]
            time.sleep(.2)
            b = common.post(port, 'slots')[1]
            assert a['external_paused'] and b['external_paused'] and b['is_processing'], (a, b)
            assert a['n_prompt_tokens_processed'] == b['n_prompt_tokens_processed'], (a, b)
            assert not future.done(), 'Background stream ended instead of suspending'
            foreground = common.chat(port, 'while-paused', [common.user('Reply with just the result of 17 plus 25.')],
                                     12, 0, cache=False)
            assert '42' in foreground['content'], foreground['content']
        finally:
            resumed = common.post(port, 'v1/chat/completions/control', {'action': 'resume_slot', 'id_slot': 1})
        assert resumed.get('success'), resumed
        continued = future.result()
    reference = common.chat(port, 'pause-reference', background, 32, 0, 1, True, False)
    assert continued['content'] == reference['content'], (continued['content'], reference['content'])
    common.emit(case='explicit-pause-resume', ok=True, pause_ack_ms=pause_ms,
                same_background_text=True, foreground_finished_during_pause=True)

    # An over-capacity request must reject instead of silently reducing retention.
    ids = common.post(port, 'tokenize', {'content': ' engineering'})['tokens']
    excessive = [ids[-1]] * 65540
    rejected = None
    try:
        common.post(port, 'completion', {'prompt': excessive, 'n_predict': 1, 'id_slot': 0,
                                         'cache_prompt': False, 'stream': False})
    except urllib.error.HTTPError as exc:
        rejected = {'status': exc.code, 'body': exc.read().decode()}
    assert rejected and rejected['status'] in (400, 413), rejected
    common.emit(case='capacity-rejection', ok=True, **rejected)
    recovered = common.chat(port, 'after-capacity-rejection',
                            [common.user('Reply with just the result of 17 plus 25.')], 12, 0, cache=False)
    assert '42' in recovered['content'], recovered['content']
    common.emit(case='capacity-recovery', ok=True)
    if near_capacity:
        prefix = common.post(port, 'tokenize', {'content': common.notes(4000, 991)})['tokens'][:64000]
        suffix = common.post(port, 'tokenize', {'content': '\nGive one short sentence about preserving source records.\n'})['tokens']
        assert 63900 <= len(prefix) <= 64000 and len(prefix + suffix) < 65000
        common.chat(port, 'near-capacity', prefix + suffix, 32, 0, cache=False, endpoint='completion')
    common.emit(case='qualification-complete', ok=True)
