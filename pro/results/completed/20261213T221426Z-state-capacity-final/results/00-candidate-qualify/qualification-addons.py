"""Public synthetic functional checks supplementing the frozen shared suite."""
import concurrent.futures as cf
import threading
import time

def run(port, common):
    # Reuse the shared inputs verbatim, but reverse physical slot ownership.
    event = threading.Event()
    with cf.ThreadPoolExecutor(2) as pool:
        pending = pool.submit(common.chat, port, 'reverse-compaction',
                              [common.user(common.notes(224, 0))], 32, 0,
                              0, True, False, event)
        if not event.wait(3):
            raise RuntimeError('Reversed background request was not submitted')
        time.sleep(.65)
        foreground = common.chat(port, 'reverse-foreground',
                                 [common.user('Reply with just the result of 17 plus 25.')],
                                 12, 0, 1, False, False)
        background = pending.result()
    if foreground['content'].strip() != '42':
        raise RuntimeError('Reversed foreground arithmetic failed')
    if not (foreground['start_ns'] < background['first_ns']
            and foreground['end_ns'] < background['end_ns']):
        raise RuntimeError('Foreground priority was not demonstrated with reversed slots')
    common.emit(case='reverse-slot-priority', ok=True,
                background_slot=0, foreground_slot=1,
                arrived_before_background_first_token=True,
                foreground_completed_before_background=True,
                same_shared_inputs=True,
                purpose='Functional slot-role qualification; excluded from shared performance ranking')
