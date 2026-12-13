#!/usr/bin/env python3
"""Briefly hold the shared lease while production stays active, for cancellation testing."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,required=True)
p.add_argument('--seconds',type=int,default=40)
a=p.parse_args()
base=Path(__file__).resolve().parents[2]
if not 20<=a.seconds<=45 or not a.out.resolve().is_relative_to(base/'private'):
    raise ValueError('Use20..45seconds and a private PRO output directory')
with open('/run/lock/andrew-qwen35-9b-p100-0400.lock','a+') as lease:
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status=subprocess.check_output(['systemctl','show','andrew-qwen35-9b-only.service','--property=MainPID,ActiveState,SubState'],text=True)
    if 'ActiveState=active' not in status:
        raise RuntimeError('Production must remain active for queued-cancellation test')
    a.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    (a.out/'ready.json').write_text(json.dumps({'pid':os.getpid(),'before_service':status,'hold_seconds':a.seconds,'start_unix':time.time(),'production_action':False},indent=2)+'\n')
    time.sleep(a.seconds)
    (a.out/'released.json').write_text(json.dumps({'released_unix':time.time()})+'\n')
