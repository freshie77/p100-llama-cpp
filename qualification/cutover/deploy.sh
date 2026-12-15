#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>/run/lock/andrew-qwen35-9b-p100-0400.lock
flock -n 9
unit=andrew-qwen35-9b-only.service
broker=andrew-cognitive-inference.service
runtime=andrew-runtime-dmp.service
drop=/etc/systemd/system/$unit.d/zzzzzz-combined-35c227d.conf
bdrop=/etc/systemd/system/$broker.d/zzzzzzz-combined-35c227d.conf
test ! -e "$drop"
test ! -e "$bdrop"
curl -fsS http://127.0.0.1:8094/slots | python3 -c 'import sys,json; assert not any(s["is_processing"] for s in json.load(sys.stdin))'
curl -fsS http://127.0.0.1:8095/health > before-broker.json
python3 -c 'import json; assert json.load(open("before-broker.json"))["sleep"]["ordinary_inflight"]==0'
rollback(){
 rc=$?
 if [ "$rc" != 0 ]; then
  sudo systemctl stop "$runtime" "$broker" || true
  sudo rm -f "$drop" "$bdrop"
  sudo systemctl daemon-reload
  sudo systemctl restart "$unit"
  for i in $(seq 1 120); do curl -fsS http://127.0.0.1:8094/health && break; sleep 1; done
  sudo systemctl start "$broker" "$runtime"
  echo ROLLED_BACK
 fi
}
trap rollback EXIT
sudo systemctl stop "$runtime" "$broker"
sudo install -m 644 combined.conf "$drop"
sudo install -m 644 broker.conf "$bdrop"
sudo systemctl daemon-reload
sudo systemctl restart "$unit"
for i in $(seq 1 120); do if curl -fsS http://127.0.0.1:8094/health; then break; fi; sleep 1; done
curl -fsS http://127.0.0.1:8094/health
curl -fsS http://127.0.0.1:8094/props | python3 -c 'import json,sys; p=json.load(sys.stdin); m=json.load(open("/mnt/archive-disks/disk13/andrew-runtime-storage/unified-p100-combined-35c227d/build-manifest.json")); assert p["inference_backend_revision"]==m["server_context_sha256"],(p["inference_backend_revision"],m["server_context_sha256"])'
sudo systemctl start "$broker" "$runtime"
for i in $(seq 1 120); do if curl -fsS http://127.0.0.1:8095/health > after-broker.json && curl -fsS http://127.0.0.1:8766/health > after-runtime.json; then break; fi; sleep 1; done
curl -fsS http://127.0.0.1:8095/health > after-broker.json
curl -fsS http://127.0.0.1:8766/health > after-runtime.json
/home/j/.local/share/uv/python/cpython-3.11.15-linux-x86_64-gnu/bin/python3 probe.py > probe.jsonl
echo CUTOVER_PROBE_COMPLETE
