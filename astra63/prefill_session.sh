#!/usr/bin/env bash
# Usage: andrew-workload bash astra63/session.sh run-id prod:core:3 final:core:3
set -euo pipefail
umask 077
export PATH=/usr/local/bin:/usr/bin:/bin
if [[ -z ${ANDREW_BUILD_ROOT:-} ]]; then exec andrew-workload bash "$0" "$@"; fi
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../..")
[[ $root == /mnt/archive-disks/disk13/andrew-runtime-storage/engineering/qwen35-9b-astra63-20261213 ]]
[[ $(hostname -s) == rescue2 && $1 =~ ^[a-z0-9-]+$ && $# -ge 2 ]]
/usr/local/sbin/andrew-storage check
cd "$root"
mkdir -p runs
mkdir "runs/$1"
exec 9>> /run/lock/andrew-qwen35-9b-p100-0400.lock
flock -x -w 1800 9
test "$(systemctl is-active andrew-qwen35-9b-only.service)" = active
sudo -n systemd-run --uid=j --gid=j --collect --pipe --wait \
    --unit="astra63-prefill-$1" --working-directory="$root" \
    -p RuntimeMaxSec=12min -p TimeoutStopSec=120s -p KillMode=control-group \
    -p UMask=0077 -p 'ExecStopPost=/usr/bin/sudo -n /usr/bin/systemctl start andrew-qwen35-9b-only.service' \
    --setenv="TMPDIR=$TMPDIR" /usr/bin/python3 -u "$here/prefill_session.py" "$@"
