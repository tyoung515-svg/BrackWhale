#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
v1="$HOME/Projects/strata-sm120/brackwhale/v1"
case "$1" in smoke|parity|speed) phase=$1;; *) exit 2;; esac
out=$(mktemp -d "$v1/tinyslots/$(date +%Y%m%d-%H%M%S)-$phase-XXXXXX")
echo "Tiny slots $phase records $out"
# gpu-run owns its child process group. The tinydata client also watches
# the wrapper PID and closes only the engines it opened.
if (
    exec "$v1/gpu-run" "tinyslots-$phase" --owner claude --cwd "$root" -- \
        env TINYDATA_GPU_RUN="$BASHPID" LD_LIBRARY_PATH="/opt/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        python3 -Bu scripts/slots.py "$phase" "$out"
) 2>&1 | tee "$out/wrapper.log" &&
    grep -q '"leftover_pids": \[\]' "$out/wrapper.log" &&
    grep -q '"gpu_users_after": \[\]' "$out/wrapper.log" &&
    test -f "$out/PASS"; then
    cat "$out/PASS"
else
    echo "FAIL Tiny slots $phase (see $out and gpu-run out.log)" >&2
    exit 1
fi
