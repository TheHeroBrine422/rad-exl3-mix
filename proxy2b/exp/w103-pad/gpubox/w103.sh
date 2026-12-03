#!/bin/bash
# w103.sh -- #137 on gpubox card 0: setup.sh (inputs), then run.sh with env.sh. Idempotent; rerun to resume (after a
# container restart: `setsid nohup bash /data/w103/snap/gpubox/w103.sh >> /data/w103/w103.out 2>&1 &`).
# Stop: touch /data/w103/run/STOP (between units).
S=$(dirname "$(dirname "$(readlink -f "$0")")")
mkdir -p /data/w103/run
[ -f /data/w103/run/STOP ] && exit 0
nice -n 10 bash $S/gpubox/setup.sh || { echo "$(date -u +%T) SETUP FAILED"; exit 1; }
W103_ENV=$S/gpubox/env.sh nice -n 10 bash $S/run.sh
