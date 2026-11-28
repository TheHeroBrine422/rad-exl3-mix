#!/bin/bash
# vram239.sh OUT  (w239, box2; setsid nohup) -- driver-level VRAM used per card every 5 s (UTC time, card, GiB) while drive239.sh runs (dp rank 1's cards 2, 3
# are not in the trainer's run.log memory record); stops when drive239.sh is gone
while pgrep -x -f "bash /data/q27/w239/code/v3/qad220/w239/drive239.sh" > /dev/null; do
  t=$(date -u +%T); rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, -v t=$t '/^card/{printf "%s %s %.2f\n", t, $1, $3/2^30}' >> $1
  sleep 5
done
