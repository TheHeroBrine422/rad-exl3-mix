#!/bin/bash
# vram239.sh OUT  (w239, box2; setsid nohup) -- driver-level VRAM used per card every 5 s (UTC time, rocm-smi card, GiB) while /data/q27/w239/vram.on exists
# (dp rank 1's cards 2, 3 are not in the trainer's run.log memory record)
while [ -e /data/q27/w239/vram.on ]; do
  t=$(date -u +%T); rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, -v t=$t '/^card/{printf "%s %s %.2f\n", t, $1, $3/2^30}' >> $1
  sleep 5
done
