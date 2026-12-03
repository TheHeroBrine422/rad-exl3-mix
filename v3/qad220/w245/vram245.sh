#!/bin/bash
# vram245.sh OUT -- driver-level VRAM used per card every 5 s while /data/q27/w245/vram.on exists
while [ -e /data/q27/w245/vram.on ]; do
  t=$(date -u +%T); rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, -v t=$t "/^card/{printf \"%s %s %.2f\\n\", t, \$1, \$3/2^30}" >> $1
  sleep 5
done
