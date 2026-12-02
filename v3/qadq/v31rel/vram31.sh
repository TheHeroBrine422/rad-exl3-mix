#!/bin/bash
# vram31.sh CARD SIZE... (box2) -- report-only (user 12-02: internal numbers for both variants; the board serves the vram files):
# JV31 + JX31 reads of the V3 and V3.1 **vram** files through the queue's own judge qscore.sh (same goldens / MML / engine as every
# final read; it takes the card lock itself). Names JV31-VR3-<S>, JV31-VR31-<S>, JX31-... in /data/q27/queue/scores. V3 vram files
# come from HF into /data/q27/rel-v3-vram (waits for them). Restartable (qscore skips finished names). Stop: touch /data/q27/v31rel/STOP-pub.
set -u
Q=/data/q27; R=$Q/v31rel; C=$1; shift; QS=$Q/queue/code/v3/qadq/qscore.sh
for S in "$@"; do
  for V in 3 31; do
    if [ $V = 3 ]; then RAD=$Q/rel-v3-vram/vram/qwen3.8-27b-exl3-v3-${S}bpw.rad; else RAD=$R/vram/qwen3.8-27b-exl3-v3.1-${S}bpw.rad; fi
    while [ ! -f "$RAD" ]; do [ -f $R/STOP-pub ] && exit 0; sleep 60; done
    for SET in JV31 JX31; do
      [ -f $R/STOP-pub ] && exit 0
      N=$SET-VR$V-$S; t0=$(date +%s); $QS box2 $N $RAD $C > /dev/null 2>&1
      echo "$(date -u +%H:%M:%S) vram $N card $C rc $? $(( $(date +%s) - t0 )) s" >> $R/pub31.log
    done
  done
done
