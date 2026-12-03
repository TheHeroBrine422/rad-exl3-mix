#!/bin/bash
# vram31.sh CARD SIZE... (box2) -- report-only (user 12-02: internal numbers for both variants; the board serves the vram files):
# JV31 + JX31 reads of the V3 and V3.1 **vram** files with the same goldens / MML / engine / settings as the queue judge qscore.sh,
# except embedding-placement vram (radiance refuses 'ram' for a quantized table the head also reads; qscore.sh hardcodes ram).
# Names JV31-VR3-<S>, JV31-VR31-<S>, JX31-... in /data/q27/queue/scores (.json written .part, renamed). Restartable. Stop: touch
# /data/q27/v31rel/STOP-pub.
set -u
Q=/data/q27; R=$Q/v31rel; C=$1; shift; O=$Q/queue/scores
source $Q/queue/code/tools/qad/qadq/qenv.sh box2
for S in "$@"; do
  for V in 3 31; do
    if [ $V = 3 ]; then RAD=$Q/rel-v3-vram/vram/qwen3.8-27b-exl3-v3-${S}bpw.rad; else RAD=$R/vram/qwen3.8-27b-exl3-v3.1-${S}bpw.rad; fi
    while [ ! -f "$RAD" ]; do [ -f $R/STOP-pub ] && exit 0; sleep 60; done
    for SET in JV31 JX31; do
      [ -f $R/STOP-pub ] && exit 0
      N=$SET-VR$V-$S; [ -s $O/$N.json ] && continue
      case $SET in JV31) G=$QROOT/slices/golden-v31ver; MML=101376;; JX31) G=$QROOT/slices/golden-v31x; MML=67584;; esac
      Y=$O/$N.yaml
      cat > $Y <<YEOF
memory:
  host-headroom-mib: 8192
models:
  $N:
    model: $(readlink -f $RAD)
    tp: 1
    kv-cache-dtype: bf16
    max-model-len: $MML
    max-num-seqs: 1
    embedding-placement: vram
    kld-ref: $G
    kld-out: $O/$N.json.part
YEOF
      t0=$(date +%s)
      flock $(CARDLOCK $C) flock -s $RAMLOCK env LD_LIBRARY_PATH="$RLIBS" RADIANCE_HOME=$RH $(GPUENV $C) $RB --config $Y > $O/$N.log 2>&1
      rc=$?; [ $rc -eq 0 ] && [ -s $O/$N.json.part ] && mv $O/$N.json.part.rows $O/$N.json.rows && mv $O/$N.json.part $O/$N.json
      echo "$(date -u +%H:%M:%S) vram $N card $C rc $rc $(( $(date +%s) - t0 )) s $([ -s $O/$N.json ] && echo ok || echo FAIL)" >> $R/pub31.log
    done
  done
done
