#!/bin/bash
# build31.sh SIZE... -- V3.1 beta containers: the released V3 container (host-emb and vram) with FINxx's last checkpoint (ckpt-1e+07 = 14.8M rows)
# folded in by swap222.py --verify (only trunk scale planes may differ). Restartable: skips finished outputs. Out: /data/q27/v31rel/{host-emb,vram}/
set -u
source /data/q27/queue/code/tools/qad/qadq/qenv.sh box2 >/dev/null 2>&1
Q=/data/q27/queue; O=/data/q27/v31rel; mkdir -p $O/host-emb $O/vram $O/logs $O/src/vram
for S in "$@"; do
  case $S in 2.00) A=FIN20;; 2.50) A=FIN25;; 3.00) A=FIN30;; 3.50) A=FIN35;; 4.00) A=FIN40;; esac
  CK=$Q/runs/$A/ckpt-1e+07; [ -e $CK/.done ] || { echo "$S: $CK not done"; continue; }
  N=qwen3.8-27b-exl3-v3.1-${S}bpw.rad
  SV=$O/src/vram/qwen3.8-27b-exl3-v3-${S}bpw.rad
  [ -e $SV.ok ] || { hf download Hero422/qwen3.8-27b-exl3-v3-rad vram/qwen3.8-27b-exl3-v3-${S}bpw.rad --local-dir $O/src >> $O/logs/dl.log 2>&1 && touch $SV.ok; }
  for V in host-emb vram; do
    [ $V = host-emb ] && SRC=$Q/rel/host-emb/qwen3.8-27b-exl3-v3-${S}bpw.rad || SRC=$SV
    [ -e $O/$V/$N.ok ] && continue
    $PY $Q/code/tools/qad/qadq/swap222.py $SRC /data/q27/w214/lv/$S $CK $O/$V/$N --verify > $O/logs/swap-$V-$S.log 2>&1 \
      && sha256sum $O/$V/$N > $O/$V/$N.sha256 && touch $O/$V/$N.ok && echo "$(date -u +%H:%M) $V $S ok" || echo "$(date -u +%H:%M) $V $S FAIL rc $?"
  done
done
echo "build31 done $*"
