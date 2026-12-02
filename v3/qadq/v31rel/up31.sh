#!/bin/bash
# up31.sh -- 12-02 (user OK: same repo, betas): build (build31.sh) and upload every V3.1 container as its checkpoint lands, one file per commit.
# HF path (user 12-02): v3.1-qad/<vram|host-embed>/qwen3.8-27b-exl3-v3.1-<S>bpw.rad. Restartable: <file>.up marks an upload. Ends when all 10 are up.
O=/data/q27/v31rel; R=Hero422/qwen3.8-27b-exl3-v3-rad
while true; do
  left=0
  for S in 2.50 3.00 2.00 3.50 4.00; do
    for V in host-emb vram; do
      F=$O/$V/qwen3.8-27b-exl3-v3.1-${S}bpw.rad
      [ -e $F.up ] && continue; left=$((left+1))
      [ -e $F.ok ] || { pgrep -f "^/bin/bash ./build31.sh" >/dev/null || (cd $O && ./build31.sh $S >> build31.log 2>&1); continue; }
      HV=$V; [ $V = host-emb ] && HV=host-embed
      HF_TOKEN=$(cat /root/.hf_token) hf upload $R $F v3.1-qad/$HV/$(basename $F) --repo-type model \
        --commit-message "V3.1 (QAD) $S bpw ($V): V3 + QAD finals scales (plan246, 14.8M rows)" >> $O/logs/upload.log 2>&1 \
        && touch $F.up && echo "$(date -u +%H:%M) uploaded $V $S" || echo "$(date -u +%H:%M) upload FAIL $V $S"
    done
  done
  [ $left = 0 ] && { echo "up31 ALL UPLOADED"; break; }
  sleep 300
done
