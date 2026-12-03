#!/bin/bash
# pull-ds8.sh -- #176 (w138), run ON ds8 (read-only there): push the V3 bench inputs to box2 over the 10 GbE link
# (ds8 -> box2). Uniform ladder packs (q27v3-144dd6e1, i8, bf16 head) K2.5 / K4.125 / K6 and the
# K4.125 level's final/ (the drafter pack is re-packed from it on box2). nice + ionice; rsync skips finished files.
set -u; D=/data/q27/w138; S="ssh -i ${DBOX_KEY:?set DBOX_KEY} -o StrictHostKeyChecking=no"
RS() { nice -n 19 ionice -c3 rsync -a --partial -e "$S" "$@"; }
for f in q27v3-144dd6e1-k2.5-i8-s6c57a3d1.rad q27v3-144dd6e1-k4.125-i8-s6c57a3d1.rad q27v3-144dd6e1-k6-i8.rad; do
  RS /data/q27/packs/$f /data/q27/packs/$f.log root@${BOX2_LAN_HOST:?set BOX2_LAN_HOST}:$D/packs/ && echo "$(date -u +%T) $f ok"
done
RS /data/q27/ladder/q27v3-144dd6e1-k4.125-i8/final /data/q27/ladder/q27v3-144dd6e1-k4.125-i8/final.recipe \
  root@${BOX2_LAN_HOST:?set BOX2_LAN_HOST}:$D/levels/q27v3-144dd6e1-k4.125-i8/ && echo "$(date -u +%T) level ok"
echo "$(date -u +%T) PULL DONE"
