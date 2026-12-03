#!/bin/bash
# kldprof.sh CARD HOME PACK OUT [extra radiance args] -- one whole-model KLD run (tools/score.sh's settings, golden
# search27c-c unless GOLD) with --profile-ops (per-op device times, a sync an op), log OUT.log, under the card lock and
# ram.lock shared: where a search eval's time goes. (#184, w160)
C=$1 H=$2 P=$3 O=$4; shift 4; Q=/data/q27; G=${GOLD:-$Q/goldens/golden-search27c-c}; I=$Q/rad10-e157b/install
[ "$H" = - ] && H=$Q/rad10-e157b/home
flock -s $Q/locks/ram.lock flock $Q/locks/card$C.lock env ROCR_VISIBLE_DEVICES=$C RADIANCE_HOME=$H RADIANCE_PROFILE_EVERY=${PE:-1000000} \
  $I/bin/radiance --model $P --tp 1 --kv-cache-dtype bf16 --max-model-len 16384 --max-num-seqs 1 --host-headroom-mib 8192 \
  --kld-ref $G --kld-out $O.json.part --profile-ops "$@" > $O.log 2>&1
echo "kldprof $O rc $?"
