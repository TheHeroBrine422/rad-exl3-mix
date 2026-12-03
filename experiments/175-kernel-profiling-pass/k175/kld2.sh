#!/bin/bash
# kld2.sh CARD PACK TAG=HOME... -- whole-model KLD rows of w138's pack PACK (.rad) on golden-search27c-c with the
# rad10-perf install and each HOME (FUSE at its default), under card CARD's lock and ram.lock shared; out
# kld/PACK-TAG.json(.rows); skips finished. (w137, fractional-K decode; kld.sh's settings)
C=$1; P=$2; shift 2; Q=/data/q27; W=$Q/w137; G=$Q/goldens/golden-search27c-c; I=$Q/rad10-perf/install
mkdir -p $W/kld
for th in "$@"; do
  t=${th%%=*}; H=${th#*=}; o=$W/kld/$P-$t
  [ -f $o.json ] && continue
  flock -s $Q/locks/ram.lock flock $Q/locks/card$C.lock env -u EXL3I_A8_FUSE timeout 1800 bash $Q/tools/score.sh $I $H $Q/w138/packs/$P.rad $G $o $C
done
