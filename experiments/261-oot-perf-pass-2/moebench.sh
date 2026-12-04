#!/bin/bash
# w261 moebench.sh TAG ROUNDS "N1 N2" [MODES] -- the repo's test_moe --bench (routed-expert shapes) of each build's exl3i.so, interleaved, on box2
# card $CARD (default 3) under its lock -> /data/q27/w261/bench/TAG-NAME-MODE-rR.txt. MODES default "auto".
CARD=${CARD:-3}
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=$CARD LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs
W=/data/q27/w261; TAG=$1 R=$2 NS=$3 MODES=${4:-auto}; mkdir -p $W/bench
for r in $(seq 1 $R); do for n in $NS; do for mode in $MODES; do
  o=$W/bench/$TAG-$n-$mode-r$r.txt; [ -s $o ] && continue
  flock /data/q27/locks/card$CARD.lock $W/build-$n/plugins/exl3i/test_moe $W/build-$n/radiance_home/kernels/exl3i.so --bench --mode $mode > $o.part 2>&1 && mv $o.part $o
done; done; done
echo "MOEBENCH DONE $TAG"
