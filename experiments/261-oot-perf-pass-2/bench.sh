#!/bin/bash
# w261 bench.sh TAG ROUNDS "NAME1 NAME2 ..." [BENCH ARGS...] -- bench_twopass (the repo's kernel timing driver, through the plugin ABI) of each
# build's own exl3i.so, interleaved round robin ROUNDS times, on box2 card $CARD (default 3) under its lock -> /data/q27/w261/bench/TAG-NAME-rROUND.txt
CARD=${CARD:-3}
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=$CARD LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs
W=/data/q27/w261; TAG=$1 R=$2 NS=$3; shift 3; mkdir -p $W/bench
flock /data/q27/locks/card$CARD.lock bash -c '
W=$0; TAG=$1; R=$2; NS=$3; shift 3
for r in $(seq 1 $R); do for n in $NS; do
  o=$W/bench/$TAG-$n-r$r.txt; [ -s $o ] && continue
  $W/build-$n/plugins/exl3i/bench_twopass $W/build-$n/radiance_home/kernels/exl3i.so "$@" > $o.part 2>&1 && mv $o.part $o
done; done' $W $TAG $R "$NS" "$@"
echo "BENCH DONE $TAG"
