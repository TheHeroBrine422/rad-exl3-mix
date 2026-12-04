#!/bin/bash
# w261 dad1 bench.sh TAG ROUNDS "NAME1 NAME2 ..." [BENCH ARGS...] -- bench_twopass of each build's exl3i.so, interleaved round robin, under
# /root/card0.lock -> /data/w261/bench/TAG-NAME-rROUND.txt (9070 XT, 330 W: relative numbers; box2's R9700 decides)
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib
W=/data/w261; TAG=$1 R=$2 NS=$3; shift 3; mkdir -p $W/bench
flock /root/card0.lock bash -c '
W=$0; TAG=$1; R=$2; NS=$3; shift 3
for r in $(seq 1 $R); do for n in $NS; do
  o=$W/bench/$TAG-$n-r$r.txt; [ -s $o ] && continue
  $W/build-$n/plugins/exl3i/bench_twopass $W/build-$n/radiance_home/kernels/exl3i.so "$@" > $o.part 2>&1 && mv $o.part $o
done; done' $W $TAG $R "$NS" "$@"
echo "BENCH DONE $TAG"
