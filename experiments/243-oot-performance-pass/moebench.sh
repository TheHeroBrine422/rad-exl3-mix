#!/bin/bash
# w256 moebench.sh TAG ROUNDS "N1 N2" -- the repo's test_moe --bench (bench_moe: routed-expert shapes, every mode) of each build's
# exl3i.so, interleaved, under /root/card0.lock -> /data/w256/bench/TAG-NAME-MODE-rR.txt
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib
W=/data/w256; TAG=$1 R=$2 NS=$3; mkdir -p $W/bench
for r in $(seq 1 $R); do for n in $NS; do for mode in auto f16 dot i8; do
  o=$W/bench/$TAG-$n-$mode-r$r.txt; [ -s $o ] && continue
  flock /root/card0.lock $W/build-$n/plugins/exl3i/test_moe $W/build-$n/radiance_home/kernels/exl3i.so --bench --mode $mode > $o.part 2>&1 && mv $o.part $o
done; done; done
