#!/bin/bash
# w261 dad1 moebench.sh TAG ROUNDS "N1 N2" [MODES] -- test_moe --bench of each build's exl3i.so, interleaved, under /root/card0.lock
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib
W=/data/w261; TAG=$1 R=$2 NS=$3 MODES=${4:-auto}; mkdir -p $W/bench
for r in $(seq 1 $R); do for n in $NS; do for mode in $MODES; do
  o=$W/bench/$TAG-$n-$mode-r$r.txt; [ -s $o ] && continue
  flock /root/card0.lock $W/build-$n/plugins/exl3i/test_moe $W/build-$n/radiance_home/kernels/exl3i.so --bench --mode $mode > $o.part 2>&1 && mv $o.part $o
done; done; done
echo "MOEBENCH DONE $TAG"
