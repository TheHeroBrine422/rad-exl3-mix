#!/bin/bash
# w271 dad1 moe.sh test NAME | bench TAG ROUNDS "N1 N2" -- the repo's test_moe of /data/w271/build-NAME on the 9070 XT (never the iGPU) under
# /root/card0.lock: test = the default suite then --mode i8 (logs/moetest-NAME{,-i8}.log, last lines printed); bench = --bench --mode auto
# $BARGS of each build, interleaved round robin -> bench/TAG-NAME-d-auto-rR.txt (moesum.py's names).
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib
W=/data/w271; mkdir -p $W/bench $W/logs
if [ "$1" = test ]; then N=$2; X=$W/build-$N/plugins/exl3i/test_moe; SO=$W/build-$N/radiance_home/kernels/exl3i.so
  flock /root/card0.lock $X $SO > $W/logs/moetest-$N.log 2>&1; echo "default rc=$?"; grep -v "^A \|^E " $W/logs/moetest-$N.log | tail -n 6 | cut -c1-200
  flock /root/card0.lock $X $SO --mode i8 > $W/logs/moetest-$N-i8.log 2>&1; echo "i8 rc=$?"; tail -n 5 $W/logs/moetest-$N-i8.log | cut -c1-200
else TAG=$2 R=$3 NS=$4
  for r in $(seq 1 $R); do for n in $NS; do o=$W/bench/$TAG-$n-d-auto-r$r.txt; [ -s $o ] && continue
    flock /root/card0.lock $W/build-$n/plugins/exl3i/test_moe $W/build-$n/radiance_home/kernels/exl3i.so --bench --mode auto ${BARGS:-} > $o.part 2>&1 && mv $o.part $o
  done; done; echo "MOEBENCH DONE $TAG"
fi
