#!/bin/bash
# w256c rrsweep.sh NAME TAGPREFIX "RATES" "MS" -- bench_twopass of build NAME, INT8 VERIFY on (--i8v 1) and off, per rate, all under one
# card lock -> bench/<TAGPREFIX><rate>{on,off}-NAME-r1.txt
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib
W=/data/w256; N=$1 P=$2 RATES=$3 MS=$4
flock /root/card0.lock bash -c '
W=$0; N=$1; P=$2; RATES=$3; MS=$4
B=$W/build-$N/plugins/exl3i/bench_twopass; S=$W/build-$N/radiance_home/kernels/exl3i.so
for r in $RATES; do
  o=$W/bench/$P${r}on-$N-r1.txt;  [ -s $o ] || { $B $S --rate $r --modes a8 --m $MS --cold --reps 20 --i8v 1 > $o.part 2>&1 && mv $o.part $o; }
  o=$W/bench/$P${r}off-$N-r1.txt; [ -s $o ] || { $B $S --rate $r --modes a8 --m $MS --cold --reps 20 > $o.part 2>&1 && mv $o.part $o; }
done' $W $N $P "$RATES" "$MS"
