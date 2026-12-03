#!/bin/bash
# dkx.sh CARD ROUNDS "RATES" SHAPES TAG=BUILD[:ENV=VAL,...]... -- dk.sh's decode bench for variants: a build plus
# environment knobs (e.g. g2:EXL3I_KSPLIT=2), interleaved within each round and rate. Under card CARD's lock. CSV + txt
# into res/$DKO (dkx)/rR-TAG-kK.*; env MS (M list, 1), MODES (f16), REPS (40); skips finished units. (w137, frac-K decode)
C=$1; N=$2; RATES=$3; SH=$4; shift 4; W=/data/q27/w137; O=$W/res/${DKO:-dkx}; mkdir -p $O
export HIP_VISIBLE_DEVICES=$C LD_LIBRARY_PATH=/opt/rocm-10.1/lib
exec 9>/data/q27/locks/card$C.lock; flock 9
for r in $(seq 1 $N); do
  for k in $RATES; do
    for v in "$@"; do
      t=${v%%=*}; spec=${v#*=}; b=${spec%%:*}; e=; [[ $spec == *:* ]] && e=${spec#*:}
      B=$W/$b/pb/exl3i; f=$O/r$r-$t-k$k
      [ -f $f.csv ] && continue
      env ${e//,/ } $B/bench_twopass $B/radiance_home/kernels/exl3i.so --rate $k --m ${MS:-1} --modes ${MODES:-f16} --reps ${REPS:-40} \
        --shapes $SH --csv $f.csv.part > $f.txt 2>&1 && mv $f.csv.part $f.csv || echo "FAIL r$r $t k$k"
    done
  done
done
echo "dkx done $(date -u +%T)"
