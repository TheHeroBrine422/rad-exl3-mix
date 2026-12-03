#!/bin/bash
# dk.sh CARD ROUNDS "RATES" BUILD... -- decode GEMV bench (bench_twopass f16, M 1, every trunk shape + the LM head),
# BUILDs interleaved within each round and rate, each build's own bench binary and exl3i.so (BUILD/pb/exl3i). Under card
# CARD's lock (held for the whole run). CSV + txt into res/$DKO (dk)/rR-BUILD-kK.*; skips finished units. (w137, frac-K decode)
C=$1; N=$2; RATES=$3; shift 3; W=/data/q27/w137; O=$W/res/${DKO:-dk}; mkdir -p $O
export HIP_VISIBLE_DEVICES=$C LD_LIBRARY_PATH=/opt/rocm-10.1/lib
exec 9>/data/q27/locks/card$C.lock; flock 9
SH=gate_up,down,gdn_qkv,gdn_z,attn_qg,attn_k,attn_v,attn_o,ssm_out,head
for r in $(seq 1 $N); do
  for k in $RATES; do
    for b in "$@"; do
      B=$W/$b/pb/exl3i; f=$O/r$r-$b-k$k
      [ -f $f.csv ] && continue
      $B/bench_twopass $B/radiance_home/kernels/exl3i.so --rate $k --m 1 --modes f16 --reps ${REPS:-40} --shapes $SH \
        --csv $f.csv.part > $f.txt 2>&1 && mv $f.csv.part $f.csv || echo "FAIL r$r $b k$k"
    done
  done
done
echo "dk done $(date -u +%T)"
