#!/bin/bash
# w271 i8x.sh [ROUNDS] [BUILD] -- R9700 kernel bench of the verify band's slab form, INT8 VERIFY on (pin 1: int8 rows from 17 rows at every rate
# in BUILD h2; from the rate's start row in a build with exl3i_i8v_min_rows) vs off (pin 2), at K4 .. K8 and 16 .. 128 rows on a tile grid
# (bench_twopass --cold; card $CARD under its lock) -> bench/i8x{on,off}-k<K>-BUILD-rR.txt. The per-rate crossover (i8xsum.py).
cd /data/q27/w271; R=${1:-2}; B=${2:-h2}
for r in $(seq 1 $R); do for k in ${KS:-4 4.5 5 5.5 6 6.5 7 8}; do
  ./bench.sh i8xoff-k$k $r $B --rate $k --modes a8 --m 16,17,24,32,33,40,48,49,56,64,65,80,96,97,112,128 --cold --i8v 2
  ./bench.sh i8xon-k$k $r $B --rate $k --modes a8 --m 16,17,24,32,33,40,48,49,56,64,65,80,96,97,112,128 --cold --i8v 1
done; done
echo I8X_DONE
