#!/bin/bash
# w261 i8bench.sh [ROUNDS] -- R9700 kernel bench of the slab form, INT8 VERIFY on (pin 1) vs off (pin 2), at K2..K6 and 17..128 rows
# (bench_twopass of build-head, --cold; card $CARD under its lock) -> bench/i8on-k<K>-head-rR.txt, bench/i8off-k<K>-head-rR.txt
cd /data/q27/w261; R=${1:-2}
for r in $(seq 1 $R); do for k in 2 3 4 5 6; do
  ./bench.sh i8off-k$k $r head --rate $k --modes a8 --m 16,17,24,32,48,64,96,128 --cold --i8v 2
  ./bench.sh i8on-k$k $r head --rate $k --modes a8 --m 16,17,24,32,48,64,96,128 --cold --i8v 1
done; done
echo I8BENCH_DONE
