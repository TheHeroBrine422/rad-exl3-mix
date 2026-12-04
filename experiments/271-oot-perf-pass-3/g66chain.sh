#!/bin/bash
# w271 g66chain.sh -- box2 card 3, unattended, restartable: the fused A8 GEMM at waves_per_eu (6,6) without spills (g66 = the rebased -2 head,
# keptn's b623dcc) against keptn's (5,5) (g55 = the same tree with exl3i_8a8.hip.h / exl3i_a8_prep.hip of e93e793): the compiler's resource
# usage of both (spill.sh), bench_twopass --modes a8 --cold at K2 / K4 / K6, 129 .. 4096 rows, 2 interleaved rounds (w261's bench + more rows),
# then w261's e2e rows (prefill 2k / 8k / 32k, DFlash2 off, 2.00 and 6.00, TP1, two interleaved passes: list-g66-c3.txt).
cd /data/q27/w271
while ! grep -q "BVAR_OK\|FAIL" logs/bvar-g55.out || ! grep -q "BVAR_OK\|FAIL" logs/bvar-g66.out; do sleep 10; done
for b in g55 g66; do [ -s logs/spillsum-$b.txt ] || ./spill.sh $b > logs/spillsum-$b.txt 2>&1; done
for k in 2 4 6; do CARD=3 ./bench.sh g6k$k 2 "g66 g55" --rate $k --modes a8 --m 129,256,512,1024,2048,4096 --cold; done
./runspeed.sh list-g66-c3.txt > logs/run-g66-c3.out 2>&1
echo G66CHAIN_DONE
