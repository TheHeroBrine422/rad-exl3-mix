#!/bin/bash
# w271 gchain.sh -- box2, unattended, restartable: the MoE int8 prefill tile's double buffer + code prefetch + early svh (m3 = src-db3) against
# the rebased -2 head's kernels (m0 = src-db0), both with the gemma4 / qwen35 arch plugins on base home-h2: Gemma-4-26B-A4B m475 / m300 e2e on
# card 3 (TTFT 200 / 400 tokens, prefill 2k, decode b1 at ctx 0 / 8k / 32k with each prompt's prefill rate; DFlash2 off; two interleaved passes).
cd /data/q27/w271
[ -e home-m0/kernels/exl3i.so ] || { ln -sfn src-db0 src-m0; BASEHOME=home-h2 J=12 ./bvar.sh m0 q > logs/bvar-m0.out 2>&1; } &
[ -e home-m3/kernels/exl3i.so ] || { ln -sfn src-db3 src-m3; BASEHOME=home-h2 J=12 ./bvar.sh m3 q > logs/bvar-m3.out 2>&1; } &
wait
./runspeed.sh list-moe-c3.txt > logs/run-moe-c3.out 2>&1
echo GCHAIN_DONE
