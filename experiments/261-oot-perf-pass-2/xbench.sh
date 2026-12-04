#!/bin/bash
# w261 xbench.sh -- cross-model kernel benches (R9700 card $CARD, build xm = the -2 head with bench_twopass --dims): per model's real
# shapes (a) f16 row vs A8 row around the 129-row threshold, (b) INT8 VERIFY on / off at 17..128 rows, (c) the K split at 1 / 8 / 32 / 64 rows
# (pin 1 = off, 0 = the shipped rule, 4 / 8 / 16 forced), (d) the fused A8 GEMM's waves_per_eu (5,5) (g55) vs (6,6) (nhead0) at 2048 rows.
# Outputs bench/x<test>-<model>-k<K>-<build>-rR.txt. Models: q27 (the trunk list), q9 (ornith), g12, g4 (nemotron e4b), g31 if its dims are set.
cd /data/q27/w261
declare -A D
D[q9]="gate_up:24576:4096:s,down:4096:12288,ssm_qkv:8192:4096,ssm_z:4096:4096,attn_qg:8192:4096,attn_k:1024:4096,attn_o:4096:4096"
D[g12]="gate_up:30720:3840:s,down:3840:15360,attn_q:4096:3840,attn_k:2048:3840,attn_o:3840:4096"
D[g4]="gate_up:20480:2560:s,down:2560:10240,attn_q:2048:2560,attn_k:512:2560,attn_o:2560:2048"
D[g31]="${G31_DIMS:-}"
for mdl in q27 q9 g12 g4 g31; do
  dims=""; [ $mdl != q27 ] && { [ -z "${D[$mdl]}" ] && continue; dims="--dims ${D[$mdl]}"; }
  for k in 3 5; do
    ./bench.sh xthr-$mdl-k$k 2 xm --rate $k --modes f16,a8 --m 96,128,129,160,192,256,384,512 --cold $dims
    ./bench.sh xi8off-$mdl-k$k 1 xm --rate $k --modes a8 --m 17,32,64,128 --cold --i8v 2 $dims
    ./bench.sh xi8on-$mdl-k$k 1 xm --rate $k --modes a8 --m 17,32,64,128 --cold --i8v 1 $dims
    for ks in 1 0 4 8 16; do ./bench.sh xks$ks-$mdl-k$k 1 xm --rate $k --modes f16,a8 --m 1,8,32,64 --cold --ksplit $ks $dims; done
  done
done
echo XBENCH_DONE
