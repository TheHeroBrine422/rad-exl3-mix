#!/bin/bash
# w261 xbench2.sh -- what an a8g128 act mode would buy keptn's f16-act containers: f16 row vs A8 row at 1 / 8 rows (decode: DOT / KS
# form vs the byte-sum GEMV + pre-pass) and 2048 rows (prefill: T2 two-pass f16 vs the fused int8 A8 GEMM), per model's shapes, K3 / K5.
cd /data/q27/w261
declare -A D
D[q9]="gate_up:24576:4096:s,down:4096:12288,ssm_qkv:8192:4096,ssm_z:4096:4096,attn_qg:8192:4096,attn_k:1024:4096,attn_o:4096:4096"
D[g12]="gate_up:30720:3840:s,down:3840:15360,attn_q:4096:3840,attn_k:2048:3840,attn_o:3840:4096"
D[g4]="gate_up:20480:2560:s,down:2560:10240,attn_q:2048:2560,attn_k:512:2560,attn_o:2560:2048"
for mdl in q27 q9 g12 g4; do
  dims=""; [ $mdl != q27 ] && dims="--dims ${D[$mdl]}"
  for k in 3 5; do ./bench.sh xact-$mdl-k$k 2 xm --rate $k --modes f16,a8 --m 1,8,2048 --cold $dims; done
done
echo XBENCH2_DONE
