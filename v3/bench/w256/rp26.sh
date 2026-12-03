#!/bin/bash
# w256c rp26.sh -- rocprofv3 kernel traces of bench_twopass (fin3, f16 slab, K2.75 gate_up) at 24 / 26 / 28 / 32 rows: which kernel makes 26 rows slower than 32
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib
cd /data/w256; mkdir -p rp
for M in 24 26 28 32; do
  rm -rf rp/s$M
  flock /root/card0.lock rocprofv3 --kernel-trace -d rp/s$M -o out -- build-fin3/plugins/exl3i/bench_twopass build-fin3/radiance_home/kernels/exl3i.so --rate 2.75 --modes a8 --m $M --shapes gate_up --reps 20 --cold > rp/s$M.txt 2>&1
  echo "== M $M"; grep -E "^gate_up" rp/s$M.txt | head -2; python3 rpk.py rp/s$M/out_results.db 2>/dev/null | head -6
done
