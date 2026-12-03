#!/bin/bash
# expC: KS slab form where every slice runs the epilogue on its own sums (no partials, no counters): the K loop's cost alone (results wrong)
W=/data/w256; rm -rf $W/src-expc; cp -r $W/src-ks64b $W/src-expc
python3 - <<'PY'
p='/data/w256/src-expc/plugins/exl3i/exl3i_nt.hip.h'; s=open(p).read()
a='''  if constexpr (KS) {
    // This slice's raw sums.'''
assert s.count(a)==1; s=s.replace(a,'''  if constexpr (KS && MT == 1) {
    // This slice's raw sums.''')
open(p,'w').write(s)
PY
cd $W; J=8 ./bvar.sh expc > logs/bvar-expc.out 2>&1 || exit 1
export PATH=/opt/rocm/bin:$PATH ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
for k in 1 2 4 8; do rm -rf rp/c-ks$k; flock /root/card0.lock rocprofv3 --kernel-trace -d rp/c-ks$k -o out -- build-expc/plugins/exl3i/bench_twopass build-expc/radiance_home/kernels/exl3i.so --rate 2 --modes a8 --m 64 --shapes down --reps 20 --ksplit $k > rp/c-ks$k.txt 2>&1; python3 rpk.py rp/c-ks$k/out_results.db | head -2; done
