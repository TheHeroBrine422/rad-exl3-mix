#!/bin/bash
# expM: ks64e with the slab form's arrival word in the dynamic LDS (float index 4096: past the epilogue's 8 KB, inside the slab's 18 KB), no static LDS
W=/data/w256; rm -rf $W/src-expm; cp -r $W/src-ks64e $W/src-expm
python3 - <<'PY'
p='/data/w256/src-expm/plugins/exl3i/exl3i_nt.hip.h'; s=open(p).read()
a='''    __shared__ __attribute__((aligned(16))) unsigned s_arrived[4];'''
assert s.count(a)==1
s=s.replace(a,'''    unsigned* const s_arrived = (unsigned*)lds + 4096;''')
open(p,'w').write(s)
PY
cd $W; J=8 ./bvar.sh expm > logs/bvar-expm.out 2>&1 || { tail -30 logs/build-expm.log; exit 1; }
export PATH=/opt/rocm/bin:$PATH ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
for k in 2 8; do rm -rf rp/expm-ks$k; flock /root/card0.lock rocprofv3 --kernel-trace -d rp/expm-ks$k -o out -- build-expm/plugins/exl3i/bench_twopass build-expm/radiance_home/kernels/exl3i.so --rate 2 --modes a8 --m 64 --shapes down --reps 20 --ksplit $k > rp/expm-ks$k.txt 2>&1; python3 rpk.py rp/expm-ks$k/out_results.db | head -2; grep down rp/expm-ks$k.txt; done
