#!/bin/bash
# expH: ks64b with the counter atomic kept but no early return: every slice continues (reset, fence, partial sums, epilogue)
W=/data/w256; rm -rf $W/src-exph; cp -r $W/src-ks64b $W/src-exph
python3 - <<'PY'
p='/data/w256/src-exph/plugins/exl3i/exl3i_nt.hip.h'; s=open(p).read()
i=s.index("// This slice's raw sums.")
a='''    if (s_arrived != (unsigned)ksn - 1u) return;   // workgroup-uniform'''
j=s.index(a,i)
s=s[:j]+'''    if (MT == 1 && s_arrived != (unsigned)ksn - 1u) return;   // workgroup-uniform'''+s[j+len(a):]
open(p,'w').write(s)
PY
cd $W; J=8 ./bvar.sh exph > logs/bvar-exph.out 2>&1 || { tail -30 logs/build-exph.log; exit 1; }
export PATH=/opt/rocm/bin:$PATH ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
for k in 2 8; do rm -rf rp/exph-ks$k; flock /root/card0.lock rocprofv3 --kernel-trace -d rp/exph-ks$k -o out -- build-exph/plugins/exl3i/bench_twopass build-exph/radiance_home/kernels/exl3i.so --rate 2 --modes a8 --m 64 --shapes down --reps 20 --ksplit $k > rp/exph-ks$k.txt 2>&1; python3 rpk.py rp/exph-ks$k/out_results.db | head -2; done
