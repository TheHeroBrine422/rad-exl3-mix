#!/bin/bash
# make experiment variants of src-ks64 on dad1: exp1 = KS without partial traffic; exp2 = KS kernel with the K loop skipped
W=/data/w256
for e in exp1 exp2; do rm -rf $W/src-$e; cp -r $W/src-ks64 $W/src-$e; done
python3 - <<'PY'
p='/data/w256/src-exp1/plugins/exl3i/exl3i_nt.hip.h'; s=open(p).read()
a='''        if (16 * t + nl < nrun) {
          float* const d = pz'''
assert s.count(a)==1; s=s.replace(a,'''        if (16 * t + nl < nrun && false) {
          float* const d = pz''')
a='''        if (16 * t + nl < nrun)
          for (int z = 0; z < ksn; z++) {'''
assert s.count(a)==1; s=s.replace(a,'''        if (16 * t + nl < nrun && false)
          for (int z = 0; z < ksn; z++) {''')
open(p,'w').write(s)
p='/data/w256/src-exp2/plugins/exl3i/exl3i_nt.hip.h'; s=open(p).read()
a='''  if constexpr (PREP && EXL3R4D_NT_ALDS) {'''
assert s.count(a)==1; s=s.replace(a,'''  if constexpr (PREP && EXL3R4D_NT_ALDS && KS) {
  } else if constexpr (PREP && EXL3R4D_NT_ALDS) {''')
open(p,'w').write(s)
PY
cd $W; TESTS=ON J=8 ./bvar.sh exp1 > logs/bvar-exp1.out 2>&1; J=8 ./bvar.sh exp2 > logs/bvar-exp2.out 2>&1
export PATH=/opt/rocm/bin:$PATH ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
for v in exp1 exp2; do for k in 1 2 4; do rm -rf rp/$v-ks$k; flock /root/card0.lock rocprofv3 --kernel-trace -d rp/$v-ks$k -o out -- build-$v/plugins/exl3i/bench_twopass build-$v/radiance_home/kernels/exl3i.so --rate 2 --modes a8 --m 64 --shapes down --reps 20 --ksplit $k > rp/$v-ks$k.txt 2>&1; python3 rpk.py rp/$v-ks$k/out_results.db | head -3; done; done
