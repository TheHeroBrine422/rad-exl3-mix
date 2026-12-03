#!/bin/bash
# expE: ks64b without the two __threadfence() of the slab-form KS; expF: ks64b whose finisher reads no partials (its own sums only)
W=/data/w256
for e in expe expf; do rm -rf $W/src-$e; cp -r $W/src-ks64b $W/src-$e; done
python3 - <<'PY'
p='/data/w256/src-expe/plugins/exl3i/exl3i_nt.hip.h'; s=open(p).read()
a='''    __shared__ unsigned s_arrived;
    __threadfence();
    __syncthreads();
    if (tid == 0)
      s_arrived = __hip_atomic_fetch_add(&kctr[cb], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived != (unsigned)ksn - 1u) return;   // workgroup-uniform
    if (tid == 0) __hip_atomic_store(&kctr[cb], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();'''
i=s.index('// This slice\'s raw sums.')
j=s.index(a,i)
s=s[:j]+a.replace('    __threadfence();\n','')+s[j+len(a):]
open(p,'w').write(s)
p='/data/w256/src-expf/plugins/exl3i/exl3i_nt.hip.h'; s=open(p).read()
a='''        if (MT > 1 || nl < nrun)
          for (int z = 0; z < ksn; z++) {'''
assert s.count(a)==1; s=s.replace(a,'''        if (MT > 1) s = acc[t][j];
        else if (nl < nrun)
          for (int z = 0; z < ksn; z++) {''')
open(p,'w').write(s)
PY
cd $W
for e in expe expf; do J=8 ./bvar.sh $e > logs/bvar-$e.out 2>&1 || exit 1; done
export PATH=/opt/rocm/bin:$PATH ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
for e in expe expf; do for k in 2 8; do rm -rf rp/$e-ks$k; flock /root/card0.lock rocprofv3 --kernel-trace -d rp/$e-ks$k -o out -- build-$e/plugins/exl3i/bench_twopass build-$e/radiance_home/kernels/exl3i.so --rate 2 --modes a8 --m 64 --shapes down --reps 20 --ksplit $k > rp/$e-ks$k.txt 2>&1; python3 rpk.py rp/$e-ks$k/out_results.db | head -2; done; done
