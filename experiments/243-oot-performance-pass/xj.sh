#!/bin/bash
# expJ: ks64d (row layout e) where non-last slices skip the sums and the epilogue by a WG-uniform flag instead of returning
W=/data/w256; rm -rf $W/src-expj; cp -r $W/src-ks64e $W/src-expj
python3 - <<'PY'
p='/data/w256/src-expj/plugins/exl3i/exl3i_nt.hip.h'; s=open(p).read()
a='''    if (s_arrived[0] != (unsigned)ksn - 1u) return;   // workgroup-uniform'''
assert s.count(a)==1
s=s.replace(a,'''    const bool ks_last = MT == 1 || s_arrived[0] == (unsigned)ksn - 1u;
    if (MT == 1 && !ks_last) return;''')
a='''    if (tid == 0) __hip_atomic_store(&kctr[cb], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();'''
i=s.index('const bool ks_last')
j=s.index(a,i)
s=s[:j]+'''    if (tid == 0 && ks_last) __hip_atomic_store(&kctr[cb], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();'''+s[j+len(a):]
a='''        if (16 * t + nl < nrun)
          for (int z = 0; z < ksn; z++) {'''
j=s.index(a,i)
s=s[:j]+'''        if (ks_last && 16 * t + nl < nrun)
          for (int z = 0; z < ksn; z++) {'''+s[j+len(a):]
# epilogue: only the last arriver stores (live flag)
a='''    epilogue_block<NPW, 1, false, false, EXL3R4D_NT_EPIC>(p, w, acc[t], col_local, ksplit, lane, cb, row[t],
                                                        in_run[t], true, lds + rg * 4096, nullptr, r16);   // 16 KB a group'''
assert s.count(a)==1
s=s.replace(a,'''    epilogue_block<NPW, 1, false, false, EXL3R4D_NT_EPIC>(p, w, acc[t], col_local, ksplit, lane, cb, row[t],
                                                        in_run[t] && ks_flag, true, lds + rg * 4096, nullptr, r16);   // 16 KB a group''')
a='''  if constexpr (KS) {
    // this slice's raw sums'''
s=s.replace(a,'''  [[maybe_unused]] bool ks_flag = true;
  if constexpr (KS) {
    // this slice's raw sums''')
s=s.replace('''    const bool ks_last = MT == 1 || s_arrived[0] == (unsigned)ksn - 1u;''','''    const bool ks_last = MT == 1 || s_arrived[0] == (unsigned)ksn - 1u;
    ks_flag = ks_last;''')
open(p,'w').write(s)
PY
grep -n "ks_flag\|ks_last" $W/src-expj/plugins/exl3i/exl3i_nt.hip.h | head
cd $W; J=8 ./bvar.sh expj > logs/bvar-expj.out 2>&1 || { tail -30 logs/build-expj.log; exit 1; }
export PATH=/opt/rocm/bin:$PATH ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
for k in 2 8; do rm -rf rp/expj-ks$k; flock /root/card0.lock rocprofv3 --kernel-trace -d rp/expj-ks$k -o out -- build-expj/plugins/exl3i/bench_twopass build-expj/radiance_home/kernels/exl3i.so --rate 2 --modes a8 --m 64 --shapes down --reps 20 --ksplit $k > rp/expj-ks$k.txt 2>&1; python3 rpk.py rp/expj-ks$k/out_results.db | head -2; cat rp/expj-ks$k.txt | grep down; done
