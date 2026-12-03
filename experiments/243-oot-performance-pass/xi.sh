#!/bin/bash
# expI: ks64b with device printf timestamps (s_memrealtime, 100 MHz) per workgroup of column blocks 0..1: entry, K-loop end, after the counter, end
W=/data/w256; rm -rf $W/src-expi; cp -r $W/src-ks64b $W/src-expi
python3 - <<'PY'
p='/data/w256/src-expi/plugins/exl3i/exl3i_nt.hip.h'; s=open(p).read()
a='''  constexpr int NW = R::NW;
  const int WORDS = R::words(m);
  constexpr int PF = MT == 1 && !PREP ? EXL3I_DEC_PF : EXL3R4D_NT_PF;'''
assert s.count(a)==1
s=s.replace(a,a+'''
  const unsigned long long dbg_t0 = wall_clock64();
  [[maybe_unused]] unsigned long long dbg_t1 = 0;''')
i=s.index("// This slice's raw sums.")
a='''    __shared__ unsigned s_arrived;'''
j=s.index(a,i)
s=s[:j]+'''    dbg_t1 = wall_clock64();
'''+s[j:]
a='''    if (s_arrived != (unsigned)ksn - 1u) return;   // workgroup-uniform'''
j=s.index(a,i)
s=s[:j]+'''    const unsigned long long dbg_t2 = wall_clock64();
    if (MT > 1 && threadIdx.x == 0 && blockIdx.x < 2 && s_arrived != (unsigned)ksn - 1u)
      printf("DBG cb %d z %d arr %u t0 %llu loop %llu cnt %llu\\n", cb, (int)blockIdx.z, s_arrived, dbg_t0, dbg_t1, dbg_t2);
'''+s[j:]
a='''#pragma unroll
  for (int t = 0; t < MT; t++) {
    if (SK > 1) splitk_reduce<NPW>(acc[t], lds, col_local, ksplit, SK, lane);'''
j=s.index(a,i)
s=s[:j]+'''  if constexpr (KS && MT > 1) {
    const unsigned long long dbg_t3 = wall_clock64();
    if (threadIdx.x == 0 && blockIdx.x < 2) printf("DBG cb %d z %d LAST t0 %llu loop %llu sums %llu\\n", cb, (int)blockIdx.z, dbg_t0, dbg_t1, dbg_t3);
  }
'''+s[j:]
open(p,'w').write(s)
PY
cd $W; J=8 ./bvar.sh expi > logs/bvar-expi.out 2>&1 || { tail -30 logs/build-expi.log; exit 1; }
export PATH=/opt/rocm/bin:$PATH ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
flock /root/card0.lock build-expi/plugins/exl3i/bench_twopass build-expi/radiance_home/kernels/exl3i.so --rate 2 --modes a8 --m 64 --shapes down --reps 5 --ksplit 2 > logs/expi.txt 2>&1
grep -c DBG logs/expi.txt; tail -n 30 logs/expi.txt
