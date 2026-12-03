#!/bin/bash
# GEMV occupancy pins on top of src-pre2: g10 / g12 = amdgpu_waves_per_eu(10/12) for TT < 4 (6 for TT >= 4 / NW 3), as the pin main had at 8
W=/data/w256
for v in ${GV:-10 12}; do
  rm -rf $W/src-g$v; cp -r $W/src-pre2 $W/src-g$v
  python3 - $W/src-g$v/plugins/exl3i/exl3i_mad.hip.h $v <<'PY'
import sys; p,v=sys.argv[1],sys.argv[2]; s=open(p).read()
a='''template <class R, int NPW, int TT, bool KS, class CH = R4dUnchained>
__global__ void __launch_bounds__(256)
exl3i_mad_gemv_kernel(Exl3iGemm q) {'''
assert s.count(a)==1
s=s.replace(a,f'''template <class R, int NPW, int TT, bool KS, class CH = R4dUnchained>
__global__ void __launch_bounds__(256)
__attribute__((amdgpu_waves_per_eu((TT >= 4 || R::NW == 3) ? 6 : {v}, (TT >= 4 || R::NW == 3) ? 6 : {v})))
exl3i_mad_gemv_kernel(Exl3iGemm q) {{''')
open(p,'w').write(s)
PY
  cd $W; J=8 ./bvar.sh g$v > logs/bvar-g$v.out 2>&1 || echo FAIL $v
done
