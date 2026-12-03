#!/bin/bash
# fused A8 GEMM (exl3i_a8_gemmd_kernel) waves_per_eu sweep on top of src-ks: 4, 7, 8, none (6 = ks)
W=/data/w256
for v in 4 7 8 n; do
  rm -rf $W/src-pfw$v; cp -r $W/src-ks $W/src-pfw$v
  f=$W/src-pfw$v/plugins/exl3i/exl3i_a8_prep.hip
  if [ $v = n ]; then sed -i 's/__launch_bounds__(exl3i_8a8::kPWaves \* exl3i_8a8::kWave) __attribute__((amdgpu_waves_per_eu(6, 6)))\nvoid exl3i_a8_gemmd_kernel/X/' $f; python3 - $f <<'PY'
import sys; p=sys.argv[1]; s=open(p).read()
a='__attribute__((amdgpu_waves_per_eu(6, 6)))\nvoid exl3i_a8_gemmd_kernel'
assert s.count(a)==1; s=s.replace(a,'\nvoid exl3i_a8_gemmd_kernel'); open(p,'w').write(s)
PY
  else python3 - $f $v <<'PY'
import sys; p,v=sys.argv[1],sys.argv[2]; s=open(p).read()
a='__attribute__((amdgpu_waves_per_eu(6, 6)))\nvoid exl3i_a8_gemmd_kernel'
assert s.count(a)==1; s=s.replace(a,f'__attribute__((amdgpu_waves_per_eu({v}, {v})))\nvoid exl3i_a8_gemmd_kernel'); open(p,'w').write(s)
PY
  fi
  cd $W; J=8 ./bvar.sh pfw$v > logs/bvar-pfw$v.out 2>&1 || echo FAIL $v
done
echo done
