#!/bin/bash
# w253 bisect of oot's batch-1 decode GEMV slowdown: oot exl3i with exl3i_mad_gemv_kernel's amdgpu_waves_per_eu attribute removed -> /data/w253/oot-wpe-home (kernels/exl3i.so replaced, all else = oot-home)
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm
W=/data/w253; rm -rf $W/src-oot-wpe; cp -r $W/src-oot $W/src-oot-wpe; cd $W/src-oot-wpe
F=plugins/exl3i/exl3i_mad.hip.h
python3 - $F <<'PY'
import sys
p=sys.argv[1]; s=open(p).read()
old="__attribute__((amdgpu_waves_per_eu((TT >= 4 || R::NW == 3) ? 6 : 8, (TT >= 4 || R::NW == 3) ? 6 : 8)))\n"
assert old in s
open(p,"w").write(s.replace(old,""))
PY
grep -n "waves_per_eu" $F
cmake -S . -B $W/build-oot-wpe -G Ninja -DCMAKE_PREFIX_PATH=$W/sdk -DCMAKE_BUILD_TYPE=Release -DRAD_PLUGIN_INSTALL_HOME=$W/oot-wpe-plug -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DEXL3_OOT_GFX12_TARGETS=gfx1201 \
  -DEXL3_BUILD_TESTS=OFF -DEXL3_BUILD_KERNELS=ON -DEXL3_BUILD_QUANT=OFF -DEXL3_BUILD_QWEN35=OFF -DEXL3_BUILD_BAILING=OFF -DEXL3_BUILD_NEMOTRONH=OFF -DEXL3_BUILD_HY4=OFF -DEXL3_BUILD_GEMMA4=OFF -DEXL3_BUILD_RICURSIVE=OFF > $W/logs/conf-wpe.log 2>&1; echo CONF=$?
nice -n 19 cmake --build $W/build-oot-wpe -j3 > $W/logs/build-wpe.log 2>&1; echo BUILD=$?
find $W/build-oot-wpe -name "exl3i.so"
