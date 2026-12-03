#!/bin/bash
# w253 build-fix2.sh NAME -- oot exl3i with ALL THREE waves_per_eu findings reverted (build-fix.sh's two plus exl3i_nt.hip.h's exl3i_gemm_nt_kernel attribute removed) to ours' values:
#   exl3i_mad.hip.h : exl3i_mad_gemv_kernel without its amdgpu_waves_per_eu((TT >= 4 || NW == 3) ? 6 : 8) attribute  (batch-1 decode -25 %)
#   exl3i_a8_prep.hip: exl3i_a8_gemmd_kernel at amdgpu_waves_per_eu(6, 6) instead of (5, 5)                           (prefill -3 %)
# -> /data/w253/oot-NAME-home (exl3i.so replaced, all else = oot-home). Patch: exl3i-waves-per-eu-3.patch (see the report).
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm
W=/data/w253; N=$1; rm -rf $W/src-oot-$N; cp -r $W/src-oot $W/src-oot-$N; cd $W/src-oot-$N
python3 - plugins/exl3i <<'PY'
import sys
d = sys.argv[1]
p = d + "/exl3i_mad.hip.h"; s = open(p).read()
a = "__attribute__((amdgpu_waves_per_eu((TT >= 4 || R::NW == 3) ? 6 : 8, (TT >= 4 || R::NW == 3) ? 6 : 8)))\n"; assert s.count(a) == 1
open(p, "w").write(s.replace(a, ""))
p = d + "/exl3i_a8_prep.hip"; s = open(p).read()
old = "__attribute__((amdgpu_waves_per_eu(5, 5)))"; assert s.count(old) == 1
open(p, "w").write(s.replace(old, "__attribute__((amdgpu_waves_per_eu(6, 6)))"))
p = d + "/exl3i_nt.hip.h"; s = open(p).read()
old = "__attribute__((amdgpu_waves_per_eu((MT > 1 || R::NW == 3 || NPW == 4) ? 6 : 8, (MT > 1 || R::NW == 3 || NPW == 4) ? 6 : 8)))\n"; assert s.count(old) == 1
open(p, "w").write(s.replace(old, ""))
PY
cmake -S . -B $W/build-oot-$N -G Ninja -DCMAKE_PREFIX_PATH=$W/sdk -DCMAKE_BUILD_TYPE=Release -DRAD_PLUGIN_INSTALL_HOME=$W/oot-$N-plug -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DEXL3_OOT_GFX12_TARGETS=gfx1201 \
  -DEXL3_BUILD_TESTS=OFF -DEXL3_BUILD_KERNELS=ON -DEXL3_BUILD_QUANT=OFF -DEXL3_BUILD_QWEN35=OFF -DEXL3_BUILD_BAILING=OFF -DEXL3_BUILD_NEMOTRONH=OFF -DEXL3_BUILD_HY4=OFF -DEXL3_BUILD_GEMMA4=OFF -DEXL3_BUILD_RICURSIVE=OFF > $W/logs/conf-$N.log 2>&1; echo CONF=$?
nice -n 19 cmake --build $W/build-oot-$N -j3 > $W/logs/build-$N.log 2>&1; echo BUILD=$?
H=$W/oot-$N-home; rm -rf $H; mkdir -p $H/kernels; ln -s $W/oot-home/architectures $H/architectures; ln -s $W/oot-home/quantizers $H/quantizers
for f in $W/oot-home/kernels/*; do ln -s $(readlink -f $f) $H/kernels/$(basename $f); done; rm $H/kernels/exl3i.so
cp $W/build-oot-$N/radiance_home/kernels/exl3i.so $H/kernels/exl3i.so; ls -la $H/kernels/exl3i.so
diff -u /data/w253/src-oot/plugins/exl3i/exl3i_mad.hip.h plugins/exl3i/exl3i_mad.hip.h > $W/exl3i-waves-per-eu-3.patch; diff -u /data/w253/src-oot/plugins/exl3i/exl3i_a8_prep.hip plugins/exl3i/exl3i_a8_prep.hip >> $W/exl3i-waves-per-eu-3.patch; diff -u /data/w253/src-oot/plugins/exl3i/exl3i_nt.hip.h plugins/exl3i/exl3i_nt.hip.h >> $W/exl3i-waves-per-eu-3.patch; true
