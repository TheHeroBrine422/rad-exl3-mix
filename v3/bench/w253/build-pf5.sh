#!/bin/bash
# w253 build-pf5.sh NAME -- oot exl3i with exl3i_a8_prep.hip's fused A8 prefill GEMM at amdgpu_waves_per_eu(6, 6) (ours; oot has 5, 5) -> /data/w253/oot-NAME-home
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm
W=/data/w253; N=$1; rm -rf $W/src-oot-$N; cp -r $W/src-oot $W/src-oot-$N; cd $W/src-oot-$N
python3 - plugins/exl3i/exl3i_a8_prep.hip <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
old = "__attribute__((amdgpu_waves_per_eu(5, 5)))"; assert s.count(old) == 1
open(p, "w").write(s.replace(old, "__attribute__((amdgpu_waves_per_eu(6, 6)))"))
PY
cmake -S . -B $W/build-oot-$N -G Ninja -DCMAKE_PREFIX_PATH=$W/sdk -DCMAKE_BUILD_TYPE=Release -DRAD_PLUGIN_INSTALL_HOME=$W/oot-$N-plug -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DEXL3_OOT_GFX12_TARGETS=gfx1201 \
  -DEXL3_BUILD_TESTS=OFF -DEXL3_BUILD_KERNELS=ON -DEXL3_BUILD_QUANT=OFF -DEXL3_BUILD_QWEN35=OFF -DEXL3_BUILD_BAILING=OFF -DEXL3_BUILD_NEMOTRONH=OFF -DEXL3_BUILD_HY4=OFF -DEXL3_BUILD_GEMMA4=OFF -DEXL3_BUILD_RICURSIVE=OFF > $W/logs/conf-$N.log 2>&1; echo CONF=$?
nice -n 19 cmake --build $W/build-oot-$N -j3 > $W/logs/build-$N.log 2>&1; echo BUILD=$?
H=$W/oot-$N-home; rm -rf $H; mkdir -p $H/kernels; ln -s $W/oot-home/architectures $H/architectures; ln -s $W/oot-home/quantizers $H/quantizers
for f in $W/oot-home/kernels/*; do ln -s $(readlink -f $f) $H/kernels/$(basename $f); done; rm $H/kernels/exl3i.so
cp $W/build-oot-$N/radiance_home/kernels/exl3i.so $H/kernels/exl3i.so; ls -la $H/kernels/exl3i.so
