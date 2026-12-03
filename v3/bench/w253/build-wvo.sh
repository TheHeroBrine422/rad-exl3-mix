#!/bin/bash
# w253 bisect (2): oot exl3i with exl3i_mad_gemv_body's weight-offset registers hoisted as in ours (wvo[2][NW], 9a20d9be) -- attribute kept -> /data/w253/oot-wvo-home.
# BOTH=1: also drop the amdgpu_waves_per_eu attribute (-> oot-both-home).
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm
W=/data/w253; N=${BOTH:+both}; N=${N:-wvo}; rm -rf $W/src-oot-$N; cp -r $W/src-oot $W/src-oot-$N; cd $W/src-oot-$N
F=plugins/exl3i/exl3i_mad.hip.h
python3 - $F ${BOTH:-0} <<'PY'
import sys
p, both = sys.argv[1], sys.argv[2] == "1"; s = open(p).read()
old1 = """  [[maybe_unused]] const unsigned bwm = 4u * (unsigned)plan.woff[0][0];
  [[maybe_unused]] const unsigned bw0 = 4u * (unsigned)plan.woff[0][1];
  [[maybe_unused]] const unsigned bwp = 4u * (unsigned)plan.woff[1][NW - 1];
"""
new1 = """  unsigned wvo[2][NW];
#pragma unroll
  for (int r = 0; r < 2; r++)
#pragma unroll
    for (int x = 0; x < NW; x++) wvo[r][x] = 4u * (unsigned)plan.woff[r][x];
  [[maybe_unused]] const unsigned bwm = wvo[0][0], bw0 = wvo[0][1], bwp = wvo[1][NW - 1];
"""
old2 = "W[j][r][x] = __builtin_amdgcn_raw_buffer_load_b32(wrs, 4u * (unsigned)plan.woff[r][x] + j * jbytes, so, kAux);"
new2 = "W[j][r][x] = __builtin_amdgcn_raw_buffer_load_b32(wrs, wvo[r][x] + j * jbytes, so, kAux);"
assert old1 in s and old2 in s
s = s.replace(old1, new1).replace(old2, new2)
if both:
    a = "__attribute__((amdgpu_waves_per_eu((TT >= 4 || R::NW == 3) ? 6 : 8, (TT >= 4 || R::NW == 3) ? 6 : 8)))\n"
    assert a in s; s = s.replace(a, "")
open(p, "w").write(s)
PY
cmake -S . -B $W/build-oot-$N -G Ninja -DCMAKE_PREFIX_PATH=$W/sdk -DCMAKE_BUILD_TYPE=Release -DRAD_PLUGIN_INSTALL_HOME=$W/oot-$N-plug -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DEXL3_OOT_GFX12_TARGETS=gfx1201 \
  -DEXL3_BUILD_TESTS=OFF -DEXL3_BUILD_KERNELS=ON -DEXL3_BUILD_QUANT=OFF -DEXL3_BUILD_QWEN35=OFF -DEXL3_BUILD_BAILING=OFF -DEXL3_BUILD_NEMOTRONH=OFF -DEXL3_BUILD_HY4=OFF -DEXL3_BUILD_GEMMA4=OFF -DEXL3_BUILD_RICURSIVE=OFF > $W/logs/conf-$N.log 2>&1; echo CONF=$?
nice -n 19 cmake --build $W/build-oot-$N -j3 > $W/logs/build-$N.log 2>&1; echo BUILD=$?
H=$W/oot-$N-home; rm -rf $H; mkdir -p $H/kernels; ln -s $W/oot-home/architectures $H/architectures; ln -s $W/oot-home/quantizers $H/quantizers
for f in $W/oot-home/kernels/*; do ln -s $(readlink -f $f) $H/kernels/$(basename $f); done; rm $H/kernels/exl3i.so
cp $W/build-oot-$N/radiance_home/kernels/exl3i.so $H/kernels/exl3i.so; ls -la $H/kernels/exl3i.so
