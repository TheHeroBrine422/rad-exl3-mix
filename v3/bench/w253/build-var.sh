#!/bin/bash
# w253 build-var.sh NAME MODE -- oot exl3i with a numerically-neutral change reverted, for the prefill-slowdown bisect -> /data/w253/oot-NAME-home (exl3i.so replaced, all else = oot-home).
#   MODE woff : exl3r4d_common.hip.h's Plan woff wrap back to ours' `(d + WORDS) % WORDS`
#   MODE uni  : exl3i_uniform_ptr (readfirstlane) back to the identity (ours had no such helper)
#   MODE wu   : both
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm
W=/data/w253; N=$1; MODE=$2; rm -rf $W/src-oot-$N; cp -r $W/src-oot $W/src-oot-$N; cd $W/src-oot-$N
python3 - plugins/exl3i/exl3r4d_common.hip.h $MODE <<'PY'
import sys
p, mode = sys.argv[1:3]; s = open(p).read()
if mode in ("woff", "wu"):
    old = """        const int d = de - (NW - 1) + x;
        woff[r][x] = d + ((d >> 31) & WORDS);"""
    assert old in s; s = s.replace(old, "        woff[r][x] = (de - (NW - 1) + x + WORDS) % WORDS;")
if mode in ("uni", "wu"):
    old = """  const uintptr_t u = (uintptr_t)p;
  const uint32_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)u);
  const uint32_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(u >> 32));
  return (const void*)(((uintptr_t)hi << 32) | lo);"""
    assert old in s; s = s.replace(old, "  return p;")
open(p, "w").write(s)
PY
cmake -S . -B $W/build-oot-$N -G Ninja -DCMAKE_PREFIX_PATH=$W/sdk -DCMAKE_BUILD_TYPE=Release -DRAD_PLUGIN_INSTALL_HOME=$W/oot-$N-plug -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DEXL3_OOT_GFX12_TARGETS=gfx1201 \
  -DEXL3_BUILD_TESTS=OFF -DEXL3_BUILD_KERNELS=ON -DEXL3_BUILD_QUANT=OFF -DEXL3_BUILD_QWEN35=OFF -DEXL3_BUILD_BAILING=OFF -DEXL3_BUILD_NEMOTRONH=OFF -DEXL3_BUILD_HY4=OFF -DEXL3_BUILD_GEMMA4=OFF -DEXL3_BUILD_RICURSIVE=OFF > $W/logs/conf-$N.log 2>&1; echo CONF=$?
nice -n 19 cmake --build $W/build-oot-$N -j3 > $W/logs/build-$N.log 2>&1; echo BUILD=$?
H=$W/oot-$N-home; rm -rf $H; mkdir -p $H/kernels; ln -s $W/oot-home/architectures $H/architectures; ln -s $W/oot-home/quantizers $H/quantizers
for f in $W/oot-home/kernels/*; do ln -s $(readlink -f $f) $H/kernels/$(basename $f); done; rm $H/kernels/exl3i.so
cp $W/build-oot-$N/radiance_home/kernels/exl3i.so $H/kernels/exl3i.so; ls -la $H/kernels/exl3i.so
