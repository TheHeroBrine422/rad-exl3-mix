#!/bin/bash
# w271 dad1 bvar.sh NAME [CXXFLAGS] -- rebuild exl3i.so + its tests of /data/w271/src-NAME against w256's stock 2.4.1 SDK (/data/w256/sdk) ->
# /data/w271/build-NAME (bench_twopass, test_moe, ctests). CXXFLAGS: extra -D defines for tuning variants (HIP + CXX).
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm
W=/data/w271; N=$1; F=${2:-}; mkdir -p $W/logs; cd $W/src-$N || exit 1
cmake -S . -B $W/build-$N -G Ninja -DCMAKE_PREFIX_PATH=/data/w256/sdk -DCMAKE_BUILD_TYPE=Release -DRAD_PLUGIN_INSTALL_HOME=$W/plug-$N -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DEXL3_OOT_GFX12_TARGETS=gfx1201 \
  -DCMAKE_HIP_FLAGS="$F" -DCMAKE_CXX_FLAGS="$F" -DCMAKE_C_FLAGS="$F" \
  -DEXL3_BUILD_TESTS=ON -DEXL3_BUILD_KERNELS=ON -DEXL3_BUILD_QUANT=OFF -DEXL3_BUILD_QWEN35=OFF -DEXL3_BUILD_BAILING=OFF -DEXL3_BUILD_NEMOTRONH=OFF -DEXL3_BUILD_HY4=OFF -DEXL3_BUILD_GEMMA4=OFF -DEXL3_BUILD_RICURSIVE=OFF > $W/logs/conf-$N.log 2>&1 || { echo CONF FAIL; exit 1; }
nice -n 10 cmake --build $W/build-$N -j${J:-14} > $W/logs/build-$N.log 2>&1 || { echo BUILD FAIL; grep -B2 -A12 "error:" $W/logs/build-$N.log | head -60; exit 1; }
echo BVAR_OK $N
