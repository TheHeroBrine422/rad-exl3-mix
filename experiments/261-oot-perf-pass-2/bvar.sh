#!/bin/bash
# w261 bvar.sh NAME [PLUGINS] -- box2: rebuild exl3i.so (+ the arch plugins that include common/exl3_arch with PLUGINS containing q: qwen35_exl3,
# gemma4_exl3) of /data/q27/w261/src-NAME, tests on -> /data/q27/w261/home-NAME = home-main with those .so replaced (symlinks for the rest).
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs
W=/data/q27/w261; N=$1; P=${2:-k}; F=${3:-}; cd $W/src-$N || exit 1   # F: extra -D defines (tuning variants)
Q=OFF; [[ $P == *q* ]] && Q=ON
cmake -S . -B $W/build-$N -G Ninja -DCMAKE_PREFIX_PATH=/data/w253/sdk -DCMAKE_BUILD_TYPE=Release -DRAD_PLUGIN_INSTALL_HOME=$W/plug-$N -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DEXL3_OOT_GFX12_TARGETS=gfx1201 -DCMAKE_HIP_FLAGS="$F" -DCMAKE_CXX_FLAGS="$F" -DCMAKE_C_FLAGS="$F" \
  -DEXL3_BUILD_TESTS=${TESTS:-ON} -DEXL3_BUILD_KERNELS=ON -DEXL3_BUILD_QUANT=OFF -DEXL3_BUILD_QWEN35=$Q -DEXL3_BUILD_BAILING=OFF -DEXL3_BUILD_NEMOTRONH=OFF -DEXL3_BUILD_HY4=OFF -DEXL3_BUILD_GEMMA4=$Q -DEXL3_BUILD_RICURSIVE=OFF > $W/logs/conf-$N.log 2>&1 || { echo CONF FAIL; exit 1; }
nice -n 5 cmake --build $W/build-$N -j${J:-16} > $W/logs/build-$N.log 2>&1 || { echo BUILD FAIL; grep -B2 -A12 "error:" $W/logs/build-$N.log | head -60; exit 1; }
B=${BASEHOME:-home-main}
H=$W/home-$N; rm -rf $H; mkdir -p $H/kernels $H/architectures; ln -s $W/$B/quantizers $H/quantizers
for d in kernels architectures; do for f in $W/$B/$d/*; do ln -s $(readlink -f $f) $H/$d/$(basename $f); done; done
rm $H/kernels/exl3i.so; cp $W/build-$N/radiance_home/kernels/exl3i.so $H/kernels/exl3i.so
if [ $Q = ON ]; then for f in $W/build-$N/radiance_home/architectures/*.so; do rm -f $H/architectures/$(basename $f); cp $f $H/architectures/; done; fi
ls -la $H/kernels/exl3i.so; echo BVAR_OK $N
