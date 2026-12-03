#!/bin/bash
# w256 bvar.sh NAME [PLUGINS] -- rebuild exl3i.so (and qwen35_exl3.so with PLUGINS=q) of /data/w256/src-NAME, tests on;
# -> /data/w256/home-NAME = home-main with those .so replaced (symlinks for the rest).
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm
W=/data/w256; N=$1; P=${2:-k}; cd $W/src-$N || exit 1
Q=OFF; [[ $P == *q* ]] && Q=ON
cmake -S . -B $W/build-$N -G Ninja -DCMAKE_PREFIX_PATH=$W/sdk -DCMAKE_BUILD_TYPE=Release -DRAD_PLUGIN_INSTALL_HOME=$W/plug-$N -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DEXL3_OOT_GFX12_TARGETS=gfx1201 \
  -DEXL3_BUILD_TESTS=${TESTS:-ON} -DEXL3_BUILD_KERNELS=ON -DEXL3_BUILD_QUANT=OFF -DEXL3_BUILD_QWEN35=$Q -DEXL3_BUILD_BAILING=OFF -DEXL3_BUILD_NEMOTRONH=OFF -DEXL3_BUILD_HY4=OFF -DEXL3_BUILD_GEMMA4=OFF -DEXL3_BUILD_RICURSIVE=OFF > $W/logs/conf-$N.log 2>&1 || { echo CONF FAIL; exit 1; }
nice -n 10 cmake --build $W/build-$N -j${J:-8} > $W/logs/build-$N.log 2>&1 || { echo BUILD FAIL; tail -20 $W/logs/build-$N.log; exit 1; }
H=$W/home-$N; rm -rf $H; mkdir -p $H/kernels $H/architectures; ln -s $W/home-main/quantizers $H/quantizers
for d in kernels architectures; do for f in $W/home-main/$d/*; do ln -s $(readlink -f $f) $H/$d/$(basename $f); done; done
rm $H/kernels/exl3i.so; cp $W/build-$N/radiance_home/kernels/exl3i.so $H/kernels/exl3i.so
if [ $Q = ON ]; then for f in $W/build-$N/radiance_home/architectures/*.so; do rm -f $H/architectures/$(basename $f); cp $f $H/architectures/; done; fi
ls -la $H/kernels/exl3i.so; echo BVAR_OK $N
