#!/bin/bash
# w253: build + install stock radiance v2.4.1 (fe12b49a) for gfx1201 only on dad1. Restartable (cmake / ninja skip done work).
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm
W=/data/w253; S=$W/src-stock; B=$W/build-stock; P=$W/sdk
cd $W || exit 1
[ -f $B/build.ninja ] || { cmake -S $S -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201 -DRAD_BUILD_TESTS=OFF \
  -DCMAKE_INSTALL_PREFIX=$P > $W/logs/conf-stock.log 2>&1; echo CONF_RC=$?; }
nice -n 5 cmake --build $B -j${J:-6} > $W/logs/build-stock.log 2>&1; echo BUILD_RC=$?
cmake --install $B > $W/logs/install-stock.log 2>&1; echo INSTALL_RC=$?
