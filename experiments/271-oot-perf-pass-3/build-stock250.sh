#!/bin/bash
# w271c build-stock250.sh -- box2: build + install stock radiance v2.5.0 (e96d7d3f, plugin ABI 47) for gfx1201 only, tests off
# -> SDK /data/q27/w271/sdk250 (w253's build-stock.sh recipe for 2.4.1). Source: src-stock250 (git archive of the tag, put there
# from the VM). Restartable (cmake / ninja skip done work). Log logs/{conf,build,install}-stock250.log.
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm
W=/data/q27/w271; S=$W/src-stock250; B=$W/build-stock250; P=$W/sdk250
cd $W || exit 1
[ -f $B/build.ninja ] || { cmake -S $S -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201 -DRAD_BUILD_TESTS=OFF \
  -DCMAKE_INSTALL_PREFIX=$P > $W/logs/conf-stock250.log 2>&1; echo CONF_RC=$?; }
nice -n 5 cmake --build $B -j${J:-16} > $W/logs/build-stock250.log 2>&1; echo BUILD_RC=$?
cmake --install $B > $W/logs/install-stock250.log 2>&1; echo INSTALL_RC=$?
