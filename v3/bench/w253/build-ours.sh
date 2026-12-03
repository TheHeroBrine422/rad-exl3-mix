#!/bin/bash
# w253: rebuild "ours" (qc-exl3-v3 9a20d9be, core 2.1.0) on dad1 with dad1's own ROCm 10.1 clang, to separate compiler from source in the prefill gap -> /data/w253/ours-rb (install prefix)
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm
W=/data/w253; S=$W/src-ours; B=$W/build-ours; P=$W/ours-rb
cd $W || exit 1
[ -f $B/build.ninja ] || { cmake -S $S -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201 -DRAD_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX=$P > $W/logs/conf-ours.log 2>&1; echo CONF_RC=$?; }
nice -n 19 cmake --build $B -j${J:-3} > $W/logs/build-ours.log 2>&1; echo BUILD_RC=$?
cmake --install $B > $W/logs/install-ours.log 2>&1; echo INSTALL_RC=$?
